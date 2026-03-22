#!/usr/bin/env python3
"""
Astar Island Auto-Solver v24 — cell-level update + ns_cap2 + K_coast=25 (+1.56 avg LOO).

KEY v18 CHANGE:
1. CROSS-SEED EMPIRICAL AGGREGATION: Instead of building empirical priors
   per-seed (noisy with 1 obs/cell), aggregate observations across ALL 5 seeds
   before computing empirical category distributions. With ~6000 total observations,
   stochastic noise is dramatically reduced.
2. EMPIRICAL_K raised from 3 to 150: With cross-seed aggregation, K=150 is optimal.
   K=3 was optimal for deterministic observations but catastrophic for stochastic
   (single-sample-per-cell). K=150 with cross-seed: stochastic penalty only -0.48 pts.
   13-round LOO: +6.27 avg over per-seed K=3 (79.32 vs 73.05 stochastic).

v17 features retained:
- Tighter sigma (SIGMA_S=0.05, SIGMA_SETT=0.065, SIGMA_PORT=0.003)
- Downscaling allowed [0.60, 5.0]
- Category bias corrections (sett x1.22, ruin x1.34, port x1.30)
- Min-K floor (k=6, frac=0.06)
- Post-query density estimation, 3D regime matching
- Blend-only Phase 1, apocalyptic handler, hybrid tiling

State file: /home/user/workspace/astar_state.json
"""

import requests
import numpy as np
import json
import time
import os
import sys
import re
from collections import defaultdict
from datetime import datetime, timezone

TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxM2NmZTU5OS1hMTJiLTRlNmMtYTlhNS1lMDFhYTcxNWMzOGYiLCJlbWFpbCI6ImFuZHJlbHVuZDkxQGdtYWlsLmNvbSIsImV4cCI6MTc3NDQzMTYxMX0.XkpDLMihQer6_DL1rPCydCoKahm1vmUczSl3xNP3QFw"
BASE = "https://api.ainm.no"
STATE_FILE = "/home/user/workspace/astar_state.json"
GT_DIR = "/home/user/workspace/astar_ground_truth"
PROB_FLOOR = 5e-5  # v22.4: raised from 7.5e-6 — 16-round stochastic LOO +0.014 avg

session = requests.Session()
session.headers.update({"Authorization": f"Bearer {TOKEN}"})

TERRAIN_TO_CLASS = {10: 0, 11: 0, 0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


# ============================================================================
# STATE MANAGEMENT
# ============================================================================

def load_state():
    """Load persistent state."""
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "submitted_rounds": {},
        "learned_rounds": [],
        "priors": None,             # Averaged priors across all GT
        "round_priors": {},         # v5: per-round priors for regime matching
        "round_survival_rates": {}, # v5: survival rate per round
        "total_gt_seeds": 0,
        "scores": {},
        "last_run": None,
    }

def save_state(state):
    state["last_run"] = datetime.now(timezone.utc).isoformat()
    # Atomic write: write to temp file first, then rename
    # This prevents state corruption if the process crashes mid-write
    tmp_path = STATE_FILE + ".tmp"
    with open(tmp_path, 'w') as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_path, STATE_FILE)  # atomic on POSIX


# ============================================================================
# CELL CLASSIFICATION & PRIORS
# ============================================================================

def is_adj_water(x, y, grid):
    H, W = len(grid), len(grid[0])
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and int(grid[ny][nx]) == 10:
                return True
    return False

def count_water_neighbors(x, y, grid):
    """v8: Count number of water neighbors (8-connected)."""
    H, W = len(grid), len(grid[0])
    count = 0
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and int(grid[ny][nx]) == 10:
                count += 1
    return count

def get_dist(x, y, setts):
    if not setts:
        return 99
    return min(max(abs(x - sx), abs(y - sy)) for sx, sy in setts)

def count_setts_d3(x, y, sett_set):
    """v21: Count settlements within Chebyshev distance 3."""
    return sum(1 for sx, sy in sett_set if max(abs(x - sx), abs(y - sy)) <= 3)

def classify_cell(x, y, grid, sett_set):
    """v21: Return the prior category key for a cell.

    v8: Coastal cells split by water neighbor count.
    v21: Added n_setts_d3 dimension — settlement density within distance 3.
    Backtested: +0.02 avg entropy-weighted LOO, wins 11/15 rounds.
    """
    code = int(grid[y][x])
    if (x, y) in sett_set:
        base = "sett_coastal" if is_adj_water(x, y, grid) else "sett_inland"
        ns = count_setts_d3(x, y, sett_set)
        return f"{base}_ns{min(ns, 2)}"  # v24: cap at 2 (was 4) — sparse bins 3,4 add noise
    if code == 10:
        return "water"
    if code == 5:
        return "mountain"
    d = min(get_dist(x, y, sett_set), 8)
    coastal = is_adj_water(x, y, grid)
    terrain = "forest" if code == 4 else "plains"
    ns = count_setts_d3(x, y, sett_set)
    ns_bin = f"_ns{min(ns, 2)}"  # v24: cap at 2 (was 4)
    if coastal:
        nw = count_water_neighbors(x, y, grid)
        nw_bin = "w1" if nw <= 1 else ("w2" if nw == 2 else "w3p")
        return f"{terrain}_coast_d{d}_{nw_bin}{ns_bin}"
    return f"{terrain}_d{d}{ns_bin}"

def apply_floor(dist):
    d = np.maximum(dist, PROB_FLOOR)
    return d / d.sum()


# Hardcoded fallback priors (from R1+R2, safe defaults)
DEFAULT_PRIORS = {
    "sett_inland":       [0.3774, 0.4155, 0.0000, 0.0329, 0.1742, 0.0000],
    "sett_coastal":      [0.3752, 0.3184, 0.1100, 0.0300, 0.1664, 0.0000],
    "plains_d1":         [0.7021, 0.2295, 0.0000, 0.0183, 0.0502, 0.0000],
    "plains_d2":         [0.7157, 0.2109, 0.0000, 0.0189, 0.0544, 0.0000],
    "plains_d3":         [0.7577, 0.1829, 0.0000, 0.0166, 0.0428, 0.0000],
    "plains_d4":         [0.8228, 0.1388, 0.0000, 0.0126, 0.0258, 0.0000],
    "plains_d5":         [0.8819, 0.0966, 0.0000, 0.0081, 0.0133, 0.0000],
    "plains_d6":         [0.9375, 0.0525, 0.0000, 0.0036, 0.0064, 0.0000],
    "plains_d7":         [0.9634, 0.0340, 0.0000, 0.0013, 0.0013, 0.0000],
    "plains_d8":         [0.9831, 0.0150, 0.0000, 0.0009, 0.0011, 0.0000],
    "plains_coast_d1":   [0.6759, 0.1411, 0.1273, 0.0165, 0.0392, 0.0000],
    "plains_coast_d2":   [0.7041, 0.1217, 0.1184, 0.0152, 0.0406, 0.0000],
    "plains_coast_d3":   [0.7550, 0.1033, 0.0919, 0.0129, 0.0369, 0.0000],
    "plains_coast_d4":   [0.8194, 0.0823, 0.0637, 0.0100, 0.0246, 0.0000],
    "plains_coast_d5":   [0.8780, 0.0585, 0.0436, 0.0065, 0.0134, 0.0000],
    "plains_coast_d6":   [0.8872, 0.0579, 0.0366, 0.0055, 0.0127, 0.0000],
    "plains_coast_d7":   [0.9134, 0.0376, 0.0327, 0.0040, 0.0123, 0.0000],
    "plains_coast_d8":   [0.9739, 0.0149, 0.0078, 0.0008, 0.0026, 0.0000],
    "forest_d1":         [0.1116, 0.2361, 0.0000, 0.0187, 0.6336, 0.0000],
    "forest_d2":         [0.1164, 0.2110, 0.0000, 0.0189, 0.6538, 0.0000],
    "forest_d3":         [0.0950, 0.1851, 0.0000, 0.0164, 0.7035, 0.0000],
    "forest_d4":         [0.0530, 0.1372, 0.0000, 0.0112, 0.7985, 0.0000],
    "forest_d5":         [0.0305, 0.1033, 0.0000, 0.0080, 0.8583, 0.0000],
    "forest_d6":         [0.0083, 0.0493, 0.0000, 0.0030, 0.9395, 0.0000],
    "forest_d7":         [0.0041, 0.0227, 0.0000, 0.0016, 0.9717, 0.0000],
    "forest_d8":         [0.0017, 0.0093, 0.0000, 0.0000, 0.9890, 0.0000],
    "forest_coast_d1":   [0.0782, 0.1510, 0.1409, 0.0143, 0.6155, 0.0000],
    "forest_coast_d2":   [0.0801, 0.1305, 0.1326, 0.0162, 0.6406, 0.0000],
    "forest_coast_d3":   [0.0709, 0.1091, 0.0803, 0.0123, 0.7273, 0.0000],
    "forest_coast_d4":   [0.0525, 0.0918, 0.0665, 0.0089, 0.7803, 0.0000],
    "forest_coast_d5":   [0.0298, 0.0665, 0.0430, 0.0065, 0.8541, 0.0000],
    "forest_coast_d6":   [0.0148, 0.0345, 0.0188, 0.0038, 0.9280, 0.0000],
    "forest_coast_d7":   [0.0050, 0.0229, 0.0044, 0.0018, 0.9659, 0.0000],
    "forest_coast_d8":   [0.0044, 0.0169, 0.0161, 0.0014, 0.9611, 0.0000],
    "water":             [1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    "mountain":          [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
}


def get_priors(state):
    """Get current best averaged priors (fallback for initial submission)."""
    if state.get("priors"):
        return {k: np.array(v) for k, v in state["priors"].items()}
    return {k: np.array(v) for k, v in DEFAULT_PRIORS.items()}


def scale_priors(base_priors, settlement_scale=1.0, port_scale=1.0, ruin_scale=1.0):
    """Scale specific class probabilities and renormalize.
    
    This creates SYNTHETIC priors for unseen regimes by adjusting
    settlement/port/ruin ratios from the nearest known regime.
    """
    scaled = {}
    for cat, prior in base_priors.items():
        p = np.array(prior).copy()
        if cat in ("water", "mountain"):
            scaled[cat] = p
            continue
        p[1] *= settlement_scale
        p[2] *= port_scale
        p[3] *= ruin_scale
        total = p.sum()
        if total > 0:
            p = p / total
        scaled[cat] = p
    return scaled


def apocalyptic_transform(base_priors):
    """v9.1: Distance-dependent suppression for apocalyptic regime.
    
    Based on R3 ground truth analysis (survival_rate=0.018):
    - d1 cells: ~5% of normal sett/ruin activity
    - d2 cells: ~0.6% of normal
    - d3+ cells: essentially 0 — pure initial terrain
    - Settlement positions: ~5.5% of normal sett activity
    - Freed civ mass redistributed proportionally to ch0 and ch4.
    
    Backtested: 87.89 on R3 (vs 67.49 v8, 39.74 old transform).
    """
    DIST_SCALES = {
        1: 0.05,    # d1: 5% of normal civ
        2: 0.006,   # d2: 0.6%
        3: 0.0003,  # d3+: near-zero
    }
    
    transformed = {}
    for cat, prior in base_priors.items():
        p = np.array(prior).copy() if isinstance(prior, list) else prior.copy()
        
        if cat in ("water", "mountain"):
            transformed[cat] = p
            continue
        
        # Parse distance from category name to determine suppression scale
        if "sett" in cat:
            scale = 0.055  # Settlement positions retain ~5.5% of normal activity
        elif "_d" in cat:
            try:
                d = int(cat.split("_d")[-1].split("_")[0])
                scale = DIST_SCALES.get(d, 0.0003 if d <= 3 else 0.0)
            except:
                scale = 0.0003
        else:
            scale = 0.0003
        
        # Scale civilization channels
        old_civ = p[1] + p[2] + p[3]
        p[1] *= scale
        p[2] *= scale
        p[3] *= scale
        new_civ = p[1] + p[2] + p[3]
        freed = old_civ - new_civ
        
        # Redistribute freed mass proportionally to ch0 and ch4
        terrain_mass = p[0] + p[4]
        if terrain_mass > 0:
            p[0] += freed * (p[0] / terrain_mass)
            p[4] += freed * (p[4] / terrain_mass)
        else:
            p[0] += freed
        
        # Normalize
        p = np.maximum(p, 0.0)
        total = p.sum()
        if total > 0:
            p = p / total
        
        transformed[cat] = p
    
    return transformed


def get_blend_only_priors(state, obs_surv, obs_sett=None, obs_port=None):
    """v14: Multi-dimensional regime blending WITHOUT density scaling.
    
    v14 FIX: Removed double-counting of apocalyptic in LOW regime.
    When 3D matching already gives apocalyptic rounds high weight,
    the explicit apocalyptic blend was redundant and harmful.
    
    NEW approach for LOW regime (surv 0.05-0.12):
    - Find bracketing rounds (nearest below & above in survival)
    - Linear interpolation based on survival rate
    - This gives physically correct settlement/port predictions
    
    v11 features retained: 3D matching for NORMAL regime (surv >= 0.12).
    """
    round_priors = state.get("round_priors", {})
    round_survival = state.get("round_survival_rates", {})
    round_metrics = state.get("round_metrics", {})
    
    if not round_priors or not round_survival:
        return get_priors(state)
    
    # v9: Apocalyptic handler (surv < 0.05)
    if obs_surv < 0.05:
        print(f"    v9 APOCALYPTIC regime detected (surv={obs_surv:.4f})")
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best_rid = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            print(f"    Using apocalyptic round priors (surv={round_survival[best_rid]:.4f})")
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
        else:
            print(f"    No apocalyptic training data — applying transform")
            base = get_priors(state)
            return apocalyptic_transform(base)
    
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return get_priors(state)
    
    # v14 FIX: For LOW regime (0.05-0.12), use bracketing interpolation
    # to avoid double-counting apocalyptic influence
    if obs_surv < 0.12:
        print(f"    v14 LOW regime (surv={obs_surv:.4f}): bracketing interpolation")
        # Find nearest round below and above obs_surv
        below = [(rid, s) for rid, s in round_survival.items() if s <= obs_surv and rid in round_priors]
        above = [(rid, s) for rid, s in round_survival.items() if s > obs_surv and rid in round_priors]
        
        if below and above:
            best_below_rid = max(below, key=lambda x: x[1])[0]
            best_above_rid = min(above, key=lambda x: x[1])[0]
            s_lo = round_survival[best_below_rid]
            s_hi = round_survival[best_above_rid]
            t = (obs_surv - s_lo) / max(s_hi - s_lo, 0.001)
            t = max(0, min(1, t))
            
            rn_lo = state.get("scores", {}).get(best_below_rid, {}).get("round_number", "?")
            rn_hi = state.get("scores", {}).get(best_above_rid, {}).get("round_number", "?")
            print(f"      Bracket: R#{rn_lo}(surv={s_lo:.4f}) --{t:.3f}--> R#{rn_hi}(surv={s_hi:.4f})")
            
            all_cats = set(round_priors[best_below_rid].keys()) | set(round_priors[best_above_rid].keys())
            interp = {}
            for cat in all_cats:
                p_lo = np.array(round_priors[best_below_rid].get(cat, [1/6]*6))
                p_hi = np.array(round_priors[best_above_rid].get(cat, [1/6]*6))
                interp[cat] = (1 - t) * p_lo + t * p_hi
            return interp
        elif below:
            best_rid = max(below, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
        elif above:
            best_rid = min(above, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
    
    # NORMAL regime (surv >= 0.12): Use 3D matching
    # v23: Re-tuned sigmas with 16-round LOO (+0.16 avg over v19)
    SIGMA_S = 0.05     # v23: wider — softer blending with 16 rounds
    SIGMA_SETT = 0.10  # v23: wider — more training data allows softer blending
    SIGMA_PORT = 0.005 # v23: wider — less sharp port discrimination

    # Compute weights: 3D if metrics available, else 1D fallback
    use_3d = (obs_sett is not None and obs_port is not None and
              round_metrics and obs_sett > 0.001)
    
    weights = {}
    for rid in valid_rids:
        ds = abs(round_survival[rid] - obs_surv)
        if use_3d:
            m = round_metrics.get(rid, {})
            dd = abs(m.get("sett_density", 0.1) - obs_sett)
            dp = abs(m.get("port_density", 0.005) - obs_port)
            w = np.exp(-0.5 * ((ds/SIGMA_S)**2 + (dd/SIGMA_SETT)**2 + (dp/SIGMA_PORT)**2))
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S) ** 2)
        weights[rid] = w
    
    # v23: Min-K floor — top 2 rounds each get >= 4% weight.
    # Wider sigmas already spread weight; lighter floor avoids over-smoothing.
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.04 * total_w  # v23: k=2, frac=0.04 (+0.01 avg over k=4/frac=0.08)
        for r in sorted_rids[:2]:
            weights[r] = max(weights[r], min_w)
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

    # Log which rounds contribute
    if use_3d:
        print(f"    v17 3D blend-only (surv={obs_surv:.3f} sett={obs_sett:.4f} port={obs_port:.5f}):")
    for rid, w in sorted(weights.items(), key=lambda x: -x[1])[:4]:
        rnum = state.get("scores", {}).get(rid, {}).get("round_number", "?")
        print(f"      R#{rnum}: w={w:.3f} (surv={round_survival[rid]:.3f})")
    
    all_cats = set()
    for rid in valid_rids:
        all_cats.update(round_priors[rid].keys())
    
    blended = {}
    for cat in all_cats:
        blended_dist = np.zeros(6)
        w_used = 0
        for rid, w in weights.items():
            if cat in round_priors[rid]:
                p = np.array(round_priors[rid][cat]).copy()
                blended_dist += w * p  # NO density scaling
                w_used += w
        if w_used > 0:
            blended[cat] = blended_dist / w_used
        else:
            blended[cat] = np.ones(6) / 6
    
    print(f"    Blend-only: {len(blended)} categories from {len(valid_rids)} rounds")
    return blended


def get_regime_adapted_priors(state, observed_metrics):
    """v11: Multi-dimensional regime adaptation with clamped density scaling.
    
    v11 upgrade: Uses 3D matching (survival + sett_density + port_density)
    for regime weight computation. Grid-search optimized sigmas.
    Backtested: +2.14 points over 1D matching.
    """
    round_priors = state.get("round_priors", {})
    round_metrics = state.get("round_metrics", {})
    round_survival = state.get("round_survival_rates", {})
    
    if not round_priors or not round_survival:
        return get_priors(state)
    
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)
    
    # v6 SAFETY: If observed metrics are zero/near-zero, fall back to blend-only
    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        print("    WARNING: No usable observation data — using blend-only priors")
        return get_blend_only_priors(state, obs_surv)
    
    # v9: APOCALYPTIC REGIME HANDLER
    if obs_surv < 0.05:
        print(f"    v9 APOCALYPTIC regime detected (surv={obs_surv:.4f})")
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best_rid = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            print(f"    Using apocalyptic round priors (surv={round_survival[best_rid]:.4f})")
            priors = {k: np.array(v) for k, v in round_priors[best_rid].items()}
            return priors
        else:
            print(f"    No apocalyptic training data — applying transform")
            base = get_priors(state)
            return apocalyptic_transform(base)
    
    # v14 FIX: For LOW regime (0.05-0.12), use bracketing interpolation
    # instead of 3D matching + apocalyptic blend (which double-counts)
    if obs_surv < 0.12:
        print(f"    v14 LOW regime (surv={obs_surv:.4f}): bracketing interpolation")
        valid_rids = [rid for rid in round_survival if rid in round_priors]
        below = [(rid, s) for rid, s in round_survival.items() if s <= obs_surv and rid in round_priors]
        above = [(rid, s) for rid, s in round_survival.items() if s > obs_surv and rid in round_priors]
        
        if below and above:
            best_below_rid = max(below, key=lambda x: x[1])[0]
            best_above_rid = min(above, key=lambda x: x[1])[0]
            s_lo = round_survival[best_below_rid]
            s_hi = round_survival[best_above_rid]
            t = (obs_surv - s_lo) / max(s_hi - s_lo, 0.001)
            t = max(0, min(1, t))
            
            rn_lo = state.get("scores", {}).get(best_below_rid, {}).get("round_number", "?")
            rn_hi = state.get("scores", {}).get(best_above_rid, {}).get("round_number", "?")
            print(f"      Bracket: R#{rn_lo}(surv={s_lo:.4f}) --{t:.3f}--> R#{rn_hi}(surv={s_hi:.4f})")
            
            all_cats = set(round_priors[best_below_rid].keys()) | set(round_priors[best_above_rid].keys())
            interp = {}
            for cat in all_cats:
                p_lo = np.array(round_priors[best_below_rid].get(cat, [1/6]*6))
                p_hi = np.array(round_priors[best_above_rid].get(cat, [1/6]*6))
                interp[cat] = (1 - t) * p_lo + t * p_hi
            return interp
        elif below:
            best_rid = max(below, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
        elif above:
            best_rid = min(above, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
    
    # NORMAL regime (surv >= 0.12): Use 3D matching with density scaling
    # v23: Re-tuned sigmas with 16-round LOO (+0.16 avg over v19)
    SIGMA_S = 0.05     # v23: wider — softer blending with 16 rounds
    SIGMA_SETT = 0.10  # v23: wider — more training data allows softer blending
    SIGMA_PORT = 0.005 # v23: wider — less sharp port discrimination
    
    # Compute weights for all training rounds using 3D distance
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return get_priors(state)
    
    use_3d = round_metrics and obs_sett > 0.001
    
    weights = {}
    for rid in valid_rids:
        ds = abs(round_survival[rid] - obs_surv)
        if use_3d:
            m = round_metrics.get(rid, {})
            dd = abs(m.get("sett_density", 0.1) - obs_sett)
            dp = abs(m.get("port_density", 0.005) - obs_port)
            w = np.exp(-0.5 * ((ds/SIGMA_S)**2 + (dd/SIGMA_SETT)**2 + (dp/SIGMA_PORT)**2))
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S) ** 2)
        weights[rid] = w
    
    # v23: Min-K floor (same as blend-only)
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.04 * total_w  # v23: k=2, frac=0.04 (+0.01 avg over k=4/frac=0.08)
        for r in sorted_rids[:2]:
            weights[r] = max(weights[r], min_w)
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

    # Log which rounds contribute
    match_type = "3D" if use_3d else "1D"
    print(f"    v17 {match_type} regime matching:")
    for rid, w in sorted(weights.items(), key=lambda x: -x[1])[:4]:
        rnum = state.get("scores", {}).get(rid, {}).get("round_number", "?")
        surv = round_survival[rid]
        print(f"      R#{rnum}: w={w:.3f} (surv={surv:.3f})")
    
    # Blend scaled priors from all rounds
    all_cats = set()
    for rid in valid_rids:
        all_cats.update(round_priors[rid].keys())
    
    blended = {}
    for cat in all_cats:
        blended_dist = np.zeros(6)
        w_used = 0
        for rid, w in weights.items():
            if cat in round_priors[rid]:
                p = np.array(round_priors[rid][cat]).copy()
                if cat not in ("water", "mountain"):
                    m = round_metrics.get(rid, {})
                    # Use max(obs, fallback) to prevent zero-scaling catastrophe
                    eff_sett = max(obs_sett, 0.01)  # floor at 1% density
                    eff_port = max(obs_port, 0.001)
                    eff_ruin = max(obs_ruin, 0.001)
                    # v23: Tighter density clamp [0.90, 1.5]. Backtest shows +0.09 avg
                    # over [0.60, 5.0]. Reduces noise amplification from density scaling
                    # since empirical Bayesian blend already adjusts for observations.
                    # R12 (surv=0.595) improves +1.25 pts. 16-round stochastic LOO.
                    ss = max(0.90, min(1.5, eff_sett / max(m.get("sett_density", eff_sett), 0.0001)))
                    ps = max(0.90, min(1.5, eff_port / max(m.get("port_density", eff_port), 0.00001)))
                    rs = max(0.90, min(1.5, eff_ruin / max(m.get("ruin_density", eff_ruin), 0.0001)))
                    p[1] *= ss; p[2] *= ps; p[3] *= rs
                    total = p.sum()
                    if total > 0:
                        p = p / total
                blended_dist += w * p
                w_used += w
        if w_used > 0:
            blended[cat] = blended_dist / w_used
        else:
            blended[cat] = np.ones(6) / 6
    
    print(f"    Blended {len(blended)} categories from {len(valid_rids)} rounds")
    return blended


def build_prediction(grid, settlements, priors, learned_bias=None):
    """Build 40x40x6 prediction using calibrated priors.
    learned_bias: optional dict of category -> [6] additive corrections.
    """
    H, W = len(grid), len(grid[0])
    pred = np.zeros((H, W, 6))
    sett_set = {(s["x"], s["y"]) for s in settlements if s.get("alive")}

    for y in range(H):
        for x in range(W):
            cat = classify_cell(x, y, grid, sett_set)
            prior = priors.get(cat)
            if prior is None:
                # v21 fallback: strip _ns{n} suffix first
                base_cat = re.sub(r'_ns\d+$', '', cat)
                prior = priors.get(base_cat)
            if prior is None:
                # v8 fallback: try without water-neighbor suffix first
                base_cat = re.sub(r'_ns\d+$', '', cat)
                for suffix in ["_w1", "_w2", "_w3p"]:
                    if base_cat.endswith(suffix):
                        prior = priors.get(base_cat[:-len(suffix)])
                        break
                if prior is None and "coast" in cat:
                    # Try non-coastal variant
                    base = cat.split("_coast")[0] + "_d" + cat.split("_d")[-1].split("_")[0] if "_d" in cat else cat
                    base = re.sub(r'_ns\d+$', '', base)
                    prior = priors.get(base, np.ones(6) / 6)
                elif prior is None:
                    prior = np.ones(6) / 6
            if isinstance(prior, list):
                prior = np.array(prior)
            # v22.3: Bias corrections optimized via 16-round LOO grid search.
            # Learned bias (additive) HURTS: br=0.0 >> br=0.5 (+0.74 avg).
            # Port coast multiplier HURTS: pm=1.0 >> pm=1.3 (v22.2 floor handles it).
            # Settlement multiplier ~neutral: sm=1.15 marginally best but <0.001 effect.
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                # No learned bias applied (br=0.0 is optimal)
                # Minimal hardcoded correction: sett x1.15 (marginal, ~+0.001 avg)
                prior[1] *= 1.15
                # No port coast multiplier (v22.2 floor handles port underprediction)
                total = prior.sum()
                if total > 0:
                    prior = prior / total
            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# REGIME DETECTION — v5 core innovation
# ============================================================================

def detect_regime(round_id, seed_index, grid, settlements, n_detection_queries=2):
    """v5.1: Multi-signal regime detection.
    
    Uses 2 queries to estimate:
    - settlement density (survival + expansion)
    - ruin density (conflict indicator)
    - port density (trade indicator)
    
    Returns: (regime_metrics, cell_observations, queries_used)
    regime_metrics = {sett_density, port_density, ruin_density, survival_rate}
    """
    H, W = len(grid), len(grid[0])
    sett_set = {(s["x"], s["y"]) for s in settlements if s.get("alive")}
    sett_list = list(sett_set)
    
    if not sett_list:
        return {"sett_density": 0, "port_density": 0, "ruin_density": 0, "survival_rate": 0}, {}, 0
    
    # Place viewports over settlement clusters
    cx = int(np.mean([s[0] for s in sett_list]))
    cy = int(np.mean([s[1] for s in sett_list]))
    
    # Two viewports: one centered on settlements, one offset to see coastal areas
    viewports = [
        (max(0, min(cx - 7, W - 15)), max(0, min(cy - 7, H - 15))),
    ]
    if n_detection_queries >= 2:
        # Second viewport: try to cover a coastal area for port detection
        vx2 = max(0, min(cx + 5, W - 15))
        vy2 = max(0, min(cy - 5, H - 15))
        viewports.append((vx2, vy2))
    
    cell_obs = {}
    total_setts = 0
    total_ports = 0
    total_ruins = 0
    total_land_cells = 0
    total_initial_setts_in_vp = 0
    queries_used = 0
    
    for qi, (vx, vy) in enumerate(viewports[:n_detection_queries]):
        try:
            r = session.post(f"{BASE}/astar-island/simulate", json={
                "round_id": round_id, "seed_index": seed_index,
                "viewport_x": vx, "viewport_y": vy,
                "viewport_w": 15, "viewport_h": 15,
            }, timeout=15)
            
            if r.status_code == 429:
                print(f"    Detection: budget exhausted at Q{qi+1}")
                break
            if r.status_code != 200:
                print(f"    Detection: Q{qi+1} failed ({r.status_code})")
                continue
            
            result = r.json()
            obs_grid = result["grid"]
            queries_used += 1
            
            # Count ALL class types in observation
            for dy in range(len(obs_grid)):
                for dx in range(len(obs_grid[dy])):
                    wy, wx = vy + dy, vx + dx
                    if wy < H and wx < W:
                        cls = TERRAIN_TO_CLASS.get(int(obs_grid[dy][dx]), 0)
                        key = (wy, wx)
                        if key not in cell_obs:
                            cell_obs[key] = np.zeros(6)
                        cell_obs[key][cls] += 1
                        
                        # Count by class for regime detection
                        if int(grid[wy][wx]) not in (10, 5):  # non-static cells
                            total_land_cells += 1
                            if cls == 1: total_setts += 1
                            if cls == 2: total_ports += 1
                            if cls == 3: total_ruins += 1
            
            # Count initial settlements in viewport
            for sx, sy in sett_list:
                if vx <= sx < vx + 15 and vy <= sy < vy + 15:
                    total_initial_setts_in_vp += 1
            
            budget = f"({result.get('queries_used','?')}/{result.get('queries_max','?')})"
            print(f"    Detection Q{qi+1}: ({vx},{vy}) s={total_setts} p={total_ports} r={total_ruins} {budget}")
            
        except Exception as e:
            print(f"    Detection Q{qi+1}: ERROR {e}")
        
        time.sleep(0.3)
    
    # Compute regime metrics
    if total_land_cells > 0:
        sett_density = total_setts / total_land_cells
        port_density = total_ports / total_land_cells
        ruin_density = total_ruins / total_land_cells
    else:
        sett_density = 0.10
        port_density = 0.005
        ruin_density = 0.01
    
    if total_initial_setts_in_vp > 0:
        survival_rate = total_setts / (total_initial_setts_in_vp * max(queries_used, 1))
    else:
        survival_rate = 0.3
    
    survival_rate = max(0.0, min(1.0, survival_rate))
    
    metrics = {
        "sett_density": sett_density,
        "port_density": port_density,
        "ruin_density": ruin_density,
        "survival_rate": survival_rate,
    }
    
    print(f"    Metrics: sett={sett_density:.4f} port={port_density:.5f} "
          f"ruin={ruin_density:.4f} surv={survival_rate:.3f}")
    
    return metrics, cell_obs, queries_used


# ============================================================================
# ROUND OPERATIONS
# ============================================================================

def get_all_rounds():
    try:
        r = session.get(f"{BASE}/astar-island/rounds", timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"ERROR fetching rounds: {e}")
        return []

def get_round_details(round_id):
    try:
        r = session.get(f"{BASE}/astar-island/rounds/{round_id}", timeout=15)
        r.raise_for_status()
        data = r.json()
        # Validate required fields exist
        if "seeds_count" not in data or "initial_states" not in data:
            print(f"ERROR: round {round_id[:8]} missing required fields")
            return None
        if len(data["initial_states"]) < data["seeds_count"]:
            print(f"ERROR: round {round_id[:8]} has {len(data['initial_states'])} states but {data['seeds_count']} seeds")
            return None
        return data
    except Exception as e:
        print(f"ERROR fetching round {round_id}: {e}")
        return None


def submit_predictions(round_id, details, priors):
    """Submit predictions for all seeds."""
    n_seeds = details["seeds_count"]
    results = []

    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        pred = build_prediction(state_data["grid"], state_data["settlements"], priors)

        try:
            r = session.post(f"{BASE}/astar-island/submit", json={
                "round_id": round_id,
                "seed_index": si,
                "prediction": pred.tolist(),
            }, timeout=30)

            if r.status_code == 200:
                results.append(si)
                argmax = pred.argmax(axis=-1)
                print(f"  Seed {si}: OK (empty={int((argmax==0).sum())}, "
                      f"sett={int((argmax==1).sum())}, port={int((argmax==2).sum())}, "
                      f"forest={int((argmax==4).sum())})")
            else:
                print(f"  Seed {si}: FAIL {r.status_code}: {r.text[:100]}")
        except Exception as e:
            print(f"  Seed {si}: ERROR {e}")

        time.sleep(0.6)

    return results


def compute_density_from_observations(cell_obs, grid, sett_set):
    """v11: Compute regime density metrics from ALL observed cells.
    
    This uses every observed cell across all queries, not just detection queries.
    With 10 queries per seed (each covering ~225 cells), we get ~2000+ observations
    vs ~450 from detection alone — cutting density estimation error by ~3x.
    """
    total_setts = 0
    total_ports = 0
    total_ruins = 0
    total_land_obs = 0
    total_initial_setts_obs = 0
    total_initial_setts_survived = 0
    
    H, W = len(grid), len(grid[0])
    for (cy, cx), obs in cell_obs.items():
        if obs.sum() == 0:
            continue
        if cy >= H or cx >= W:
            continue
        terrain = int(grid[cy][cx])
        if terrain in (10, 5):  # water or mountain — skip
            continue
        
        n_obs = obs.sum()
        total_land_obs += n_obs
        total_setts += obs[1]  # settlement count
        total_ports += obs[2]  # port count
        total_ruins += obs[3]  # ruin count
        
        # Track survival of initial settlements
        if (cx, cy) in sett_set:
            total_initial_setts_obs += n_obs
            total_initial_setts_survived += obs[1]  # times settlement survived
    
    if total_land_obs > 0:
        sett_density = total_setts / total_land_obs
        port_density = total_ports / total_land_obs
        ruin_density = total_ruins / total_land_obs
    else:
        sett_density = 0.10
        port_density = 0.005
        ruin_density = 0.01
    
    if total_initial_setts_obs > 0:
        survival_rate = total_initial_setts_survived / total_initial_setts_obs
    else:
        survival_rate = 0.3
    
    survival_rate = max(0.0, min(1.0, survival_rate))
    
    return {
        "sett_density": sett_density,
        "port_density": port_density,
        "ruin_density": ruin_density,
        "survival_rate": survival_rate,
        "n_land_obs": total_land_obs,
    }


def ensemble_geometric_mean(prior_sets, weights=None):
    """v11: Geometric mean of multiple prior sets for ensemble hedging.
    
    Geometric mean is optimal for KL divergence — it naturally hedges
    against regime identification errors. If we're uncertain about the
    regime, this produces a distribution that's closest (in KL) to all
    candidate regimes simultaneously.
    
    pred[cell] = (prod_k pred_k[cell]^w_k)^(1/sum_w_k)
    """
    if not prior_sets:
        return {}
    if len(prior_sets) == 1:
        return prior_sets[0]
    
    n = len(prior_sets)
    if weights is None:
        weights = [1.0 / n] * n
    total_w = sum(weights)
    weights = [w / total_w for w in weights]
    
    all_cats = set()
    for ps in prior_sets:
        all_cats.update(ps.keys())
    
    result = {}
    for cat in all_cats:
        log_sum = np.zeros(6)
        w_used = 0
        for ps, w in zip(prior_sets, weights):
            p = ps.get(cat)
            if p is not None:
                p = np.array(p) if isinstance(p, list) else p.copy()
                # Floor to avoid log(0)
                p = np.maximum(p, 1e-8)
                log_sum += w * np.log(p)
                w_used += w
        
        if w_used > 0:
            log_sum /= w_used
            geo_mean = np.exp(log_sum)
            geo_mean = geo_mean / geo_mean.sum()  # renormalize
            result[cat] = geo_mean
        else:
            result[cat] = np.ones(6) / 6
    
    return result


def run_adaptive_queries_and_resubmit(round_id, details, state):
    """v11: Post-query density estimation + ensemble hedging.
    
    Key v11 changes:
    1. Run ALL queries first (detection + coverage), collect ALL observations
    2. Recompute regime metrics from ALL observed cells (~5x more data)
    3. Generate 3 ensemble candidates with survival ± uncertainty  
    4. Geometric-mean the candidates for hedge against regime error
    5. Category pooling + clamped scaling for final submission
    """
    n_seeds = details["seeds_count"]
    total_budget = 50
    detection_per_seed = 2
    remaining_per_seed = (total_budget // n_seeds) - detection_per_seed  # 8 per seed
    
    print(f"\n--- v11 Adaptive Query Strategy (post-query density + ensemble) ---")
    print(f"  Detection queries: {detection_per_seed}/seed, Coverage: {remaining_per_seed}/seed")
    
    all_early_metrics = []
    all_cell_obs = {}  # {seed_index: {(y,x): counts}}
    
    # Phase 1: Detection queries for all seeds (quick regime read)
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]
        
        metrics, cell_obs, queries_used = detect_regime(
            round_id, si, grid, state_data["settlements"], detection_per_seed
        )
        all_early_metrics.append(metrics)
        all_cell_obs[si] = cell_obs
        time.sleep(0.3)
    
    # Early metrics (from detection only) — used for initial regime guess
    if all_early_metrics:
        early_avg = {
            "survival_rate": float(np.mean([m["survival_rate"] for m in all_early_metrics])),
            "sett_density": float(np.mean([m["sett_density"] for m in all_early_metrics])),
            "port_density": float(np.mean([m["port_density"] for m in all_early_metrics])),
            "ruin_density": float(np.mean([m["ruin_density"] for m in all_early_metrics])),
        }
    else:
        early_avg = {"survival_rate": 0.3, "sett_density": 0.10, "port_density": 0.005, "ruin_density": 0.01}
    
    print(f"\n  Early metrics (detection only): surv={early_avg['survival_rate']:.4f} "
          f"sett={early_avg['sett_density']:.4f} port={early_avg['port_density']:.5f} "
          f"ruin={early_avg['ruin_density']:.4f}")
    
    # Phase 2: Run ALL remaining coverage queries for all seeds
    # v11: Hybrid tiling strategy — maximize map coverage while prioritizing settlements
    # A 3x3 grid of 15x15 viewports covers the entire 40x40 map with 9 queries.
    # With 2 detection + 8 coverage, we get near-complete coverage.
    TILE_POSITIONS = [
        (0, 0), (13, 0), (25, 0),
        (0, 13), (13, 13), (25, 13),
        (0, 25), (13, 25), (25, 25),
    ]
    
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]
        sett_set = {(s["x"], s["y"]) for s in state_data["settlements"] if s.get("alive")}
        sett_list = list(sett_set)
        
        cell_obs = all_cell_obs.get(si, {})
        covered = set(cell_obs.keys())
        
        # Score each tile by: uncovered land cells + settlement proximity bonus
        tile_scores = []
        for (tx, ty) in TILE_POSITIONS:
            uncovered_land = 0
            sett_bonus = 0
            for dy in range(15):
                for dx in range(15):
                    x, y = tx + dx, ty + dy
                    if x < 40 and y < 40:
                        if (y, x) not in covered and int(grid[y][x]) not in (10, 5):
                            uncovered_land += 1
                        # Bonus for cells near settlements
                        for sx, sy in sett_list:
                            d = max(abs(x - sx), abs(y - sy))
                            if d <= 4:
                                sett_bonus += max(5 - d, 1)
                                break
            tile_scores.append((uncovered_land + sett_bonus * 0.3, tx, ty))
        
        # Sort tiles by score (most valuable first), take top remaining_per_seed
        tile_scores.sort(reverse=True)
        viewports = [(tx, ty) for _, tx, ty in tile_scores[:remaining_per_seed]]
        
        # Update covered set for logging
        for (vx, vy) in viewports:
            for dy in range(15):
                for dx in range(15):
                    x, y = vx + dx, vy + dy
                    if x < 40 and y < 40:
                        covered.add((y, x))
        
        # Execute remaining queries
        for qi, (vx, vy) in enumerate(viewports):
            try:
                r = session.post(f"{BASE}/astar-island/simulate", json={
                    "round_id": round_id, "seed_index": si,
                    "viewport_x": vx, "viewport_y": vy,
                    "viewport_w": 15, "viewport_h": 15,
                }, timeout=15)
                
                if r.status_code == 429:
                    print(f"  Seed {si}: budget exhausted at Q{qi+1}")
                    break
                if r.status_code != 200:
                    continue
                
                result = r.json()
                obs_grid = result["grid"]
                for dy in range(len(obs_grid)):
                    for dx in range(len(obs_grid[dy])):
                        wy, wx = vy + dy, vx + dx
                        if wy < 40 and wx < 40:
                            cls = TERRAIN_TO_CLASS.get(int(obs_grid[dy][dx]), 0)
                            key = (wy, wx)
                            if key not in cell_obs:
                                cell_obs[key] = np.zeros(6)
                            cell_obs[key][cls] += 1
                
                budget = f"({result.get('queries_used','?')}/{result.get('queries_max','?')})"
                print(f"  Seed {si} Q{qi+1}: ({vx},{vy}) {budget}")
            except Exception as e:
                print(f"  Seed {si} Q{qi+1}: ERROR {e}")
            time.sleep(0.25)
    
    # ====================================================================
    # v11: POST-QUERY DENSITY ESTIMATION — use ALL observations
    # ====================================================================
    all_post_metrics = []
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]
        sett_set = {(s["x"], s["y"]) for s in state_data["settlements"] if s.get("alive")}
        cell_obs = all_cell_obs.get(si, {})
        
        post_metrics = compute_density_from_observations(cell_obs, grid, sett_set)
        all_post_metrics.append(post_metrics)
    
    # Average post-query metrics across seeds
    if all_post_metrics:
        refined_avg = {
            "survival_rate": float(np.mean([m["survival_rate"] for m in all_post_metrics])),
            "sett_density": float(np.mean([m["sett_density"] for m in all_post_metrics])),
            "port_density": float(np.mean([m["port_density"] for m in all_post_metrics])),
            "ruin_density": float(np.mean([m["ruin_density"] for m in all_post_metrics])),
        }
        total_obs = sum(m.get("n_land_obs", 0) for m in all_post_metrics)
    else:
        refined_avg = early_avg
        total_obs = 0
    
    print(f"\n  v11 Refined metrics (ALL {total_obs} observations): "
          f"surv={refined_avg['survival_rate']:.4f} sett={refined_avg['sett_density']:.4f} "
          f"port={refined_avg['port_density']:.5f} ruin={refined_avg['ruin_density']:.4f}")
    print(f"  Detection-only vs refined: "
          f"surv {early_avg['survival_rate']:.4f}→{refined_avg['survival_rate']:.4f} "
          f"sett {early_avg['sett_density']:.4f}→{refined_avg['sett_density']:.4f}")
    
    # ====================================================================
    # v15: DISABLED ENSEMBLE HEDGING — just use center candidate
    # ====================================================================
    # Ensemble hedging kills peak scores by 19+ weighted points.
    # Since only the best round counts, sharper predictions are better.
    # The geometric mean of perturbed candidates adds noise to high-entropy
    # cells where entropy-weighted scoring is concentrated.
    center_priors = get_regime_adapted_priors(state, refined_avg)
    candidates = [center_priors]
    candidate_weights = [1.0]
    
    # ====================================================================
    # v11: ADAPTIVE ENSEMBLE WEIGHTS — reweight candidates by observation likelihood
    # ====================================================================
    # Compute how well each candidate matches ALL observations across seeds.
    # Candidates that match observations better get higher weight.
    # This is empirical Bayes: posterior_weight ∝ prior_weight × likelihood.
    
    candidate_lls = [0.0] * len(candidates)
    total_obs_cells = 0
    
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]
        sett_set = {(s["x"], s["y"]) for s in state_data["settlements"] if s.get("alive")}
        cell_obs = all_cell_obs.get(si, {})
        
        for (cy, cx), obs in cell_obs.items():
            if obs.sum() < 1:
                continue
            if cy >= 40 or cx >= 40:
                continue
            cat = classify_cell(cx, cy, grid, sett_set)
            if cat in ("water", "mountain"):
                continue
            total_obs_cells += 1
            
            for ci, cand_priors in enumerate(candidates):
                p = cand_priors.get(cat)
                if p is None:
                    # v21 fallback: strip _ns{n} suffix first
                    base_cat = re.sub(r'_ns\d+$', '', cat)
                    p = cand_priors.get(base_cat)
                if p is None:
                    # Try fallback
                    base_cat = re.sub(r'_ns\d+$', '', cat)
                    for suffix in ["_w1", "_w2", "_w3p"]:
                        if base_cat.endswith(suffix):
                            p = cand_priors.get(base_cat[:-len(suffix)])
                            break
                    if p is None:
                        p = np.ones(6) / 6
                if isinstance(p, list):
                    p = np.array(p)
                p = np.maximum(p, PROB_FLOOR)
                p = p / p.sum()
                # Log-likelihood: sum of count[c] * log(p[c])
                for c in range(6):
                    if obs[c] > 0:
                        candidate_lls[ci] += obs[c] * np.log(p[c])
    
    # Reweight: w_new ∝ w_old × exp(LL_normalized)
    if total_obs_cells > 10:
        # Normalize LL per observation to prevent numerical overflow
        max_ll = max(candidate_lls)
        adaptive_weights = []
        for ci in range(len(candidates)):
            # Use temperature scaling to control sharpness
            # Temperature=1.0 is pure likelihood, >1 smooths, <1 sharpens
            TEMP = 10.0  # Very conservative: hedging benefit > candidate selection
            log_w = np.log(candidate_weights[ci]) + (candidate_lls[ci] - max_ll) / TEMP
            adaptive_weights.append(log_w)
        
        # Softmax to get normalized weights
        max_lw = max(adaptive_weights)
        adaptive_weights = [np.exp(lw - max_lw) for lw in adaptive_weights]
        total_aw = sum(adaptive_weights)
        adaptive_weights = [w / total_aw for w in adaptive_weights]
        
        print(f"  v11 Adaptive ensemble weights (from {total_obs_cells} observed cells):")
        labels = ["center", "high", "low"]
        for ci in range(len(candidates)):
            print(f"    {labels[ci]}: {candidate_weights[ci]:.2f} → {adaptive_weights[ci]:.3f} (LL={candidate_lls[ci]:.0f})")
        
        ensemble_priors = ensemble_geometric_mean(candidates, adaptive_weights)
    else:
        print(f"  v11 Ensemble: using fixed weights (insufficient observations: {total_obs_cells})")
        ensemble_priors = ensemble_geometric_mean(candidates, candidate_weights)
    
    print(f"  Ensemble: {len(ensemble_priors)} categories")
    
    # ====================================================================
    # v17.1: Save observations to disk for potential resubmission
    # ====================================================================
    obs_cache_path = os.path.join(GT_DIR, f"_obs_cache_{round_id}.json")
    try:
        obs_serializable = {}
        for si, cell_obs in all_cell_obs.items():
            obs_serializable[str(si)] = {f"{y},{x}": obs.tolist() for (y, x), obs in cell_obs.items()}
        with open(obs_cache_path, 'w') as f:
            json.dump(obs_serializable, f)
        print(f"  Saved observation cache: {obs_cache_path}")
    except Exception as e:
        print(f"  Warning: could not save obs cache: {e}")

    # ====================================================================
    # Phase 4: v18 Cross-seed empirical priors + prediction + resubmit
    # ====================================================================
    # v18: Aggregate category observations across ALL seeds before blending.
    # With 5 seeds x ~1200 land cells each = ~6000 observations total.
    # This reduces stochastic noise from single-observation-per-cell dramatically.
    # v18 backtest: +6.27 avg over per-seed K=3 (79.32 vs 73.05 stochastic).
    # K=150 optimal for stochastic cross-seed (stochastic penalty only -0.48).
    # v20: Uniform K=100 — stochastic LOO shows higher K is ALWAYS better.
    # With single-observation-per-cell, noise is so high that trusting regime priors
    # (high K) beats trusting observations (low K) for ALL regimes and distances.
    # K=100: +3.47 avg over K_near=1/K_far=5 in 13-round stochastic LOO.
    EMPIRICAL_K_NEAR = 100     # inland d0-d3: high K (regime priors good, reduce noise)
    EMPIRICAL_K_FAR = 100       # inland d4+: same
    EMPIRICAL_K_DEFAULT = 100   # fallback
    EMPIRICAL_K_COAST = 25      # v24: raised from 15 — with wider sigmas + 80% floor, more trust in prior is better (+0.04 avg)
    # v22: PORT FLOOR — enforce minimum port probability on coastal cells.
    # Root cause: stochastic observations see zero ports ~77% of the time on cells
    # with 5% true port prob (5 obs × 95% miss = 77% chance of all zeros).
    # With K=15, alpha=0.25 on 5 obs → port gets crushed from 5% to 3.75%.
    # With finer v21 categories, some coastal cats have only 3-10 obs → worse.
    # Fix: after empirical blend, ensure coastal port >= PORT_FLOOR_FRAC × regime port.
    # This means observations can push port DOWN but not below 50% of what the
    # regime prior says. Backtested idea: should recover ~1-2 pts on port-heavy rounds.
    # v22.1: GENERALIZED channel floor — applies to ALL civilization channels
    # on ALL categories, not just ports on coastal.
    # Analysis shows ruins (1-2% true prob) get crushed by 90%+ on coastal (K=15)
    # and settlements at far distances (d5-d8) also vulnerable.
    # v22.2: OPTIMIZED via 16-round stochastic LOO grid search (backtest_floor.py)
    # Tested coast=[0.00-0.80] × inland=[0.00-0.50] + per-channel + K variants
    # Optimal: coast=0.80, inland=0.50, K_coast=15 (avg=86.81, +0.23 over no floor)
    # Higher floors dominate: empirical blend crushes rare channels aggressively
    # Per-channel floors don't beat uniform; lower K (5,8,10) all hurt
    FLOOR_FRAC_COAST = 0.80  # Don't let empirical crush below 80% of regime (was 50%)
    FLOOR_FRAC_INLAND = 0.50  # Moderate floor for K=100 categories (was 30%)
    FLOOR_MIN_PROB = 0.002    # Only apply floor if regime prior > 0.2% (ignore near-zero)

    # Step 1: Aggregate category observations across ALL seeds
    cross_seed_cat_sum = defaultdict(lambda: np.zeros(6))
    cross_seed_cat_n = defaultdict(int)
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]
        sett_set = {(s["x"], s["y"]) for s in state_data["settlements"] if s.get("alive")}
        cell_obs = all_cell_obs.get(si, {})
        for (cy, cx), obs in cell_obs.items():
            if obs.sum() > 0:
                cat = classify_cell(cx, cy, grid, sett_set)
                if cat not in ("water", "mountain"):
                    cross_seed_cat_sum[cat] += obs
                    cross_seed_cat_n[cat] += int(obs.sum())

    total_cross_obs = sum(cross_seed_cat_n.values())
    n_cross_cats = sum(1 for c in cross_seed_cat_n if cross_seed_cat_n[c] > 0)
    print(f"\n  v18 Cross-seed aggregation: {total_cross_obs} observations, "
          f"{n_cross_cats} categories")

    # Step 2: Build shared empirical priors (same for all seeds)
    cat_updated_priors = {}
    for cat in set(list(ensemble_priors.keys()) + list(cross_seed_cat_sum.keys())):
        regime_p = ensemble_priors.get(cat)
        if regime_p is None:
            regime_p = np.ones(6) / 6
        if isinstance(regime_p, list):
            regime_p = np.array(regime_p)
        p = regime_p.copy()

        n = cross_seed_cat_n.get(cat, 0)
        if n > 0 and cat not in ("water", "mountain"):
            emp_p = cross_seed_cat_sum[cat] / cross_seed_cat_sum[cat].sum()
            # v20.1: Per-category K — coastal cells get lower K for port signal
            K = EMPIRICAL_K_DEFAULT
            if cat.startswith("sett_inland"):
                K = EMPIRICAL_K_NEAR
            elif cat.startswith("sett_coastal"):
                K = EMPIRICAL_K_COAST  # coastal settlement: trust obs for port
            elif "coast" in cat and "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = EMPIRICAL_K_COAST if d <= 3 else EMPIRICAL_K_FAR
                except (ValueError, IndexError):
                    K = EMPIRICAL_K_DEFAULT
            elif "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = EMPIRICAL_K_NEAR if d <= 3 else EMPIRICAL_K_FAR
                except (ValueError, IndexError):
                    K = EMPIRICAL_K_DEFAULT
            alpha = n / (n + K)  # Bayesian weight
            p = alpha * emp_p + (1 - alpha) * regime_p
        cat_updated_priors[cat] = p

    # v22.1: Apply GENERALIZED channel floor on ALL categories
    # After empirical blend, ensure each civilization channel (sett, port, ruin)
    # stays >= FLOOR_FRAC × regime prior. This prevents stochastic zeros from
    # crushing rare-but-real probabilities.
    # Channels protected: 1=sett, 2=port, 3=ruin (civilization channels)
    # Channels NOT protected: 0=empty, 4=forest, 5=mountain (terrain, usually dominant)
    CIV_CHANNELS = [1, 2, 3]  # settlement, port, ruin
    floor_applied = 0
    floor_details = defaultdict(int)  # channel -> count
    for cat in cat_updated_priors:
        if cat in ("water", "mountain"):
            continue
        regime_p = ensemble_priors.get(cat)
        if regime_p is None:
            base_cat = re.sub(r'_ns\d+$', '', cat)
            regime_p = ensemble_priors.get(base_cat)
        if regime_p is None:
            continue
        if isinstance(regime_p, list):
            regime_p = np.array(regime_p)
        
        is_coastal = "coast" in cat or cat.startswith("sett_coastal")
        floor_frac = FLOOR_FRAC_COAST if is_coastal else FLOOR_FRAC_INLAND
        
        p = cat_updated_priors[cat]
        if isinstance(p, list):
            p = np.array(p)
        
        modified = False
        p = p.copy()
        total_deficit = 0.0
        for ch in CIV_CHANNELS:
            ch_floor = floor_frac * regime_p[ch]
            if ch_floor > FLOOR_MIN_PROB and p[ch] < ch_floor:
                total_deficit += ch_floor - p[ch]
                p[ch] = ch_floor
                modified = True
                ch_names = {1: 'sett', 2: 'port', 3: 'ruin'}
                floor_details[ch_names[ch]] += 1
        
        if modified:
            # Redistribute deficit from terrain channels (0=empty, 4=forest)
            terrain_mass = p[0] + p[4]
            if terrain_mass > total_deficit:
                scale = (terrain_mass - total_deficit) / terrain_mass
                p[0] *= scale
                p[4] *= scale
            p = p / p.sum()  # renormalize
            cat_updated_priors[cat] = p
            floor_applied += 1
    
    if floor_applied > 0:
        detail_str = ", ".join(f"{ch}={n}" for ch, n in sorted(floor_details.items()))
        print(f"  v22.1 Channel floor: {floor_applied} categories adjusted ({detail_str})")
        print(f"    Coastal floor={FLOOR_FRAC_COAST:.0%}, Inland floor={FLOOR_FRAC_INLAND:.0%}")


    # Log top categories
    top_cats = sorted(cross_seed_cat_n.items(), key=lambda x: -x[1])[:5]
    for cat, n in top_cats:
        K = EMPIRICAL_K_COAST if "coast" in cat else (EMPIRICAL_K_NEAR if any(cat.startswith(p) for p in ("sett_", "plains_d1", "plains_d2", "plains_d3", "forest_d1", "forest_d2", "forest_d3")) else EMPIRICAL_K_FAR)
        alpha = n / (n + K)
        print(f"    {cat}: {n} obs, K={K}, alpha={alpha:.2f}")

    # Step 3: Submit predictions for each seed using shared priors + cell-level update
    CELL_K = 30  # v24: conservative cell-level Bayesian update (+1.07 avg LOO)
    for si in range(n_seeds):
        state_data = details["initial_states"][si]
        grid = state_data["grid"]

        pred = build_prediction(grid, state_data["settlements"], cat_updated_priors,
                               learned_bias=state.get("learned_bias"))

        # v24: Cell-level conservative update — blend per-cell observations
        # with category prediction. K_cell=30 → alpha=0.143 with 5 obs.
        # Captures cell-specific signal that category aggregation misses.
        cell_obs = all_cell_obs.get(si, {})
        cell_updates = 0
        for (cy, cx), obs in cell_obs.items():
            n_obs = obs.sum()
            if n_obs < 1 or cy >= 40 or cx >= 40:
                continue
            if int(grid[cy][cx]) in (10, 5):  # skip water/mountain
                continue
            cell_emp = obs / n_obs
            alpha_cell = n_obs / (n_obs + CELL_K)
            blended = alpha_cell * cell_emp + (1 - alpha_cell) * pred[cy, cx]
            pred[cy, cx] = apply_floor(blended)
            cell_updates += 1
        if si == 0:
            print(f"  v24 Cell-level update: {cell_updates} cells, K_cell={CELL_K}, alpha={5/(5+CELL_K):.3f}")

        try:
            r = session.post(f"{BASE}/astar-island/submit", json={
                "round_id": round_id, "seed_index": si, "prediction": pred.tolist()
            }, timeout=30)
            status = "OK" if r.status_code == 200 else f"FAIL {r.status_code}"
            print(f"  Seed {si} resubmitted (v18 cross-seed): {status}")
        except Exception as e:
            print(f"  Seed {si} resubmit ERROR: {e}")
        time.sleep(0.6)


def download_ground_truth(round_id, n_seeds):
    """Download ground truth for a completed round."""
    os.makedirs(GT_DIR, exist_ok=True)
    results = []

    for seed in range(n_seeds):
        fpath = f"{GT_DIR}/{round_id}_seed{seed}.json"
        if os.path.exists(fpath):
            results.append(fpath)
            continue

        try:
            r = session.get(f"{BASE}/astar-island/analysis/{round_id}/{seed}", timeout=15)
            if r.status_code == 200:
                with open(fpath, 'w') as f:
                    json.dump(r.json(), f)
                results.append(fpath)
                print(f"  Downloaded GT: round={round_id[:8]} seed={seed}")
            else:
                print(f"  GT unavailable: round={round_id[:8]} seed={seed} ({r.status_code})")
        except Exception as e:
            print(f"  GT download error: {e}")
        time.sleep(0.3)

    return results


def recalibrate_priors():
    """Recalibrate priors from ALL available ground truth.
    
    v5.1: Returns averaged priors, per-round priors, survival rates, AND round_metrics.
    round_metrics = {round_id: {sett_density, port_density, ruin_density}} for scaling.
    """
    gt_files = [f for f in os.listdir(GT_DIR) if f.endswith('.json')] if os.path.exists(GT_DIR) else []
    if not gt_files:
        print("  No ground truth files available for recalibration.")
        return None, {}, {}, {}, 0

    # Group by round
    round_files = defaultdict(list)
    for fname in gt_files:
        round_id = fname.split("_seed")[0]
        round_files[round_id].append(fname)
    
    # Compute per-round priors, survival rates, and density metrics
    per_round_priors = {}
    per_round_survival = {}
    per_round_metrics = {}  # v5.1: sett/port/ruin density per round
    
    all_category_samples = defaultdict(list)
    total_seeds = 0
    
    for round_id, files in round_files.items():
        round_cats = defaultdict(list)
        round_survivals = []
        round_sett_densities = []
        round_port_densities = []
        round_ruin_densities = []
        
        for fname in files:
            fpath = os.path.join(GT_DIR, fname)
            try:
                with open(fpath) as f:
                    data = json.load(f)
                
                gt = np.array(data["ground_truth"])
                grid = data["initial_grid"]
                sett_set = {(x, y) for y in range(len(grid)) for x in range(len(grid[0])) 
                           if int(grid[y][x]) == 1}
                
                # Compute survival rate
                sett_list = list(sett_set)
                if sett_list:
                    surv = np.mean([gt[y][x][1] for x, y in sett_list])
                    round_survivals.append(surv)
                
                # Compute density metrics from GT
                H, W = len(grid), len(grid[0])
                land_cells = 0
                sett_cells = 0
                port_cells = 0
                ruin_cells = 0
                for y in range(H):
                    for x in range(W):
                        cat = classify_cell(x, y, grid, sett_set)
                        round_cats[cat].append(gt[y][x])
                        all_category_samples[cat].append(gt[y][x])
                        
                        # Count density from GT probabilities
                        if int(grid[y][x]) not in (10, 5):  # non-water, non-mountain
                            land_cells += 1
                            gt_probs = gt[y][x]
                            # Use expected value (probability) as density proxy
                            sett_cells += gt_probs[1]  # settlement prob
                            port_cells += gt_probs[2]  # port prob
                            ruin_cells += gt_probs[3]  # ruin prob
                
                if land_cells > 0:
                    round_sett_densities.append(sett_cells / land_cells)
                    round_port_densities.append(port_cells / land_cells)
                    round_ruin_densities.append(ruin_cells / land_cells)
                
                total_seeds += 1
            except Exception as e:
                print(f"  Error loading {fname}: {e}")
        
        # Per-round priors
        per_round_priors[round_id] = {}
        for cat, samples in round_cats.items():
            if len(samples) >= 3:
                per_round_priors[round_id][cat] = np.mean(samples, axis=0).tolist()
        
        # Per-round survival rate
        if round_survivals:
            per_round_survival[round_id] = float(np.mean(round_survivals))
        
        # Per-round density metrics (v5.1)
        if round_sett_densities:
            per_round_metrics[round_id] = {
                "sett_density": float(np.mean(round_sett_densities)),
                "port_density": float(np.mean(round_port_densities)),
                "ruin_density": float(np.mean(round_ruin_densities)),
            }
    
    # Averaged priors
    avg_priors = {}
    for cat, samples in all_category_samples.items():
        if len(samples) >= 3:
            avg_priors[cat] = np.mean(samples, axis=0).tolist()
    
    print(f"  Recalibrated from {total_seeds} seeds across {len(round_files)} rounds")
    print(f"  Categories: {len(avg_priors)}, per-round sets: {len(per_round_priors)}")
    for rid, surv in per_round_survival.items():
        m = per_round_metrics.get(rid, {})
        print(f"    Round {rid[:8]}: surv={surv:.4f} sett={m.get('sett_density',0):.4f} "
              f"port={m.get('port_density',0):.5f} ruin={m.get('ruin_density',0):.4f}")
    
    return avg_priors, per_round_priors, per_round_survival, per_round_metrics, total_seeds


# ============================================================================
# MAIN LOOP — v5
# ============================================================================

def main():
    state = load_state()

    print(f"=== Astar Auto-Solver v24 — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} ===")
    print(f"Known GT seeds: {state['total_gt_seeds']}")
    print(f"Submitted rounds: {len(state['submitted_rounds'])}")
    print(f"Floor: {PROB_FLOOR}")
    print(f"Regime library: {len(state.get('round_priors', {}))} rounds")

    # 1. Get all rounds
    rounds = get_all_rounds()
    if not rounds:
        print("No rounds available.")
        save_state(state)
        return "NO_ROUNDS"

    active_rounds = [r for r in rounds if r["status"] == "active"]
    completed_rounds = [r for r in rounds if r["status"] == "completed"]

    result_summary = []

    # ==========================================
    # v5 FIX: Download GT and recalibrate FIRST
    # ==========================================
    new_gt_downloaded = False
    for rnd in completed_rounds:
        rid = rnd["id"]
        if rid in state["learned_rounds"]:
            continue

        print(f"\n--- Learning from completed Round #{rnd['round_number']} ---")
        n_seeds = rnd.get("seeds_count") or 5
        details = get_round_details(rid)
        if details:
            n_seeds = details.get("seeds_count", 5)

        gt_files = download_ground_truth(rid, n_seeds)
        if gt_files:
            state["learned_rounds"].append(rid)
            new_gt_downloaded = True
            result_summary.append(f"Round #{rnd['round_number']}: learned from {len(gt_files)} seeds")

    # Recalibrate if new GT
    if new_gt_downloaded:
        print(f"\n--- Recalibrating priors (v5.1: with regime library + metrics) ---")
        avg_priors, round_priors, round_survival, round_metrics, n_seeds = recalibrate_priors()
        if avg_priors:
            state["priors"] = avg_priors
            state["round_priors"] = round_priors
            state["round_survival_rates"] = round_survival
            state["round_metrics"] = round_metrics  # v5.1: density metrics for scaling
            state["total_gt_seeds"] = n_seeds
            result_summary.append(f"Recalibrated from {n_seeds} GT seeds, {len(round_priors)} regime sets")

    # ==========================================
    # v16.1: Learn bias corrections from scored rounds
    # ==========================================
    if new_gt_downloaded:
        print(f"\n--- v16.1: Learning bias corrections from GT ---")
        bias_sums = defaultdict(lambda: np.zeros(6))
        bias_counts = defaultdict(int)
        
        gt_files_all = [f for f in os.listdir(GT_DIR) if f.endswith('.json')] if os.path.exists(GT_DIR) else []
        for fname in gt_files_all:
            fpath = os.path.join(GT_DIR, fname)
            try:
                with open(fpath) as f:
                    data = json.load(f)
                gt_grid = np.array(data["ground_truth"])
                pred_grid = data.get("prediction")
                ig = data.get("initial_grid")
                if pred_grid is None or ig is None:
                    continue
                pred_grid = np.array(pred_grid)
                
                sett_set = set()
                for y in range(len(ig)):
                    for x in range(len(ig[0])):
                        if int(ig[y][x]) in (1, 2):
                            sett_set.add((x, y))
                
                for y in range(len(ig)):
                    for x in range(len(ig[0])):
                        cat = classify_cell(x, y, ig, sett_set)
                        if cat in ("water", "mountain"):
                            continue
                        bias_sums[cat] += gt_grid[y, x] - pred_grid[y, x]
                        bias_counts[cat] += 1
            except Exception:
                continue
        
        # Compute per-category average bias and store
        learned_bias = {}
        for cat in bias_sums:
            if bias_counts[cat] >= 20:  # need minimum samples
                learned_bias[cat] = (bias_sums[cat] / bias_counts[cat]).tolist()
        
        if learned_bias:
            state["learned_bias"] = learned_bias
            print(f"  Learned bias corrections for {len(learned_bias)} categories")
            # Show top biases
            top = sorted(learned_bias.items(), key=lambda x: max(abs(v) for v in x[1]), reverse=True)[:5]
            for cat, bias in top:
                print(f"    {cat}: {[f'{b:+.4f}' for b in bias]}")

    # Now get priors (freshly recalibrated if applicable)
    priors = get_priors(state)

    # ==========================================
    # Handle active rounds — submit predictions
    # ==========================================
    for rnd in active_rounds:
        rid = rnd["id"]
        print(f"\n--- Active Round #{rnd['round_number']} (closes {rnd['closes_at']}) ---")

        if rid in state["submitted_rounds"]:
            prev = state["submitted_rounds"][rid]
            # v10: Allow re-running if only Phase 1 was completed (need Phase 2)
            if prev.get("phase") == "v10_blend_only":
                print(f"  Phase 1 done, continuing to Phase 2 (adaptive queries)...")
            elif prev.get("phase") in ("v12_ensemble", "v20_empirical", "v22_floor", "v22.2_floor"):
                # Already fully submitted with empirical + floor. Queries exhausted.
                print(f"  Already submitted {prev.get('version')} ({prev.get('phase')}). Skipping.")
                result_summary.append(f"Round #{rnd['round_number']}: already submitted {prev.get('version')}")
                continue
            elif prev.get("floor") == PROB_FLOOR and prev.get("phase") not in (None, "v10_blend_only"):
                # Any completed submission with current floor — skip
                print(f"  Already submitted {prev.get('version')} ({prev.get('phase')}). Skipping.")
                result_summary.append(f"Round #{rnd['round_number']}: already submitted {prev.get('version')}")
                continue
            else:
                print(f"  Previous submission was {prev.get('version', 'unknown')}. Re-running with v22.2...")

        details = get_round_details(rid)
        if not details:
            continue

        # v11 Phase 1: Quick regime detection (survival only) + blend-only priors
        phase1_done = (rid in state["submitted_rounds"] and 
                       state["submitted_rounds"][rid].get("phase") == "v10_blend_only")
        
        if not phase1_done:
            # R6 lesson: blend-only=76.4 vs bad-scaling=56.6
            n_seeds = details["seeds_count"]
            phase1_metrics = []
            for si in range(n_seeds):
                state_data = details["initial_states"][si]
                metrics, _, qused = detect_regime(
                    rid, si, state_data["grid"], state_data["settlements"], 1  # Just 1 query
                )
                phase1_metrics.append(metrics)
                time.sleep(0.3)
            
            avg_surv = float(np.mean([m["survival_rate"] for m in phase1_metrics]))
            avg_sett = float(np.mean([m["sett_density"] for m in phase1_metrics]))
            avg_port = float(np.mean([m["port_density"] for m in phase1_metrics]))
            print(f"  v11 Phase 1: Quick detection surv={avg_surv:.4f} sett={avg_sett:.4f} port={avg_port:.5f}")
            
            # v11: Use 3D matching even in Phase 1 for better initial priors
            blend_priors = get_blend_only_priors(state, avg_surv, avg_sett, avg_port)
            print(f"  Phase 1: Submitting 3D blend-only priors (safety net)...")
            seeds_ok = submit_predictions(rid, details, blend_priors)

            if seeds_ok:
                state["submitted_rounds"][rid] = {
                    "seeds_submitted": seeds_ok,
                    "round_number": rnd["round_number"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "phase": "v10_blend_only",
                    "version": "v24",
                    "floor": PROB_FLOOR,
                    "phase1_metrics": {
                        "survival_rate": avg_surv,
                        "sett_density": avg_sett,
                        "port_density": avg_port,
                    },
                }
                save_state(state)
        else:
            print(f"  Phase 1 already completed. Continuing to Phase 2...")

        # v11 Phase 2-4: Post-query density + ensemble hedging + resubmit
        print(f"  Phase 2-4: v11 post-query density + ensemble hedging + resubmit...")
        run_adaptive_queries_and_resubmit(rid, details, state)

        state["submitted_rounds"][rid]["phase"] = "v20_empirical"
        state["submitted_rounds"][rid]["version"] = "v24"
        save_state(state)
        n_submitted = state["submitted_rounds"][rid].get("seeds_submitted", [])
        result_summary.append(f"Round #{rnd['round_number']}: submitted v22 ({len(n_submitted)} seeds)")

    # ==========================================
    # Check scores
    # ==========================================
    try:
        my_rounds = session.get(f"{BASE}/astar-island/my-rounds", timeout=15).json()
        for mr in my_rounds:
            rid = mr["id"]
            if mr.get("round_score") is not None:
                old_score = state["scores"].get(rid, {}).get("score")
                new_score = mr["round_score"]
                state["scores"][rid] = {
                    "round_number": mr["round_number"],
                    "score": new_score,
                    "rank": mr.get("rank"),
                    "total_teams": mr.get("total_teams"),
                    "seed_scores": mr.get("seed_scores"),
                }
                rn = mr["round_number"]
                rk = mr.get("rank", "?")
                tt = mr.get("total_teams", "?")
                print(f"\n  Score: Round #{rn} = {new_score:.2f} (rank {rk}/{tt})")
                seeds = mr.get("seed_scores", [])
                if seeds:
                    print(f"    Seeds: {[f'{s:.1f}' for s in seeds]}")

                if old_score is None or abs(new_score - old_score) > 0.01:
                    result_summary.append(f"Round #{rn} scored: {new_score:.2f} (rank {rk}/{tt})")
    except Exception as e:
        print(f"Score check error: {e}")

    save_state(state)

    summary = "; ".join(result_summary) if result_summary else "No new activity"
    print(f"\n=== Done: {summary} ===")
    return summary


if __name__ == "__main__":
    try:
        result = main()
        print(f"\nRESULT: {result}")
    except Exception as e:
        # Last-resort safety: save state even if main() crashes
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        try:
            state = load_state()
            state["last_error"] = str(e)
            save_state(state)
            print("State saved despite error.")
        except:
            print("Could not save state after error.")
