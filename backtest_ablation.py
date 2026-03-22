#!/usr/bin/env python3
"""
Ablation Study: Which v23 changes matter most?

Full factorial (2^3 = 8 configs) over three proposed changes:
  S: Sigma widening (S=0.05, SETT=0.10, PORT=0.005) + Min-K loosening (k=2, frac=0.04)
  C: Clamp tightening [0.90, 1.5]
  P: PROB_FLOOR raising to 5e-5

Baseline (v22.3):
  SIGMA_S=0.03, SIGMA_SETT=0.05, SIGMA_PORT=0.002
  Min-K k=4, frac=0.08
  Clamp [0.60, 5.0]
  PROB_FLOOR=7.5e-6
  K_coast=15, K_inland=100, FLOOR_FRAC_COAST=0.80, FLOOR_FRAC_INLAND=0.50
  sett_mult=1.15, no port_coast_mult, no learned bias

16-round stochastic LOO, 5 seeds, 1 sample/cell/seed.
"""

import numpy as np
import json
import os
import re
import time
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GT_DIR = os.path.join(SCRIPT_DIR, "astar_ground_truth")
STATE_FILE = os.path.join(SCRIPT_DIR, "astar_state.json")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "backtest_ablation_results.json")

# Fixed parameters (v22.3 baseline, not varied in this study)
K_COAST = 15
K_INLAND = 100
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
FLOOR_MIN_PROB = 0.002
SETT_MULT = 1.15  # v22.3: sett correction only

# ============================================================================
# CELL CLASSIFICATION (from astar_auto.py / backtest_floor.py)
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
    return sum(1 for sx, sy in sett_set if max(abs(x - sx), abs(y - sy)) <= 3)

def classify_cell(x, y, grid, sett_set):
    code = int(grid[y][x])
    if (x, y) in sett_set:
        base = "sett_coastal" if is_adj_water(x, y, grid) else "sett_inland"
        ns = count_setts_d3(x, y, sett_set)
        return f"{base}_ns{min(ns, 4)}"
    if code == 10:
        return "water"
    if code == 5:
        return "mountain"
    d = min(get_dist(x, y, sett_set), 8)
    coastal = is_adj_water(x, y, grid)
    terrain = "forest" if code == 4 else "plains"
    ns = count_setts_d3(x, y, sett_set)
    ns_bin = f"_ns{min(ns, 4)}"
    if coastal:
        nw = count_water_neighbors(x, y, grid)
        nw_bin = "w1" if nw <= 1 else ("w2" if nw == 2 else "w3p")
        return f"{terrain}_coast_d{d}_{nw_bin}{ns_bin}"
    return f"{terrain}_d{d}{ns_bin}"

def apply_floor(dist, prob_floor):
    d = np.maximum(dist, prob_floor)
    return d / d.sum()


# ============================================================================
# REGIME BLENDING (parameterised sigma + min-K)
# ============================================================================

def apocalyptic_transform(base_priors):
    DIST_SCALES = {1: 0.05, 2: 0.006, 3: 0.0003}
    transformed = {}
    for cat, prior in base_priors.items():
        p = np.array(prior).copy() if isinstance(prior, list) else prior.copy()
        if cat in ("water", "mountain"):
            transformed[cat] = p
            continue
        if "sett" in cat:
            scale = 0.055
        elif "_d" in cat:
            try:
                d = int(cat.split("_d")[-1].split("_")[0])
                scale = DIST_SCALES.get(d, 0.0003 if d <= 3 else 0.0)
            except:
                scale = 0.0003
        else:
            scale = 0.0003
        old_civ = p[1] + p[2] + p[3]
        p[1] *= scale; p[2] *= scale; p[3] *= scale
        new_civ = p[1] + p[2] + p[3]
        freed = old_civ - new_civ
        terrain_mass = p[0] + p[4]
        if terrain_mass > 0:
            p[0] += freed * (p[0] / terrain_mass)
            p[4] += freed * (p[4] / terrain_mass)
        else:
            p[0] += freed
        p = np.maximum(p, 0.0)
        total = p.sum()
        if total > 0: p = p / total
        transformed[cat] = p
    return transformed


def get_blend_only_priors(round_priors, round_survival, round_metrics,
                          obs_surv, obs_sett=None, obs_port=None,
                          sigma_s=0.03, sigma_sett=0.05, sigma_port=0.002,
                          min_k=4, min_frac=0.08):
    """Blend-only priors (no density scaling), parameterised sigma + min-K."""
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    if obs_surv < 0.05:
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best_rid = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            return {k: np.array(v) for k, v in round_priors[best_rid].items()}
        else:
            avg = {}
            for rid in valid_rids:
                for cat, p in round_priors[rid].items():
                    if cat not in avg: avg[cat] = np.zeros(6)
                    avg[cat] += np.array(p)
            for cat in avg: avg[cat] /= len(valid_rids)
            return apocalyptic_transform(avg)

    if obs_surv < 0.12:
        below = [(rid, s) for rid, s in round_survival.items() if s <= obs_surv and rid in round_priors]
        above = [(rid, s) for rid, s in round_survival.items() if s > obs_surv and rid in round_priors]
        if below and above:
            best_below = max(below, key=lambda x: x[1])[0]
            best_above = min(above, key=lambda x: x[1])[0]
            s_lo, s_hi = round_survival[best_below], round_survival[best_above]
            t = (obs_surv - s_lo) / max(s_hi - s_lo, 0.001)
            t = max(0, min(1, t))
            all_cats = set(round_priors[best_below].keys()) | set(round_priors[best_above].keys())
            return {cat: (1-t)*np.array(round_priors[best_below].get(cat, [1/6]*6)) +
                         t*np.array(round_priors[best_above].get(cat, [1/6]*6)) for cat in all_cats}
        elif below:
            return {k: np.array(v) for k, v in round_priors[max(below, key=lambda x: x[1])[0]].items()}
        elif above:
            return {k: np.array(v) for k, v in round_priors[min(above, key=lambda x: x[1])[0]].items()}

    # Normal regime: 3D matching
    use_3d = obs_sett is not None and obs_port is not None and round_metrics and obs_sett > 0.001
    weights = {}
    for rid in valid_rids:
        ds = abs(round_survival[rid] - obs_surv)
        if use_3d:
            m = round_metrics.get(rid, {})
            dd = abs(m.get("sett_density", 0.1) - obs_sett)
            dp = abs(m.get("port_density", 0.005) - obs_port)
            w = np.exp(-0.5 * ((ds/sigma_s)**2 + (dd/sigma_sett)**2 + (dp/sigma_port)**2))
        else:
            w = np.exp(-0.5 * (ds / sigma_s) ** 2)
        weights[rid] = w

    # Min-K floor
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = min_frac * total_w
        for r in sorted_rids[:min_k]:
            weights[r] = max(weights[r], min_w)
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

    all_cats = set()
    for rid in valid_rids:
        all_cats.update(round_priors[rid].keys())

    blended = {}
    for cat in all_cats:
        blended_dist = np.zeros(6)
        w_used = 0
        for rid, w in weights.items():
            if cat in round_priors[rid]:
                blended_dist += w * np.array(round_priors[rid][cat])
                w_used += w
        if w_used > 0:
            blended[cat] = blended_dist / w_used
        else:
            blended[cat] = np.ones(6) / 6
    return blended


def get_regime_adapted_priors(round_priors, round_survival, round_metrics, observed_metrics,
                               sigma_s=0.03, sigma_sett=0.05, sigma_port=0.002,
                               min_k=4, min_frac=0.08,
                               clamp_lo=0.60, clamp_hi=5.0):
    """Full regime-adapted priors with density scaling. Parameterised."""
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        return get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv,
                                     sigma_s=sigma_s, sigma_sett=sigma_sett, sigma_port=sigma_port,
                                     min_k=min_k, min_frac=min_frac)

    if obs_surv < 0.05:
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            return {k: np.array(v) for k, v in round_priors[best].items()}
        avg = {}
        for rid in valid_rids:
            for cat, p in round_priors[rid].items():
                if cat not in avg: avg[cat] = np.zeros(6)
                avg[cat] += np.array(p)
        for cat in avg: avg[cat] /= len(valid_rids)
        return apocalyptic_transform(avg)

    if obs_surv < 0.12:
        below = [(rid, s) for rid, s in round_survival.items() if s <= obs_surv and rid in round_priors]
        above = [(rid, s) for rid, s in round_survival.items() if s > obs_surv and rid in round_priors]
        if below and above:
            best_below = max(below, key=lambda x: x[1])[0]
            best_above = min(above, key=lambda x: x[1])[0]
            s_lo, s_hi = round_survival[best_below], round_survival[best_above]
            t = (obs_surv - s_lo) / max(s_hi - s_lo, 0.001)
            t = max(0, min(1, t))
            all_cats = set(round_priors[best_below].keys()) | set(round_priors[best_above].keys())
            return {cat: (1-t)*np.array(round_priors[best_below].get(cat, [1/6]*6)) +
                         t*np.array(round_priors[best_above].get(cat, [1/6]*6)) for cat in all_cats}
        elif below:
            return {k: np.array(v) for k, v in round_priors[max(below, key=lambda x: x[1])[0]].items()}
        elif above:
            return {k: np.array(v) for k, v in round_priors[min(above, key=lambda x: x[1])[0]].items()}

    # Normal regime: 3D matching with density scaling
    use_3d = round_metrics and obs_sett > 0.001
    weights = {}
    for rid in valid_rids:
        ds = abs(round_survival[rid] - obs_surv)
        if use_3d:
            m = round_metrics.get(rid, {})
            dd = abs(m.get("sett_density", 0.1) - obs_sett)
            dp = abs(m.get("port_density", 0.005) - obs_port)
            w = np.exp(-0.5 * ((ds/sigma_s)**2 + (dd/sigma_sett)**2 + (dp/sigma_port)**2))
        else:
            w = np.exp(-0.5 * (ds / sigma_s) ** 2)
        weights[rid] = w

    # Min-K floor
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = min_frac * total_w
        for r in sorted_rids[:min_k]:
            weights[r] = max(weights[r], min_w)
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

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
                    eff_sett = max(obs_sett, 0.01)
                    eff_port = max(obs_port, 0.001)
                    eff_ruin = max(obs_ruin, 0.001)
                    ss = max(clamp_lo, min(clamp_hi, eff_sett / max(m.get("sett_density", eff_sett), 0.0001)))
                    ps = max(clamp_lo, min(clamp_hi, eff_port / max(m.get("port_density", eff_port), 0.00001)))
                    rs = max(clamp_lo, min(clamp_hi, eff_ruin / max(m.get("ruin_density", eff_ruin), 0.0001)))
                    p[1] *= ss; p[2] *= ps; p[3] *= rs
                    total = p.sum()
                    if total > 0: p = p / total
                blended_dist += w * p
                w_used += w
        if w_used > 0:
            blended[cat] = blended_dist / w_used
        else:
            blended[cat] = np.ones(6) / 6
    return blended


# ============================================================================
# EMPIRICAL BLEND + CHANNEL FLOOR
# ============================================================================

def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n):
    """Run empirical Bayesian blend + channel floor (fixed K/floor params)."""
    cat_updated_priors = {}
    for cat in set(list(ensemble_priors.keys()) + list(cat_obs_sum.keys())):
        regime_p = ensemble_priors.get(cat)
        if regime_p is None:
            regime_p = np.ones(6) / 6
        if isinstance(regime_p, list):
            regime_p = np.array(regime_p)
        p = regime_p.copy()

        n = cat_obs_n.get(cat, 0)
        if n > 0 and cat not in ("water", "mountain"):
            emp_p = cat_obs_sum[cat] / cat_obs_sum[cat].sum()

            # Per-category K
            K = K_INLAND
            if cat.startswith("sett_inland"):
                K = K_INLAND
            elif cat.startswith("sett_coastal"):
                K = K_COAST
            elif "coast" in cat and "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_COAST if d <= 3 else K_INLAND
                except (ValueError, IndexError):
                    K = K_INLAND
            elif "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_INLAND
                except (ValueError, IndexError):
                    K = K_INLAND

            alpha = n / (n + K)
            p = alpha * emp_p + (1 - alpha) * regime_p

        cat_updated_priors[cat] = p

    # Apply channel floor
    CIV_CHANNELS = [1, 2, 3]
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
        ff = FLOOR_FRAC_COAST if is_coastal else FLOOR_FRAC_INLAND

        p = cat_updated_priors[cat]
        if isinstance(p, list):
            p = np.array(p)
        p = p.copy()

        modified = False
        total_deficit = 0.0
        for ch in CIV_CHANNELS:
            ch_floor = ff * regime_p[ch]
            if ch_floor > FLOOR_MIN_PROB and p[ch] < ch_floor:
                total_deficit += ch_floor - p[ch]
                p[ch] = ch_floor
                modified = True

        if modified:
            terrain_mass = p[0] + p[4]
            if terrain_mass > total_deficit:
                scale = (terrain_mass - total_deficit) / terrain_mass
                p[0] *= scale
                p[4] *= scale
            p = p / p.sum()
            cat_updated_priors[cat] = p

    return cat_updated_priors


# ============================================================================
# SCORING
# ============================================================================

def entropy_weighted_kl_score(pred_grid, gt_grid):
    H, W = pred_grid.shape[:2]
    total_entropy = 0.0
    weighted_kl = 0.0
    for y in range(H):
        for x in range(W):
            gt = gt_grid[y, x]
            pred = pred_grid[y, x]
            gt_safe = np.maximum(gt, 1e-15)
            entropy = -np.sum(gt_safe * np.log(gt_safe))
            if entropy < 1e-10:
                continue
            pred_safe = np.maximum(pred, 1e-15)
            kl = np.sum(gt_safe * np.log(gt_safe / pred_safe))
            total_entropy += entropy
            weighted_kl += entropy * kl
    if total_entropy > 0:
        avg_kl = weighted_kl / total_entropy
    else:
        avg_kl = 0.0
    return 100.0 * np.exp(-3.0 * avg_kl)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_gt_data():
    files = [f for f in os.listdir(GT_DIR) if f.endswith('.json') and not f.startswith('_')]
    rounds = defaultdict(list)
    for fname in files:
        round_id = fname.split("_seed")[0]
        fpath = os.path.join(GT_DIR, fname)
        with open(fpath) as f:
            data = json.load(f)
        rounds[round_id].append(data)
    return dict(rounds)


def compute_round_priors_and_metrics(round_data_list):
    round_cats = defaultdict(list)
    survivals = []
    sett_densities = []
    port_densities = []
    ruin_densities = []

    for data in round_data_list:
        gt = np.array(data["ground_truth"])
        grid = data["initial_grid"]
        H, W = len(grid), len(grid[0])
        sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

        sett_list = list(sett_set)
        if sett_list:
            surv = np.mean([gt[y][x][1] for x, y in sett_list])
            survivals.append(surv)

        land_cells = 0
        s_cells = p_cells = r_cells = 0
        for y in range(H):
            for x in range(W):
                cat = classify_cell(x, y, grid, sett_set)
                round_cats[cat].append(gt[y][x])
                if int(grid[y][x]) not in (10, 5):
                    land_cells += 1
                    s_cells += gt[y][x][1]
                    p_cells += gt[y][x][2]
                    r_cells += gt[y][x][3]

        if land_cells > 0:
            sett_densities.append(s_cells / land_cells)
            port_densities.append(p_cells / land_cells)
            ruin_densities.append(r_cells / land_cells)

    priors = {}
    for cat, samples in round_cats.items():
        if len(samples) >= 3:
            priors[cat] = np.mean(samples, axis=0).tolist()

    survival = float(np.mean(survivals)) if survivals else 0.3
    metrics = {
        "sett_density": float(np.mean(sett_densities)) if sett_densities else 0.1,
        "port_density": float(np.mean(port_densities)) if port_densities else 0.005,
        "ruin_density": float(np.mean(ruin_densities)) if ruin_densities else 0.01,
    }
    return priors, survival, metrics


def simulate_stochastic_obs(gt_data, rng, n_seeds=5):
    grid = gt_data["initial_grid"]
    gt = np.array(gt_data["ground_truth"])
    H, W = len(grid), len(grid[0])
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    cat_obs_sum = defaultdict(lambda: np.zeros(6))
    cat_obs_n = defaultdict(int)

    for obs_seed in range(n_seeds):
        for y in range(H):
            for x in range(W):
                cat = classify_cell(x, y, grid, sett_set)
                if cat in ("water", "mountain"):
                    continue
                gt_probs = gt[y, x]
                gt_probs_safe = np.maximum(gt_probs, 0)
                total = gt_probs_safe.sum()
                if total > 0:
                    gt_probs_safe = gt_probs_safe / total
                else:
                    gt_probs_safe = np.ones(6) / 6
                sampled_class = rng.choice(6, p=gt_probs_safe)
                obs = np.zeros(6)
                obs[sampled_class] = 1
                cat_obs_sum[cat] += obs
                cat_obs_n[cat] += 1

    return cat_obs_sum, cat_obs_n


def compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n):
    total_obs = 0
    total_sett = 0
    total_port = 0
    total_ruin = 0
    for cat in cat_obs_n:
        if cat in ("water", "mountain"):
            continue
        obs = cat_obs_sum[cat]
        total_obs += obs.sum()
        total_sett += obs[1]
        total_port += obs[2]
        total_ruin += obs[3]
    if total_obs > 0:
        return {
            "sett_density": total_sett / total_obs,
            "port_density": total_port / total_obs,
            "ruin_density": total_ruin / total_obs,
        }
    return {"sett_density": 0.1, "port_density": 0.005, "ruin_density": 0.01}


def build_prediction(grid, priors, prob_floor):
    """Build 40x40x6 prediction. v22.3 baseline: sett*1.15, no port_coast_mult."""
    H, W = len(grid), len(grid[0])
    pred = np.zeros((H, W, 6))
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    for y in range(H):
        for x in range(W):
            cat = classify_cell(x, y, grid, sett_set)
            prior = priors.get(cat)
            if prior is None:
                base_cat = re.sub(r'_ns\d+$', '', cat)
                prior = priors.get(base_cat)
            if prior is None:
                base_cat = re.sub(r'_ns\d+$', '', cat)
                for suffix in ["_w1", "_w2", "_w3p"]:
                    if base_cat.endswith(suffix):
                        prior = priors.get(base_cat[:-len(suffix)])
                        break
                if prior is None and "coast" in cat:
                    base = cat.split("_coast")[0] + "_d" + cat.split("_d")[-1].split("_")[0] if "_d" in cat else cat
                    base = re.sub(r'_ns\d+$', '', base)
                    prior = priors.get(base, np.ones(6) / 6)
                elif prior is None:
                    prior = np.ones(6) / 6
            if isinstance(prior, list):
                prior = np.array(prior)

            # v22.3 bias corrections: sett*1.15 only, NO port_coast_mult
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= SETT_MULT
                total = prior.sum()
                if total > 0: prior = prior / total

            pred[y, x] = apply_floor(prior, prob_floor)

    return pred


# ============================================================================
# ABLATION CONFIGS
# ============================================================================

# Baseline (v22.3) values
BASE_SIGMA_S = 0.03
BASE_SIGMA_SETT = 0.05
BASE_SIGMA_PORT = 0.002
BASE_MIN_K = 4
BASE_MIN_FRAC = 0.08
BASE_CLAMP_LO = 0.60
BASE_CLAMP_HI = 5.0
BASE_PROB_FLOOR = 7.5e-6

# v23 proposed values
V23_SIGMA_S = 0.05
V23_SIGMA_SETT = 0.10
V23_SIGMA_PORT = 0.005
V23_MIN_K = 2
V23_MIN_FRAC = 0.04
V23_CLAMP_LO = 0.90
V23_CLAMP_HI = 1.5
V23_PROB_FLOOR = 5e-5

def make_config(use_S, use_C, use_P):
    """Build a config dict based on which changes are enabled."""
    return {
        "sigma_s":    V23_SIGMA_S    if use_S else BASE_SIGMA_S,
        "sigma_sett": V23_SIGMA_SETT if use_S else BASE_SIGMA_SETT,
        "sigma_port": V23_SIGMA_PORT if use_S else BASE_SIGMA_PORT,
        "min_k":      V23_MIN_K      if use_S else BASE_MIN_K,
        "min_frac":   V23_MIN_FRAC   if use_S else BASE_MIN_FRAC,
        "clamp_lo":   V23_CLAMP_LO   if use_C else BASE_CLAMP_LO,
        "clamp_hi":   V23_CLAMP_HI   if use_C else BASE_CLAMP_HI,
        "prob_floor": V23_PROB_FLOOR  if use_P else BASE_PROB_FLOOR,
    }

CONFIGS = [
    {"name": "1_baseline",  "S": False, "C": False, "P": False},
    {"name": "2_S_only",    "S": True,  "C": False, "P": False},
    {"name": "3_C_only",    "S": False, "C": True,  "P": False},
    {"name": "4_P_only",    "S": False, "C": False, "P": True},
    {"name": "5_S+C",       "S": True,  "C": True,  "P": False},
    {"name": "6_S+P",       "S": True,  "C": False, "P": True},
    {"name": "7_C+P",       "S": False, "C": True,  "P": True},
    {"name": "8_S+C+P",     "S": True,  "C": True,  "P": True},
]


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_ablation():
    print("=" * 80)
    print("ABLATION STUDY: Which v23 changes matter most?")
    print("=" * 80)
    print()
    print("Changes under test:")
    print(f"  S: Sigma widening ({BASE_SIGMA_S}->{V23_SIGMA_S}, {BASE_SIGMA_SETT}->{V23_SIGMA_SETT}, "
          f"{BASE_SIGMA_PORT}->{V23_SIGMA_PORT}) + Min-K loosening (k={BASE_MIN_K}->{V23_MIN_K}, "
          f"frac={BASE_MIN_FRAC}->{V23_MIN_FRAC})")
    print(f"  C: Clamp tightening [{BASE_CLAMP_LO},{BASE_CLAMP_HI}] -> [{V23_CLAMP_LO},{V23_CLAMP_HI}]")
    print(f"  P: PROB_FLOOR {BASE_PROB_FLOOR} -> {V23_PROB_FLOOR}")
    print()

    # Load data
    print("Loading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded: {', '.join(r[:5] for r in round_ids)}")

    # Pre-compute per-round priors and metrics
    print("\nPre-computing per-round priors and metrics...")
    round_info = {}
    for rid in round_ids:
        priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid])
        round_info[rid] = {"priors": priors, "survival": survival, "metrics": metrics}
        print(f"  {rid[:8]}: surv={survival:.3f} sett={metrics['sett_density']:.4f} "
              f"port={metrics['port_density']:.5f}")

    # Pre-compute stochastic observations (1 sample/cell/seed, 5 seeds)
    print("\nPre-computing stochastic observations (5 seeds per round)...")
    rng = np.random.default_rng(42)
    stochastic_obs = {}
    for rid in round_ids:
        test_data = all_rounds[rid][0]
        cat_obs_sum, cat_obs_n = simulate_stochastic_obs(test_data, rng, n_seeds=5)
        obs_metrics = compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n)

        grid = test_data["initial_grid"]
        H, W = len(grid), len(grid[0])
        sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}
        sett_surv = 0
        sett_total = 0
        for (sx, sy) in sett_set:
            cat = classify_cell(sx, sy, grid, sett_set)
            if cat in cat_obs_sum:
                sett_surv += cat_obs_sum[cat][1]
                sett_total += cat_obs_sum[cat].sum()
        obs_surv = sett_surv / max(sett_total, 1)

        stochastic_obs[rid] = (cat_obs_sum, cat_obs_n, obs_metrics, obs_surv)

    print(f"\n{'='*80}")
    print(f"Running {len(CONFIGS)} configs x {len(round_ids)} rounds LOO backtest")
    print(f"{'='*80}")

    results = {}
    t0 = time.time()

    for ci, cfg in enumerate(CONFIGS):
        params = make_config(cfg["S"], cfg["C"], cfg["P"])
        config_scores = {}

        for test_rid in round_ids:
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[r]["priors"] for r in train_rids}
            train_survival = {r: round_info[r]["survival"] for r in train_rids}
            train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

            cat_obs_sum, cat_obs_n, obs_metrics, obs_surv = stochastic_obs[test_rid]

            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            # Get regime-adapted priors (parameterised sigma, min-K, clamp)
            ensemble_priors = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics,
                sigma_s=params["sigma_s"],
                sigma_sett=params["sigma_sett"],
                sigma_port=params["sigma_port"],
                min_k=params["min_k"],
                min_frac=params["min_frac"],
                clamp_lo=params["clamp_lo"],
                clamp_hi=params["clamp_hi"],
            )

            # Empirical blend (fixed K/floor params)
            blended = run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n)

            # Build prediction and score (parameterised PROB_FLOOR)
            test_data = all_rounds[test_rid][0]
            pred = build_prediction(test_data["initial_grid"], blended, params["prob_floor"])
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = score

        avg_score = np.mean(list(config_scores.values()))
        results[cfg["name"]] = {
            "scores": config_scores,
            "avg": avg_score,
            "S": cfg["S"],
            "C": cfg["C"],
            "P": cfg["P"],
            "params": params,
        }

        elapsed = time.time() - t0
        eta = elapsed / (ci + 1) * (len(CONFIGS) - ci - 1)
        print(f"  [{ci+1}/{len(CONFIGS)}] {cfg['name']:15s}  avg={avg_score:.4f}  "
              f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s ETA]")

    total_time = time.time() - t0
    print(f"\nTotal backtest time: {total_time:.1f}s")

    # ================================================================
    # REPORT
    # ================================================================
    print()
    print("=" * 80)
    print("RESULTS: All 8 configs ranked by avg score")
    print("=" * 80)

    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])

    print(f"\n{'Rank':<5} {'Config':<16} {'S':>3} {'C':>3} {'P':>3}  {'Avg Score':>10}")
    print("-" * 48)
    for i, (name, r) in enumerate(ranked):
        s_flag = "Y" if r["S"] else "."
        c_flag = "Y" if r["C"] else "."
        p_flag = "Y" if r["P"] else "."
        print(f"{i+1:<5} {name:<16} {s_flag:>3} {c_flag:>3} {p_flag:>3}  {r['avg']:>10.4f}")

    # Marginal effects
    print(f"\n{'='*80}")
    print("MARGINAL EFFECTS (avg of configs WITH change - avg of configs WITHOUT)")
    print("=" * 80)

    for change in ["S", "C", "P"]:
        with_change = [r["avg"] for r in results.values() if r[change]]
        without_change = [r["avg"] for r in results.values() if not r[change]]
        avg_with = np.mean(with_change)
        avg_without = np.mean(without_change)
        marginal = avg_with - avg_without
        print(f"  {change}: avg_with={avg_with:.4f}  avg_without={avg_without:.4f}  "
              f"marginal={marginal:+.4f}")

    # Interaction effects
    print(f"\n{'='*80}")
    print("INTERACTION EFFECTS")
    print("  Does X+Y > individual X + individual Y (over baseline)?")
    print("=" * 80)

    baseline_avg = results["1_baseline"]["avg"]

    pairs = [("S", "C", "5_S+C"), ("S", "P", "6_S+P"), ("C", "P", "7_C+P")]
    individual = {
        "S": results["2_S_only"]["avg"] - baseline_avg,
        "C": results["3_C_only"]["avg"] - baseline_avg,
        "P": results["4_P_only"]["avg"] - baseline_avg,
    }

    for a, b, combo_name in pairs:
        combo_delta = results[combo_name]["avg"] - baseline_avg
        sum_individual = individual[a] + individual[b]
        interaction = combo_delta - sum_individual
        synergy = "SYNERGY" if interaction > 0.001 else ("REDUNDANT" if interaction < -0.001 else "ADDITIVE")
        print(f"  {a}+{b}: combined={combo_delta:+.4f}  sum_individual={sum_individual:+.4f}  "
              f"interaction={interaction:+.4f}  [{synergy}]")

    # Triple interaction
    full_delta = results["8_S+C+P"]["avg"] - baseline_avg
    sum_all_individual = individual["S"] + individual["C"] + individual["P"]
    triple_interaction = full_delta - sum_all_individual
    synergy_3 = "SYNERGY" if triple_interaction > 0.001 else ("REDUNDANT" if triple_interaction < -0.001 else "ADDITIVE")
    print(f"\n  S+C+P: combined={full_delta:+.4f}  sum_individual={sum_all_individual:+.4f}  "
          f"interaction={triple_interaction:+.4f}  [{synergy_3}]")

    # Per-round comparison: baseline vs best
    print(f"\n{'='*80}")
    print("PER-ROUND SCORES: Baseline vs Best combined")
    print("=" * 80)

    best_name = ranked[0][0]
    best_result = ranked[0][1]

    print(f"\n{'Round':<12} {'Baseline':>10} {'Best ('+best_name+')':>20} {'Delta':>8} {'Surv':>6}")
    print("-" * 60)
    baseline_scores = results["1_baseline"]["scores"]
    for rid in round_ids:
        b_score = baseline_scores[rid]
        best_score = best_result["scores"][rid]
        delta = best_score - b_score
        surv = round_info[rid]["survival"]
        marker = " <--" if abs(delta) > 0.5 else ""
        print(f"  {rid[:10]:<12} {b_score:>10.2f} {best_score:>20.2f} {delta:>+8.2f} {surv:>6.3f}{marker}")

    print(f"\n  {'Average':<12} {results['1_baseline']['avg']:>10.4f} "
          f"{best_result['avg']:>20.4f} {best_result['avg'] - results['1_baseline']['avg']:>+8.4f}")

    # Individual change ranking
    print(f"\n{'='*80}")
    print("INDIVIDUAL CHANGE RANKING (delta over baseline)")
    print("=" * 80)
    for change, name in [("S", "2_S_only"), ("C", "3_C_only"), ("P", "4_P_only")]:
        delta = results[name]["avg"] - baseline_avg
        print(f"  {change} ({name}): {delta:+.4f}")

    # Save results
    serializable = {}
    for name, r in results.items():
        serializable[name] = {
            "avg": float(r["avg"]),
            "S": r["S"],
            "C": r["C"],
            "P": r["P"],
            "scores": {k: float(v) for k, v in r["scores"].items()},
            "params": {k: float(v) if isinstance(v, (int, float)) else v for k, v in r["params"].items()},
        }

    # Add analysis summary
    serializable["_analysis"] = {
        "marginal_effects": {},
        "interaction_effects": {},
        "best_config": best_name,
        "baseline_avg": float(baseline_avg),
        "best_avg": float(best_result["avg"]),
    }
    for change in ["S", "C", "P"]:
        with_c = np.mean([r["avg"] for r in results.values() if r[change]])
        without_c = np.mean([r["avg"] for r in results.values() if not r[change]])
        serializable["_analysis"]["marginal_effects"][change] = float(with_c - without_c)

    for a, b, combo_name in pairs:
        combo_delta = results[combo_name]["avg"] - baseline_avg
        sum_ind = individual[a] + individual[b]
        serializable["_analysis"]["interaction_effects"][f"{a}+{b}"] = {
            "combined": float(combo_delta),
            "sum_individual": float(sum_ind),
            "interaction": float(combo_delta - sum_ind),
        }

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to: {OUTPUT_FILE}")

    return results


if __name__ == "__main__":
    run_ablation()
