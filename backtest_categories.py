#!/usr/bin/env python3
"""
Backtest: Category Coarsening / Simplification.

Tests whether coarser cell categories improve scores by reducing sparsity.
8 configurations tested via 16-round stochastic LOO.

v23 parameters throughout:
- PROB_FLOOR=5e-5
- SIGMA_S=0.05, SIGMA_SETT=0.10, SIGMA_PORT=0.005
- Min-K k=2, frac=0.04
- Density clamp [0.90, 1.5]
- K_coast=15, K_inland=100
- FLOOR_FRAC_COAST=0.80, FLOOR_FRAC_INLAND=0.50
- sett_mult=1.15, no port_coast_mult, no learned bias
"""

import numpy as np
import json
import os
import re
import time
from collections import defaultdict

GT_DIR = os.path.join(os.path.dirname(__file__), "astar_ground_truth")
PROB_FLOOR = 5e-5

# v23 regime blending parameters
SIGMA_S = 0.05
SIGMA_SETT = 0.10
SIGMA_PORT = 0.005

# v23 empirical blend
K_COAST = 15
K_INLAND = 100
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
FLOOR_MIN_PROB = 0.002

# v23 bias corrections
SETT_MULT = 1.15


# ============================================================================
# CELL CLASSIFICATION HELPERS (shared)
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


# ============================================================================
# CATEGORY CONFIGS — each returns a classify_cell function
# ============================================================================

def make_classify_cell(ns_mode="full", water_neighbor=True, dist_mode="full"):
    """Create a classify_cell function with the given coarsening config.

    ns_mode: "full" (0-4), "cap2" (0-2), "none" (no ns suffix)
    water_neighbor: True (w1/w2/w3p), False (no water-neighbor split)
    dist_mode: "full" (d1-d8), "merged" (d2/d4/d8)
    """
    def classify_cell(x, y, grid, sett_set):
        code = int(grid[y][x])
        if (x, y) in sett_set:
            base = "sett_coastal" if is_adj_water(x, y, grid) else "sett_inland"
            if ns_mode == "none":
                return base
            ns = count_setts_d3(x, y, sett_set)
            if ns_mode == "cap2":
                return f"{base}_ns{min(ns, 2)}"
            return f"{base}_ns{min(ns, 4)}"
        if code == 10:
            return "water"
        if code == 5:
            return "mountain"
        d = min(get_dist(x, y, sett_set), 8)
        # Merge distances if requested
        if dist_mode == "merged":
            if d <= 2:
                d = 2
            elif d <= 4:
                d = 4
            else:
                d = 8
        coastal = is_adj_water(x, y, grid)
        terrain = "forest" if code == 4 else "plains"

        # NS suffix
        if ns_mode == "none":
            ns_bin = ""
        else:
            ns = count_setts_d3(x, y, sett_set)
            if ns_mode == "cap2":
                ns_bin = f"_ns{min(ns, 2)}"
            else:
                ns_bin = f"_ns{min(ns, 4)}"

        if coastal:
            if water_neighbor:
                nw = count_water_neighbors(x, y, grid)
                nw_bin = "w1" if nw <= 1 else ("w2" if nw == 2 else "w3p")
                return f"{terrain}_coast_d{d}_{nw_bin}{ns_bin}"
            else:
                return f"{terrain}_coast_d{d}{ns_bin}"
        return f"{terrain}_d{d}{ns_bin}"

    return classify_cell


# ============================================================================
# REGIME BLENDING (v23 parameters)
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
        if total > 0:
            p = p / total
        transformed[cat] = p
    return transformed


def get_regime_adapted_priors(round_priors, round_survival, round_metrics, observed_metrics):
    """Full regime-adapted priors with density scaling. v23 parameters."""
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    # Blend-only fallback
    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        return get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv)

    # Apocalyptic
    if obs_surv < 0.05:
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            return {k: np.array(v) for k, v in round_priors[best].items()}
        avg = {}
        for rid in valid_rids:
            for cat, p in round_priors[rid].items():
                if cat not in avg:
                    avg[cat] = np.zeros(6)
                avg[cat] += np.array(p)
        for cat in avg:
            avg[cat] /= len(valid_rids)
        return apocalyptic_transform(avg)

    # LOW regime bracketing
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
            return {cat: (1 - t) * np.array(round_priors[best_below].get(cat, [1/6]*6)) +
                         t * np.array(round_priors[best_above].get(cat, [1/6]*6)) for cat in all_cats}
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
            w = np.exp(-0.5 * ((ds / SIGMA_S)**2 + (dd / SIGMA_SETT)**2 + (dp / SIGMA_PORT)**2))
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S)**2)
        weights[rid] = w

    # v23 Min-K floor: k=2, frac=0.04
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.04 * total_w
        for r in sorted_rids[:2]:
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
                    # v23: Density clamp [0.90, 1.5]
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
    return blended


def get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv):
    """Blend-only priors (no density scaling). v23 parameters."""
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    if obs_surv < 0.05:
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            return {k: np.array(v) for k, v in round_priors[best].items()}
        avg = {}
        for rid in valid_rids:
            for cat, p in round_priors[rid].items():
                if cat not in avg:
                    avg[cat] = np.zeros(6)
                avg[cat] += np.array(p)
        for cat in avg:
            avg[cat] /= len(valid_rids)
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
            return {cat: (1 - t) * np.array(round_priors[best_below].get(cat, [1/6]*6)) +
                         t * np.array(round_priors[best_above].get(cat, [1/6]*6)) for cat in all_cats}
        elif below:
            return {k: np.array(v) for k, v in round_priors[max(below, key=lambda x: x[1])[0]].items()}
        elif above:
            return {k: np.array(v) for k, v in round_priors[min(above, key=lambda x: x[1])[0]].items()}

    # Normal: 3D matching
    use_3d = round_metrics and True  # always try 3D if metrics available
    weights = {}
    for rid in valid_rids:
        ds = abs(round_survival[rid] - obs_surv)
        if use_3d:
            m = round_metrics.get(rid, {})
            w = np.exp(-0.5 * (ds / SIGMA_S)**2)
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S)**2)
        weights[rid] = w

    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.04 * total_w
        for r in sorted_rids[:2]:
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


# ============================================================================
# SCORING
# ============================================================================

def apply_floor(dist):
    d = np.maximum(dist, PROB_FLOOR)
    return d / d.sum()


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
# DATA LOADING & COMPUTATION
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


def compute_round_priors_and_metrics(round_data_list, classify_fn):
    """Compute priors using the given classify_cell function."""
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
                cat = classify_fn(x, y, grid, sett_set)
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


def simulate_stochastic_obs(gt_data, rng, classify_fn, n_seeds=5):
    """Simulate stochastic observations using the given classify_cell."""
    grid = gt_data["initial_grid"]
    gt = np.array(gt_data["ground_truth"])
    H, W = len(grid), len(grid[0])
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    cat_obs_sum = defaultdict(lambda: np.zeros(6))
    cat_obs_n = defaultdict(int)

    for obs_seed in range(n_seeds):
        for y in range(H):
            for x in range(W):
                cat = classify_fn(x, y, grid, sett_set)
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


def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n):
    """Run empirical Bayesian blend + channel floor with v23 parameters."""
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
            if cat.startswith("sett_coastal") or ("coast" in cat and "_d" in cat):
                try:
                    if "_d" in cat:
                        d = int(cat.split("_d")[1].split("_")[0])
                        K = K_COAST if d <= 3 else K_INLAND
                    else:
                        K = K_COAST
                except (ValueError, IndexError):
                    K = K_INLAND
            elif cat.startswith("sett_inland"):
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
            # Try stripping _ns suffix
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


def build_prediction(grid, priors, classify_fn):
    """Build 40x40x6 prediction using v23 parameters."""
    H, W = len(grid), len(grid[0])
    pred = np.zeros((H, W, 6))
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    for y in range(H):
        for x in range(W):
            cat = classify_fn(x, y, grid, sett_set)
            prior = priors.get(cat)
            if prior is None:
                # Fallback: strip _ns suffix
                base_cat = re.sub(r'_ns\d+$', '', cat)
                prior = priors.get(base_cat)
            if prior is None:
                # Fallback: strip water-neighbor suffix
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

            # v23: sett_mult=1.15, no port_coast_mult, no learned bias
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= SETT_MULT
                total = prior.sum()
                if total > 0:
                    prior = prior / total

            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_backtest():
    print("=" * 80)
    print("BACKTEST: Category Coarsening / Simplification")
    print("=" * 80)

    # Define 8 configurations
    configs = [
        {
            "name": "1_baseline_v21",
            "ns_mode": "full",
            "water_neighbor": True,
            "dist_mode": "full",
            "desc": "Current v21 categories (full _ns, full water-neighbor, full distance)",
        },
        {
            "name": "2_no_ns",
            "ns_mode": "none",
            "water_neighbor": True,
            "dist_mode": "full",
            "desc": "Remove _ns suffix entirely",
        },
        {
            "name": "3_ns_cap2",
            "ns_mode": "cap2",
            "water_neighbor": True,
            "dist_mode": "full",
            "desc": "Cap ns at 2 (3 bins instead of 5)",
        },
        {
            "name": "4_no_water_neighbor",
            "ns_mode": "full",
            "water_neighbor": False,
            "dist_mode": "full",
            "desc": "Remove w1/w2/w3p from coastal categories",
        },
        {
            "name": "5_merged_dist",
            "ns_mode": "full",
            "water_neighbor": True,
            "dist_mode": "merged",
            "desc": "Merged distances: d1-2->d2, d3-4->d4, d5-8->d8",
        },
        {
            "name": "6_no_ns_no_water",
            "ns_mode": "none",
            "water_neighbor": False,
            "dist_mode": "full",
            "desc": "No _ns + No water-neighbor",
        },
        {
            "name": "7_no_ns_merged_dist",
            "ns_mode": "none",
            "water_neighbor": True,
            "dist_mode": "merged",
            "desc": "No _ns + Merged distances",
        },
        {
            "name": "8_ultra_coarse",
            "ns_mode": "none",
            "water_neighbor": False,
            "dist_mode": "merged",
            "desc": "No _ns + No water-neighbor + Merged distances",
        },
    ]

    # Load GT data
    print("\nLoading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded")

    rng_base = np.random.default_rng(42)

    results = {}
    t0 = time.time()

    for ci, config in enumerate(configs):
        config_name = config["name"]
        print(f"\n--- Config {ci+1}/8: {config_name} ---")
        print(f"    {config['desc']}")

        classify_fn = make_classify_cell(
            ns_mode=config["ns_mode"],
            water_neighbor=config["water_neighbor"],
            dist_mode=config["dist_mode"],
        )

        # Pre-compute per-round priors with THIS classify_fn
        round_info = {}
        total_cats = set()
        for rid in round_ids:
            priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid], classify_fn)
            round_info[rid] = {"priors": priors, "survival": survival, "metrics": metrics}
            total_cats.update(priors.keys())

        print(f"    Total unique categories: {len(total_cats)}")

        # Pre-compute stochastic observations with THIS classify_fn
        # Use a fresh RNG seeded the same way for fair comparison
        rng = np.random.default_rng(42)
        stochastic_obs = {}
        for rid in round_ids:
            test_data = all_rounds[rid][0]
            cat_obs_sum, cat_obs_n = simulate_stochastic_obs(test_data, rng, classify_fn, n_seeds=5)
            obs_metrics = compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n)

            # Compute observed survival
            grid = test_data["initial_grid"]
            H, W = len(grid), len(grid[0])
            sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}
            sett_surv = 0
            sett_total = 0
            for (sx, sy) in sett_set:
                cat = classify_fn(sx, sy, grid, sett_set)
                if cat in cat_obs_sum:
                    sett_surv += cat_obs_sum[cat][1]
                    sett_total += cat_obs_sum[cat].sum()
            obs_surv = sett_surv / max(sett_total, 1)

            stochastic_obs[rid] = (cat_obs_sum, cat_obs_n, obs_metrics, obs_surv)

        # LOO backtest
        config_scores = {}
        for fold_idx, test_rid in enumerate(round_ids):
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[r]["priors"] for r in train_rids}
            train_survival = {r: round_info[r]["survival"] for r in train_rids}
            train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

            cat_obs_sum, cat_obs_n, obs_metrics, obs_surv = stochastic_obs[test_rid]

            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            # Get regime-adapted priors
            ensemble_priors = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics
            )

            # Run empirical blend
            blended = run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n)

            # Build prediction and score
            test_data = all_rounds[test_rid][0]
            pred = build_prediction(test_data["initial_grid"], blended, classify_fn)
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = score

        avg_score = np.mean(list(config_scores.values()))
        results[config_name] = {
            "scores": config_scores,
            "avg": avg_score,
            "config": {k: v for k, v in config.items() if k != "desc"},
            "desc": config["desc"],
            "n_categories": len(total_cats),
        }

        elapsed = time.time() - t0
        print(f"    Avg score: {avg_score:.4f}  ({elapsed:.0f}s elapsed)")
        for rid in round_ids:
            surv = round_info[rid]["survival"]
            s = config_scores[rid]
            print(f"      {rid[:12]}: {s:.2f} (surv={surv:.3f})")

    total_time = time.time() - t0
    print(f"\nTotal backtest time: {total_time:.1f}s")

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS: Category Coarsening Backtest")
    print("=" * 80)

    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])
    baseline_avg = results["1_baseline_v21"]["avg"]

    print(f"\n{'Rank':<5} {'Config':<30} {'Avg Score':<12} {'Delta':<8} {'#Cats':<6} Description")
    print("-" * 100)
    for i, (name, r) in enumerate(ranked):
        delta = r["avg"] - baseline_avg
        print(f"{i+1:<5} {name:<30} {r['avg']:<12.4f} {delta:+.4f}  {r['n_categories']:<6} {r['desc']}")

    # Per-round scores for top 3 vs baseline
    print(f"\n--- Per-round scores: Top 3 vs Baseline ---")
    top3_names = [name for name, _ in ranked[:3]]
    if "1_baseline_v21" not in top3_names:
        top3_names.append("1_baseline_v21")

    # Header
    print(f"{'Round':<15} {'Surv':<7}", end="")
    for name in top3_names:
        print(f" {name:<22}", end="")
    print()
    print("-" * (22 + 7 + 22 * len(top3_names)))

    for rid in round_ids:
        surv = results["1_baseline_v21"]["scores"].get(rid, 0)
        # Get survival from any config (they all have the same GT)
        print(f"{rid[:14]:<15}", end="")
        # We need survival — compute from round_info of baseline
        # Actually just print scores
        print(f"       ", end="")
        for name in top3_names:
            s = results[name]["scores"].get(rid, 0)
            print(f" {s:<22.2f}", end="")
        print()

    # Analysis
    print(f"\n--- Analysis ---")
    print(f"Baseline (v21 full categories): {baseline_avg:.4f} avg, {results['1_baseline_v21']['n_categories']} categories")
    best_name, best_r = ranked[0]
    print(f"Best config: {best_name} = {best_r['avg']:.4f} avg ({best_r['avg'] - baseline_avg:+.4f}), {best_r['n_categories']} categories")

    # Which simplification helps most?
    simplifications = {
        "Remove _ns": results["2_no_ns"]["avg"] - baseline_avg,
        "Cap ns at 2": results["3_ns_cap2"]["avg"] - baseline_avg,
        "Remove water-neighbor": results["4_no_water_neighbor"]["avg"] - baseline_avg,
        "Merge distances": results["5_merged_dist"]["avg"] - baseline_avg,
    }
    print(f"\nIndividual simplification effects (vs baseline):")
    for name, delta in sorted(simplifications.items(), key=lambda x: -x[1]):
        direction = "HELPS" if delta > 0 else "HURTS"
        print(f"  {name:<25} {delta:+.4f} ({direction})")

    combo_simplifications = {
        "No _ns + No water": results["6_no_ns_no_water"]["avg"] - baseline_avg,
        "No _ns + Merged dist": results["7_no_ns_merged_dist"]["avg"] - baseline_avg,
        "Ultra-coarse": results["8_ultra_coarse"]["avg"] - baseline_avg,
    }
    print(f"\nCombination effects (vs baseline):")
    for name, delta in sorted(combo_simplifications.items(), key=lambda x: -x[1]):
        direction = "HELPS" if delta > 0 else "HURTS"
        print(f"  {name:<25} {delta:+.4f} ({direction})")

    # Count wins per round
    print(f"\nPer-round wins (which config scores highest on each round):")
    win_counts = defaultdict(int)
    for rid in round_ids:
        best_config = max(results.keys(), key=lambda n: results[n]["scores"][rid])
        win_counts[best_config] += 1
    for name, count in sorted(win_counts.items(), key=lambda x: -x[1]):
        print(f"  {name:<30} wins {count}/{len(round_ids)} rounds")

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "backtest_categories_results.json")
    serializable = {}
    for name, r in results.items():
        serializable[name] = {
            "avg": float(r["avg"]),
            "n_categories": r["n_categories"],
            "desc": r["desc"],
            "config": r["config"],
            "scores": {k: float(v) for k, v in r["scores"].items()},
        }

    # Add summary
    serializable["_summary"] = {
        "ranked": [{"rank": i+1, "name": name, "avg": float(r["avg"]),
                     "delta_vs_baseline": float(r["avg"] - baseline_avg),
                     "n_categories": r["n_categories"]}
                    for i, (name, r) in enumerate(ranked)],
        "individual_effects": {k: float(v) for k, v in simplifications.items()},
        "combo_effects": {k: float(v) for k, v in combo_simplifications.items()},
        "total_time_seconds": total_time,
    }

    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nFull results saved to: {output_path}")

    return ranked


if __name__ == "__main__":
    run_backtest()
