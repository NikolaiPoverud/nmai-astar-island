#!/usr/bin/env python3
"""
Backtest: Cell-Level Conservative Update + Regime-Distance Adaptive K.

Phase 1: Cell-level Bayesian update (K_cell in [20, 30, 50, 75, 100, 200])
Phase 2: Regime-distance adaptive K (on/off × K_coast_base × K_inland_base)
Phase 3: Best of each combined

LOO over 16 rounds with v23 parameters.
"""

import numpy as np
import json
import os
import re
import sys
import time
from collections import defaultdict
from itertools import product

GT_DIR = os.path.join(os.path.dirname(__file__), "astar_ground_truth")
PROB_FLOOR = 5e-5  # v23

# v23 sigmas
SIGMA_S = 0.05
SIGMA_SETT = 0.10
SIGMA_PORT = 0.005

# ============================================================================
# CELL CLASSIFICATION (from astar_auto.py)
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

def apply_floor(dist):
    d = np.maximum(dist, PROB_FLOOR)
    return d / d.sum()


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
        if total > 0: p = p / total
        transformed[cat] = p
    return transformed


def get_regime_adapted_priors(round_priors, round_survival, round_metrics, obs_metrics,
                               adaptive_k=False, K_coast_base=15, K_inland_base=100):
    """Full regime-adapted priors with density scaling. v23 parameters.

    Returns: (blended_priors, regime_weights) where regime_weights is the normalized
    weight dict (needed for adaptive K computation).
    """
    obs_surv = obs_metrics.get("survival_rate", 0.3)
    obs_sett = obs_metrics.get("sett_density", 0.10)
    obs_port = obs_metrics.get("port_density", 0.005)
    obs_ruin = obs_metrics.get("ruin_density", 0.01)

    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}, {}

    # Apocalyptic
    if obs_surv < 0.05:
        apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
        if apocalyptic_rids:
            best = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
            return {k: np.array(v) for k, v in round_priors[best].items()}, {"__apocalyptic": 1.0}
        avg = {}
        for rid in valid_rids:
            for cat, p in round_priors[rid].items():
                if cat not in avg: avg[cat] = np.zeros(6)
                avg[cat] += np.array(p)
        for cat in avg: avg[cat] /= len(valid_rids)
        return apocalyptic_transform(avg), {"__apocalyptic": 1.0}

    # Low regime bracketing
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
            interp = {cat: (1-t)*np.array(round_priors[best_below].get(cat, [1/6]*6)) +
                           t*np.array(round_priors[best_above].get(cat, [1/6]*6)) for cat in all_cats}
            return interp, {best_below: 1-t, best_above: t}
        elif below:
            best = max(below, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best].items()}, {best: 1.0}
        elif above:
            best = min(above, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best].items()}, {best: 1.0}

    # Normal regime: 3D matching with density scaling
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

    # Min-K floor: k=2, frac=0.04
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
                    ss = max(0.90, min(1.5, eff_sett / max(m.get("sett_density", eff_sett), 0.0001)))
                    ps = max(0.90, min(1.5, eff_port / max(m.get("port_density", eff_port), 0.00001)))
                    rs = max(0.90, min(1.5, eff_ruin / max(m.get("ruin_density", eff_ruin), 0.0001)))
                    p[1] *= ss; p[2] *= ps; p[3] *= rs
                    total = p.sum()
                    if total > 0: p = p / total
                blended_dist += w * p
                w_used += w
        if w_used > 0:
            blended[cat] = blended_dist / w_used
        else:
            blended[cat] = np.ones(6) / 6

    return blended, weights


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


def simulate_stochastic_obs_with_cells(gt_data, rng, n_seeds=5):
    """Simulate stochastic observations: 1 sample per cell per seed.

    Returns:
        cat_obs_sum: dict of cat -> np.zeros(6) summed across all seeds
        cat_obs_n: dict of cat -> int total obs count
        cell_obs: dict of (y,x) -> np.zeros(6) summed across all seeds (per-cell)
    """
    grid = gt_data["initial_grid"]
    gt = np.array(gt_data["ground_truth"])
    H, W = len(grid), len(grid[0])
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    cat_obs_sum = defaultdict(lambda: np.zeros(6))
    cat_obs_n = defaultdict(int)
    cell_obs = {}  # (y, x) -> np.zeros(6)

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

                if (y, x) not in cell_obs:
                    cell_obs[(y, x)] = np.zeros(6)
                cell_obs[(y, x)] += obs

    return cat_obs_sum, cat_obs_n, cell_obs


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


# ============================================================================
# EMPIRICAL BLEND (with optional adaptive K)
# ============================================================================

def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n,
                        K_coast, K_inland,
                        floor_frac_coast, floor_frac_inland,
                        floor_min_prob,
                        adaptive_k=False, regime_weights=None):
    """Run empirical Bayesian blend + channel floor.

    If adaptive_k=True, scale K based on max regime weight (regime match quality).
    """
    K_DEFAULT = K_inland
    K_NEAR = K_inland
    K_FAR = K_inland
    K_COAST = K_coast

    # Adaptive K: scale K based on regime match quality
    if adaptive_k and regime_weights and "__apocalyptic" not in regime_weights:
        sorted_w = sorted(regime_weights.values(), reverse=True)
        if len(sorted_w) >= 2:
            sum_top2 = sorted_w[0] + sorted_w[1]
        else:
            sum_top2 = sorted_w[0] if sorted_w else 1.0
        # Clamp scale factor: if top2 weights are high, good match -> full K
        # If top2 weights are low, poor match -> reduce K to 30% minimum
        k_scale = max(0.3, min(1.0, sum_top2))
        K_DEFAULT = int(round(K_DEFAULT * k_scale))
        K_NEAR = int(round(K_NEAR * k_scale))
        K_FAR = int(round(K_FAR * k_scale))
        K_COAST = int(round(K_COAST * k_scale))
        # Ensure minimums
        K_DEFAULT = max(K_DEFAULT, 3)
        K_NEAR = max(K_NEAR, 3)
        K_FAR = max(K_FAR, 3)
        K_COAST = max(K_COAST, 3)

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

            K = K_DEFAULT
            if cat.startswith("sett_inland"):
                K = K_NEAR
            elif cat.startswith("sett_coastal"):
                K = K_COAST
            elif "coast" in cat and "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_COAST if d <= 3 else K_FAR
                except (ValueError, IndexError):
                    K = K_DEFAULT
            elif "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_NEAR if d <= 3 else K_FAR
                except (ValueError, IndexError):
                    K = K_DEFAULT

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
        p = cat_updated_priors[cat]
        if isinstance(p, list):
            p = np.array(p)
        p = p.copy()

        modified = False
        total_deficit = 0.0
        for ch in CIV_CHANNELS:
            ff = floor_frac_coast if is_coastal else floor_frac_inland
            ch_floor = ff * regime_p[ch]
            if ch_floor > floor_min_prob and p[ch] < ch_floor:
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


def build_prediction(grid, priors, cell_obs=None, K_cell=None):
    """Build 40x40x6 prediction.

    If cell_obs and K_cell are provided, apply cell-level conservative Bayesian update.
    """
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

            # v22.3 bias corrections: sett x1.15 only
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= 1.15
                total = prior.sum()
                if total > 0: prior = prior / total

            # Cell-level conservative Bayesian update
            if cell_obs is not None and K_cell is not None and (y, x) in cell_obs and cat not in ("water", "mountain"):
                cell_obs_vec = cell_obs[(y, x)]
                n_cell = cell_obs_vec.sum()
                if n_cell > 0:
                    cell_emp = cell_obs_vec / n_cell
                    alpha_cell = n_cell / (n_cell + K_cell)
                    prior = alpha_cell * cell_emp + (1 - alpha_cell) * prior

            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_loo_backtest():
    print("=" * 80)
    print("BACKTEST: Cell-Level Conservative Update + Adaptive K")
    print("=" * 80)

    # Load all GT data
    print("\nLoading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded")

    # Pre-compute per-round priors, survival, metrics
    print("Pre-computing per-round priors and metrics...")
    round_info = {}
    for rid in round_ids:
        priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid])
        round_info[rid] = {"priors": priors, "survival": survival, "metrics": metrics}
        print(f"  {rid[:12]}: surv={survival:.3f} sett={metrics['sett_density']:.4f} "
              f"port={metrics['port_density']:.5f}")

    # Pre-compute stochastic observations (with cell-level detail)
    print("\nPre-computing stochastic observations (with cell-level)...")
    rng = np.random.default_rng(42)
    stochastic_obs = {}
    for rid in round_ids:
        test_data = all_rounds[rid][0]
        cat_obs_sum, cat_obs_n, cell_obs = simulate_stochastic_obs_with_cells(test_data, rng, n_seeds=5)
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

        stochastic_obs[rid] = (cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv)
        print(f"  {rid[:12]}: obs surv={obs_surv:.3f} sett={obs_metrics['sett_density']:.4f} "
              f"port={obs_metrics['port_density']:.5f} cells_with_obs={len(cell_obs)}")

    # ================================================================
    # DEFINE CONFIGS
    # ================================================================
    configs = []

    # Baseline: v23 params, no cell-level, no adaptive K
    configs.append({
        "name": "baseline_v23",
        "K_coast": 15, "K_inland": 100,
        "K_cell": None,
        "adaptive_k": False,
        "phase": "baseline",
    })

    # Phase 1: Cell-level K_cell values
    for k_cell in [20, 30, 50, 75, 100, 200]:
        configs.append({
            "name": f"cell_K{k_cell}",
            "K_coast": 15, "K_inland": 100,
            "K_cell": k_cell,
            "adaptive_k": False,
            "phase": "phase1_cell",
        })

    # Phase 2: Adaptive K (on/off x K_coast x K_inland)
    for k_coast in [10, 15, 20]:
        for k_inland in [75, 100]:
            # Without adaptive
            configs.append({
                "name": f"noadapt_Kc{k_coast}_Ki{k_inland}",
                "K_coast": k_coast, "K_inland": k_inland,
                "K_cell": None,
                "adaptive_k": False,
                "phase": "phase2_adaptive",
            })
            # With adaptive
            configs.append({
                "name": f"adapt_Kc{k_coast}_Ki{k_inland}",
                "K_coast": k_coast, "K_inland": k_inland,
                "K_cell": None,
                "adaptive_k": True,
                "phase": "phase2_adaptive",
            })

    print(f"\nTotal configurations: {len(configs)}")
    print(f"LOO folds: {len(round_ids)}")

    # ================================================================
    # RUN LOO BACKTEST
    # ================================================================
    results = {}
    t0 = time.time()

    for ci, config in enumerate(configs):
        config_scores = {}

        for fold_idx, test_rid in enumerate(round_ids):
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[r]["priors"] for r in train_rids}
            train_survival = {r: round_info[r]["survival"] for r in train_rids}
            train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

            cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv = stochastic_obs[test_rid]

            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            # Get ensemble priors + regime weights
            ensemble_priors, regime_weights = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics
            )

            # Run empirical blend
            blended = run_empirical_blend(
                ensemble_priors, cat_obs_sum, cat_obs_n,
                K_coast=config["K_coast"],
                K_inland=config["K_inland"],
                floor_frac_coast=0.80,
                floor_frac_inland=0.50,
                floor_min_prob=0.002,
                adaptive_k=config["adaptive_k"],
                regime_weights=regime_weights,
            )

            # Build prediction (with optional cell-level update)
            test_data = all_rounds[test_rid][0]
            pred = build_prediction(
                test_data["initial_grid"], blended,
                cell_obs=cell_obs if config["K_cell"] is not None else None,
                K_cell=config["K_cell"],
            )
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = score

        avg_score = np.mean(list(config_scores.values()))
        results[config["name"]] = {
            "scores": config_scores,
            "avg": avg_score,
            "config": config,
        }

        elapsed = time.time() - t0
        eta = elapsed / (ci + 1) * (len(configs) - ci - 1) if ci > 0 else 0
        print(f"  [{ci+1}/{len(configs)}] {config['name']:<35} avg={avg_score:.4f}  "
              f"[{elapsed:.0f}s, ~{eta:.0f}s left]")

    total_time = time.time() - t0
    print(f"\nTotal backtest time: {total_time:.1f}s")

    # ================================================================
    # PHASE 3: Combined best
    # ================================================================
    # Find best cell K and best adaptive config
    phase1_results = [(n, r) for n, r in results.items() if r["config"]["phase"] == "phase1_cell"]
    phase2_adapt_results = [(n, r) for n, r in results.items()
                            if r["config"]["phase"] == "phase2_adaptive" and r["config"]["adaptive_k"]]

    best_cell = max(phase1_results, key=lambda x: x[1]["avg"]) if phase1_results else None
    best_adapt = max(phase2_adapt_results, key=lambda x: x[1]["avg"]) if phase2_adapt_results else None

    if best_cell and best_adapt:
        best_k_cell = best_cell[1]["config"]["K_cell"]
        best_k_coast_adapt = best_adapt[1]["config"]["K_coast"]
        best_k_inland_adapt = best_adapt[1]["config"]["K_inland"]

        # Combined config
        combined_config = {
            "name": f"combined_cell{best_k_cell}_adapt_Kc{best_k_coast_adapt}_Ki{best_k_inland_adapt}",
            "K_coast": best_k_coast_adapt, "K_inland": best_k_inland_adapt,
            "K_cell": best_k_cell,
            "adaptive_k": True,
            "phase": "phase3_combined",
        }
        configs.append(combined_config)

        config_scores = {}
        for test_rid in round_ids:
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[r]["priors"] for r in train_rids}
            train_survival = {r: round_info[r]["survival"] for r in train_rids}
            train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

            cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv = stochastic_obs[test_rid]
            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            ensemble_priors, regime_weights = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics
            )

            blended = run_empirical_blend(
                ensemble_priors, cat_obs_sum, cat_obs_n,
                K_coast=combined_config["K_coast"],
                K_inland=combined_config["K_inland"],
                floor_frac_coast=0.80,
                floor_frac_inland=0.50,
                floor_min_prob=0.002,
                adaptive_k=True,
                regime_weights=regime_weights,
            )

            test_data = all_rounds[test_rid][0]
            pred = build_prediction(
                test_data["initial_grid"], blended,
                cell_obs=cell_obs,
                K_cell=combined_config["K_cell"],
            )
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = score

        avg_score = np.mean(list(config_scores.values()))
        results[combined_config["name"]] = {
            "scores": config_scores,
            "avg": avg_score,
            "config": combined_config,
        }
        print(f"\n  Phase 3 combined: {combined_config['name']} avg={avg_score:.4f}")

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])
    baseline_avg = results.get("baseline_v23", {}).get("avg", 0)

    print(f"\n{'Rank':<5} {'Config':<55} {'Avg':<10} {'Delta':<8} {'Phase'}")
    print("-" * 90)
    for i, (name, r) in enumerate(ranked):
        delta = r["avg"] - baseline_avg
        phase = r["config"]["phase"]
        print(f"{i+1:<5} {name:<55} {r['avg']:<10.4f} {delta:+.4f}  {phase}")

    # Identify R7 and R12 (regime outliers)
    # Find round IDs containing these round numbers
    r7_rid = None
    r12_rid = None
    for rid in round_ids:
        surv = round_info[rid]["survival"]
        # R7 surv~0.382, R12 surv~0.601
        if abs(surv - 0.382) < 0.02:
            r7_rid = rid
        if abs(surv - 0.601) < 0.02:
            r12_rid = rid
        # Also try matching by round number in name
        if "round_7_" in rid or rid.startswith("round_7"):
            r7_rid = rid
        if "round_12_" in rid or rid.startswith("round_12"):
            r12_rid = rid

    # Per-round breakdown for top 3
    print(f"\n--- Per-round scores for top 3 configs ---")
    for i, (name, r) in enumerate(ranked[:3]):
        print(f"\n  #{i+1} {name} (avg={r['avg']:.4f}):")
        for rid in round_ids:
            surv = round_info[rid]["survival"]
            score = r["scores"][rid]
            marker = ""
            if rid == r7_rid:
                marker = " <-- R7 outlier"
            elif rid == r12_rid:
                marker = " <-- R12 outlier"
            print(f"    {rid[:15]}: {score:.4f} (surv={surv:.3f}){marker}")

    # Phase 1 summary
    print(f"\n--- Phase 1: Cell-Level K_cell ---")
    phase1 = [(n, r) for n, r in ranked if r["config"]["phase"] == "phase1_cell"]
    for name, r in phase1:
        delta = r["avg"] - baseline_avg
        r7_score = r["scores"].get(r7_rid, 0) if r7_rid else 0
        r12_score = r["scores"].get(r12_rid, 0) if r12_rid else 0
        print(f"  {name:<25} avg={r['avg']:.4f} ({delta:+.4f})  R7={r7_score:.2f}  R12={r12_score:.2f}")

    # Phase 2 summary
    print(f"\n--- Phase 2: Adaptive K ---")
    phase2 = [(n, r) for n, r in ranked if r["config"]["phase"] == "phase2_adaptive"]
    for name, r in phase2:
        delta = r["avg"] - baseline_avg
        r7_score = r["scores"].get(r7_rid, 0) if r7_rid else 0
        r12_score = r["scores"].get(r12_rid, 0) if r12_rid else 0
        print(f"  {name:<35} avg={r['avg']:.4f} ({delta:+.4f})  R7={r7_score:.2f}  R12={r12_score:.2f}")

    # Phase 3 summary
    print(f"\n--- Phase 3: Combined ---")
    phase3 = [(n, r) for n, r in ranked if r["config"]["phase"] == "phase3_combined"]
    for name, r in phase3:
        delta = r["avg"] - baseline_avg
        print(f"  {name:<55} avg={r['avg']:.4f} ({delta:+.4f})")

    # R7/R12 focus
    print(f"\n--- Regime Outlier Focus ---")
    if r7_rid:
        print(f"\n  R7 ({r7_rid[:15]}, surv={round_info[r7_rid]['survival']:.3f}):")
        r7_ranked = sorted(results.items(), key=lambda x: -x[1]["scores"].get(r7_rid, 0))
        for i, (name, r) in enumerate(r7_ranked[:5]):
            print(f"    #{i+1} {name}: {r['scores'][r7_rid]:.4f}")
    if r12_rid:
        print(f"\n  R12 ({r12_rid[:15]}, surv={round_info[r12_rid]['survival']:.3f}):")
        r12_ranked = sorted(results.items(), key=lambda x: -x[1]["scores"].get(r12_rid, 0))
        for i, (name, r) in enumerate(r12_ranked[:5]):
            print(f"    #{i+1} {name}: {r['scores'][r12_rid]:.4f}")

    # Best overall
    best_name, best_result = ranked[0]
    print(f"\n{'='*80}")
    print(f"OPTIMAL CONFIG: {best_name}")
    print(f"Average stochastic LOO score: {best_result['avg']:.4f}")
    print(f"Delta vs baseline: {best_result['avg'] - baseline_avg:+.4f}")
    print(f"Config: {json.dumps({k: v for k, v in best_result['config'].items()}, indent=2, default=str)}")

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "backtest_celllevel_results.json")
    serializable = {}
    for name, r in results.items():
        serializable[name] = {
            "avg": r["avg"],
            "scores": {k: float(v) for k, v in r["scores"].items()},
            "config": {k: v for k, v in r["config"].items()},
        }
    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return best_name, best_result


if __name__ == "__main__":
    run_loo_backtest()
