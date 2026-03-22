#!/usr/bin/env python3
"""
Backtest: Re-tune Sigma Parameters and Min-K Floor.

Grid searches sigma (SIGMA_S, SIGMA_SETT, SIGMA_PORT) and min-K (k, frac)
using 16-round stochastic LOO with v22.3 parameters.

Strategy:
1. Coarse pass: SIGMA_S x SIGMA_PORT (25 combos), SIGMA_SETT fixed at 0.05
2. Refine SIGMA_SETT around best from coarse pass
3. Min-K floor search with best sigmas: k x frac (25 combos)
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
STATE_FILE = os.path.join(os.path.dirname(__file__), "astar_state.json")
PROB_FLOOR = 7.5e-6

# v22.3 parameters
K_COAST = 15
K_INLAND = 100
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
SETT_MULT = 1.15
FLOOR_MIN_PROB = 0.002


# ============================================================================
# CELL CLASSIFICATION (copied from astar_auto.py / backtest_floor.py)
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
# REGIME BLENDING (parameterized sigma + min-K)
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
                          mink_k=4, mink_frac=0.08):
    """Blend-only priors with parameterized sigma and min-K."""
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
            best = max(below, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best].items()}
        elif above:
            best = min(above, key=lambda x: x[1])[0]
            return {k: np.array(v) for k, v in round_priors[best].items()}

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
        min_w = mink_frac * total_w
        for r in sorted_rids[:mink_k]:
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
                               mink_k=4, mink_frac=0.08):
    """Full regime-adapted priors with density scaling, parameterized sigma and min-K."""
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
                                     mink_k=mink_k, mink_frac=mink_frac)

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

    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = mink_frac * total_w
        for r in sorted_rids[:mink_k]:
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
                    ss = max(0.60, min(5.0, eff_sett / max(m.get("sett_density", eff_sett), 0.0001)))
                    ps = max(0.60, min(5.0, eff_port / max(m.get("port_density", eff_port), 0.00001)))
                    rs = max(0.60, min(5.0, eff_ruin / max(m.get("ruin_density", eff_ruin), 0.0001)))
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
# DATA LOADING (same as backtest_floor.py)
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


def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n,
                         K_coast, K_inland,
                         floor_frac_coast, floor_frac_inland,
                         floor_min_prob):
    """Run empirical Bayesian blend + channel floor (v22.3 style, no per-channel)."""
    K_DEFAULT = K_inland
    K_NEAR = K_inland
    K_FAR = K_inland
    K_COAST_VAL = K_coast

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
                K = K_COAST_VAL
            elif "coast" in cat and "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_COAST_VAL if d <= 3 else K_FAR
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


def build_prediction(grid, priors):
    """Build 40x40x6 prediction with v22.3 bias corrections (sett_mult=1.15 only)."""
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

            # v22.3 bias corrections: sett_mult=1.15 only, no port_coast_mult, no learned bias
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= SETT_MULT
                total = prior.sum()
                if total > 0: prior = prior / total

            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# LOO EVALUATION
# ============================================================================

def evaluate_config(round_ids, round_info, stochastic_obs, all_rounds,
                    sigma_s, sigma_sett, sigma_port, mink_k, mink_frac):
    """Run LOO for a single config, return dict of {rid: score}."""
    config_scores = {}

    for test_rid in round_ids:
        train_rids = [r for r in round_ids if r != test_rid]
        train_priors = {r: round_info[r]["priors"] for r in train_rids}
        train_survival = {r: round_info[r]["survival"] for r in train_rids}
        train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

        cat_obs_sum, cat_obs_n, obs_metrics, obs_surv = stochastic_obs[test_rid]

        full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

        # Get regime-adapted priors
        ensemble_priors = get_regime_adapted_priors(
            train_priors, train_survival, train_metrics, full_obs_metrics,
            sigma_s=sigma_s, sigma_sett=sigma_sett, sigma_port=sigma_port,
            mink_k=mink_k, mink_frac=mink_frac
        )

        # Empirical blend
        blended = run_empirical_blend(
            ensemble_priors, cat_obs_sum, cat_obs_n,
            K_coast=K_COAST, K_inland=K_INLAND,
            floor_frac_coast=FLOOR_FRAC_COAST,
            floor_frac_inland=FLOOR_FRAC_INLAND,
            floor_min_prob=FLOOR_MIN_PROB,
        )

        # Build prediction and score
        test_data = all_rounds[test_rid][0]
        pred = build_prediction(test_data["initial_grid"], blended)
        gt = np.array(test_data["ground_truth"])
        score = entropy_weighted_kl_score(pred, gt)
        config_scores[test_rid] = score

    return config_scores


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80)
    print("BACKTEST: Re-tune Sigma Parameters and Min-K Floor")
    print("=" * 80)

    # Load data
    print("\nLoading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded")

    # Pre-compute per-round info
    print("Pre-computing per-round priors and metrics...")
    round_info = {}
    for rid in round_ids:
        priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid])
        round_info[rid] = {"priors": priors, "survival": survival, "metrics": metrics}
        print(f"  {rid[:8]}: surv={survival:.3f} sett={metrics['sett_density']:.4f} "
              f"port={metrics['port_density']:.5f}")

    # Pre-compute stochastic observations
    print("\nPre-computing stochastic observations...")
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
        print(f"  {rid[:8]}: obs surv={obs_surv:.3f} sett={obs_metrics['sett_density']:.4f} "
              f"port={obs_metrics['port_density']:.5f}")

    all_results = {}

    # ================================================================
    # PHASE 1: Coarse sigma search (SIGMA_S x SIGMA_PORT, SIGMA_SETT=0.05)
    # ================================================================
    print("\n" + "=" * 80)
    print("PHASE 1: Coarse sigma search (SIGMA_S x SIGMA_PORT, SIGMA_SETT=0.05)")
    print("=" * 80)

    SIGMA_S_VALS = [0.02, 0.025, 0.03, 0.04, 0.05]
    SIGMA_PORT_VALS = [0.001, 0.0015, 0.002, 0.003, 0.005]
    SIGMA_SETT_FIXED = 0.05

    coarse_results = {}
    t0 = time.time()
    total_coarse = len(SIGMA_S_VALS) * len(SIGMA_PORT_VALS)

    for ci, (ss, sp) in enumerate(product(SIGMA_S_VALS, SIGMA_PORT_VALS)):
        scores = evaluate_config(
            round_ids, round_info, stochastic_obs, all_rounds,
            sigma_s=ss, sigma_sett=SIGMA_SETT_FIXED, sigma_port=sp,
            mink_k=4, mink_frac=0.08
        )
        avg = np.mean(list(scores.values()))
        key = f"S{ss}_SETT{SIGMA_SETT_FIXED}_PORT{sp}"
        coarse_results[key] = {"scores": scores, "avg": avg, "sigma_s": ss, "sigma_sett": SIGMA_SETT_FIXED, "sigma_port": sp}

        elapsed = time.time() - t0
        eta = elapsed / (ci + 1) * (total_coarse - ci - 1)
        if (ci + 1) % 5 == 0 or ci == 0:
            print(f"  [{ci+1}/{total_coarse}] S={ss} PORT={sp} avg={avg:.2f} [{elapsed:.0f}s, ETA {eta:.0f}s]")

    # Find best coarse
    coarse_ranked = sorted(coarse_results.items(), key=lambda x: -x[1]["avg"])
    best_coarse = coarse_ranked[0][1]
    best_ss = best_coarse["sigma_s"]
    best_sp = best_coarse["sigma_port"]

    print(f"\nCoarse top 10:")
    for i, (name, r) in enumerate(coarse_ranked[:10]):
        print(f"  #{i+1} {name}: avg={r['avg']:.4f}")
    print(f"\nBest coarse: SIGMA_S={best_ss}, SIGMA_PORT={best_sp}")

    # ================================================================
    # PHASE 2: Refine SIGMA_SETT around best coarse
    # ================================================================
    print("\n" + "=" * 80)
    print(f"PHASE 2: Refine SIGMA_SETT (SIGMA_S={best_ss}, SIGMA_PORT={best_sp})")
    print("=" * 80)

    SIGMA_SETT_VALS = [0.03, 0.04, 0.05, 0.07, 0.10]

    sett_results = {}
    for ci, ssett in enumerate(SIGMA_SETT_VALS):
        scores = evaluate_config(
            round_ids, round_info, stochastic_obs, all_rounds,
            sigma_s=best_ss, sigma_sett=ssett, sigma_port=best_sp,
            mink_k=4, mink_frac=0.08
        )
        avg = np.mean(list(scores.values()))
        key = f"S{best_ss}_SETT{ssett}_PORT{best_sp}"
        sett_results[key] = {"scores": scores, "avg": avg, "sigma_s": best_ss, "sigma_sett": ssett, "sigma_port": best_sp}
        print(f"  SIGMA_SETT={ssett}: avg={avg:.4f}")

    sett_ranked = sorted(sett_results.items(), key=lambda x: -x[1]["avg"])
    best_sett_entry = sett_ranked[0][1]
    best_ssett = best_sett_entry["sigma_sett"]
    print(f"\nBest SIGMA_SETT: {best_ssett}")

    # Also try nearby SIGMA_S values with best SIGMA_SETT for completeness
    # (full 5x5x5 equivalent via 2-stage search)
    print("\n  Cross-checking top 3 SIGMA_S with best SIGMA_SETT...")
    top3_ss = sorted(set([r[1]["sigma_s"] for r in coarse_ranked[:3]]))
    for ss_try in top3_ss:
        if ss_try == best_ss:
            continue
        scores = evaluate_config(
            round_ids, round_info, stochastic_obs, all_rounds,
            sigma_s=ss_try, sigma_sett=best_ssett, sigma_port=best_sp,
            mink_k=4, mink_frac=0.08
        )
        avg = np.mean(list(scores.values()))
        key = f"S{ss_try}_SETT{best_ssett}_PORT{best_sp}"
        sett_results[key] = {"scores": scores, "avg": avg, "sigma_s": ss_try, "sigma_sett": best_ssett, "sigma_port": best_sp}
        print(f"    S={ss_try} SETT={best_ssett} PORT={best_sp}: avg={avg:.4f}")

    # Merge all sigma results
    sigma_results = {**coarse_results, **sett_results}
    sigma_ranked = sorted(sigma_results.items(), key=lambda x: -x[1]["avg"])

    # Best sigma params
    best_sigma = sigma_ranked[0][1]
    BEST_SIGMA_S = best_sigma["sigma_s"]
    BEST_SIGMA_SETT = best_sigma["sigma_sett"]
    BEST_SIGMA_PORT = best_sigma["sigma_port"]

    print(f"\n{'='*80}")
    print(f"BEST SIGMA: S={BEST_SIGMA_S}, SETT={BEST_SIGMA_SETT}, PORT={BEST_SIGMA_PORT}")
    print(f"Average: {best_sigma['avg']:.4f}")
    print(f"{'='*80}")

    # ================================================================
    # PHASE 3: Min-K floor search with best sigmas
    # ================================================================
    print("\n" + "=" * 80)
    print(f"PHASE 3: Min-K floor search (best sigmas: S={BEST_SIGMA_S}, SETT={BEST_SIGMA_SETT}, PORT={BEST_SIGMA_PORT})")
    print("=" * 80)

    K_VALS = [2, 3, 4, 5, 6]
    FRAC_VALS = [0.04, 0.06, 0.08, 0.10, 0.12]

    mink_results = {}
    t0_mink = time.time()
    total_mink = len(K_VALS) * len(FRAC_VALS)

    for ci, (k, frac) in enumerate(product(K_VALS, FRAC_VALS)):
        scores = evaluate_config(
            round_ids, round_info, stochastic_obs, all_rounds,
            sigma_s=BEST_SIGMA_S, sigma_sett=BEST_SIGMA_SETT, sigma_port=BEST_SIGMA_PORT,
            mink_k=k, mink_frac=frac
        )
        avg = np.mean(list(scores.values()))
        key = f"k{k}_frac{frac}"
        mink_results[key] = {"scores": scores, "avg": avg, "k": k, "frac": frac}

        elapsed = time.time() - t0_mink
        eta = elapsed / (ci + 1) * (total_mink - ci - 1)
        if (ci + 1) % 5 == 0 or ci == 0:
            print(f"  [{ci+1}/{total_mink}] k={k} frac={frac} avg={avg:.2f} [{elapsed:.0f}s, ETA {eta:.0f}s]")

    mink_ranked = sorted(mink_results.items(), key=lambda x: -x[1]["avg"])

    best_mink = mink_ranked[0][1]
    BEST_K = best_mink["k"]
    BEST_FRAC = best_mink["frac"]

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS: TOP 10 SIGMA CONFIGS")
    print("=" * 80)

    # Current baseline (v19 params)
    current_key = f"S0.03_SETT0.05_PORT0.002"
    current_avg = sigma_results.get(current_key, {}).get("avg", 0)

    print(f"\n{'Rank':<5} {'Config':<40} {'Avg Score':<12} {'vs Current'}")
    print("-" * 70)
    for i, (name, r) in enumerate(sigma_ranked[:10]):
        delta = r["avg"] - current_avg
        marker = " <-- CURRENT" if name == current_key else ""
        print(f"{i+1:<5} {name:<40} {r['avg']:<12.4f} {delta:+.4f}{marker}")

    # Per-round breakdown for top 3
    print(f"\n--- Per-round breakdown for top 3 sigma configs ---")
    for i, (name, r) in enumerate(sigma_ranked[:3]):
        print(f"\n  #{i+1} {name} (avg={r['avg']:.4f}):")
        for rid in round_ids:
            surv = round_info[rid]["survival"]
            score = r["scores"][rid]
            print(f"    {rid[:12]}: {score:.2f} (surv={surv:.3f})")

    print(f"\n{'='*80}")
    print("RESULTS: TOP 10 MIN-K CONFIGS")
    print("=" * 80)

    current_mink_key = "k4_frac0.08"
    current_mink_avg = mink_results.get(current_mink_key, {}).get("avg", 0)

    print(f"\n{'Rank':<5} {'Config':<25} {'Avg Score':<12} {'vs Current'}")
    print("-" * 55)
    for i, (name, r) in enumerate(mink_ranked[:10]):
        delta = r["avg"] - current_mink_avg
        marker = " <-- CURRENT" if name == current_mink_key else ""
        print(f"{i+1:<5} {name:<25} {r['avg']:<12.4f} {delta:+.4f}{marker}")

    # Per-round breakdown for top 3 min-K
    print(f"\n--- Per-round breakdown for top 3 min-K configs ---")
    for i, (name, r) in enumerate(mink_ranked[:3]):
        print(f"\n  #{i+1} {name} (avg={r['avg']:.4f}):")
        for rid in round_ids:
            surv = round_info[rid]["survival"]
            score = r["scores"][rid]
            print(f"    {rid[:12]}: {score:.2f} (surv={surv:.3f})")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    print(f"Current sigmas:  S=0.03, SETT=0.05, PORT=0.002 -> avg={current_avg:.4f}")
    print(f"Best sigmas:     S={BEST_SIGMA_S}, SETT={BEST_SIGMA_SETT}, PORT={BEST_SIGMA_PORT} -> avg={best_sigma['avg']:.4f}")
    print(f"Sigma delta:     {best_sigma['avg'] - current_avg:+.4f}")
    print(f"Current min-K:   k=4, frac=0.08 -> avg={current_mink_avg:.4f}")
    print(f"Best min-K:      k={BEST_K}, frac={BEST_FRAC} -> avg={best_mink['avg']:.4f}")
    print(f"Min-K delta:     {best_mink['avg'] - current_mink_avg:+.4f}")

    # Combined best
    print(f"\nBest combined: S={BEST_SIGMA_S}, SETT={BEST_SIGMA_SETT}, PORT={BEST_SIGMA_PORT}, k={BEST_K}, frac={BEST_FRAC}")
    print(f"Combined avg:  {best_mink['avg']:.4f}")

    # ================================================================
    # SAVE RESULTS
    # ================================================================
    output = {
        "best_sigma": {
            "SIGMA_S": BEST_SIGMA_S,
            "SIGMA_SETT": BEST_SIGMA_SETT,
            "SIGMA_PORT": BEST_SIGMA_PORT,
            "avg": best_sigma["avg"],
        },
        "best_mink": {
            "k": BEST_K,
            "frac": BEST_FRAC,
            "avg": best_mink["avg"],
        },
        "current_sigma_avg": current_avg,
        "current_mink_avg": current_mink_avg,
        "sigma_improvement": best_sigma["avg"] - current_avg,
        "mink_improvement": best_mink["avg"] - current_mink_avg,
        "sigma_top10": [
            {"name": name, "avg": r["avg"], "sigma_s": r["sigma_s"], "sigma_sett": r["sigma_sett"], "sigma_port": r["sigma_port"],
             "scores": {k: float(v) for k, v in r["scores"].items()}}
            for name, r in sigma_ranked[:10]
        ],
        "mink_top10": [
            {"name": name, "avg": r["avg"], "k": r["k"], "frac": r["frac"],
             "scores": {k: float(v) for k, v in r["scores"].items()}}
            for name, r in mink_ranked[:10]
        ],
    }

    output_path = os.path.join(os.path.dirname(__file__), "backtest_sigma_results.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return BEST_SIGMA_S, BEST_SIGMA_SETT, BEST_SIGMA_PORT, BEST_K, BEST_FRAC


if __name__ == "__main__":
    best_ss, best_ssett, best_sp, best_k, best_frac = main()
