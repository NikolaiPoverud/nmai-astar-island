#!/usr/bin/env python3
"""
Backtest: Optimize Bias Correction Application Rate + Timing.

Grid search over:
  - bias_rate: [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
  - sett_mult: [1.0, 1.05, 1.10, 1.15, 1.20]
  - port_coast_mult: [1.0, 1.10, 1.20, 1.30, 1.40]
  Total: 9 x 5 x 5 = 225 configs

LOO over 16 rounds. For each test fold:
  1. Train on 15 rounds -> regime priors
  2. Simulate stochastic obs from test GT
  3. Empirical blend with v22.2 floor params
  4. Compute learned_bias from 15 training rounds (GT - regime_prior residuals)
  5. Apply bias correction with test config params
  6. Score against GT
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
PROB_FLOOR = 7.5e-6

# v22.2 optimal floor params
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
FLOOR_MIN_PROB = 0.002
K_COAST = 15
K_INLAND = 100

# Regime blending sigmas
SIGMA_S = 0.03
SIGMA_SETT = 0.05
SIGMA_PORT = 0.002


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
# REGIME BLENDING (from backtest_floor.py / astar_auto.py)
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


def get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv, obs_sett=None, obs_port=None):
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
            w = np.exp(-0.5 * ((ds/SIGMA_S)**2 + (dd/SIGMA_SETT)**2 + (dp/SIGMA_PORT)**2))
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S) ** 2)
        weights[rid] = w

    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.08 * total_w
        for r in sorted_rids[:4]:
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


def get_regime_adapted_priors(round_priors, round_survival, round_metrics, observed_metrics):
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        return get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv)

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
            w = np.exp(-0.5 * ((ds/SIGMA_S)**2 + (dd/SIGMA_SETT)**2 + (dp/SIGMA_PORT)**2))
        else:
            w = np.exp(-0.5 * (ds / SIGMA_S) ** 2)
        weights[rid] = w

    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.08 * total_w
        for r in sorted_rids[:4]:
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
# EMPIRICAL BLEND + CHANNEL FLOOR (from backtest_floor.py)
# ============================================================================

def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n):
    """Run empirical Bayesian blend + channel floor with v22.2 params."""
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

            K = K_INLAND
            if cat.startswith("sett_coastal"):
                K = K_COAST
            elif "coast" in cat and "_d" in cat:
                try:
                    d = int(cat.split("_d")[1].split("_")[0])
                    K = K_COAST if d <= 3 else K_INLAND
                except (ValueError, IndexError):
                    K = K_INLAND
            elif cat.startswith("sett_inland"):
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

    # Apply channel floor (v22.2 params)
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
            ff = FLOOR_FRAC_COAST if is_coastal else FLOOR_FRAC_INLAND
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


# ============================================================================
# PREDICTION WITH BIAS CORRECTION (parameterized)
# ============================================================================

def build_prediction_with_bias(grid, priors, learned_bias, bias_rate, sett_mult, port_coast_mult):
    """Build 40x40x6 prediction with parameterized bias corrections."""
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

            if cat not in ("water", "mountain"):
                prior = prior.copy()
                lb = learned_bias or {}
                if cat in lb:
                    bias = np.array(lb[cat])
                    prior = prior + bias_rate * bias
                    prior = np.maximum(prior, PROB_FLOOR)
                else:
                    # Hardcoded fallback corrections (parameterized)
                    prior[1] *= sett_mult
                    if "coast" in cat:
                        prior[2] *= port_coast_mult
                total = prior.sum()
                if total > 0:
                    prior = prior / total

            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# LEARNED BIAS COMPUTATION
# ============================================================================

def compute_learned_bias_for_fold(train_rids, round_info, all_rounds):
    """
    Compute learned_bias for a LOO fold.

    For each training round, compute the regime-adapted prior using the OTHER
    training rounds, then compare GT vs prior to get per-category residuals.
    Average across all training rounds = learned_bias.

    Simplified approach: for each training round, compute what the solver would
    predict (regime prior from the other 14 rounds), then measure GT - prediction
    residual per category.
    """
    bias_sums = defaultdict(lambda: np.zeros(6))
    bias_counts = defaultdict(int)

    for rid in train_rids:
        # For this training round, use the remaining 14 as regime library
        other_rids = [r for r in train_rids if r != rid]
        other_priors = {r: round_info[r]["priors"] for r in other_rids}
        other_survival = {r: round_info[r]["survival"] for r in other_rids}
        other_metrics = {r: round_info[r]["metrics"] for r in other_rids}

        # Use the actual GT metrics for this round as "observed"
        rid_metrics = {
            "survival_rate": round_info[rid]["survival"],
            "sett_density": round_info[rid]["metrics"]["sett_density"],
            "port_density": round_info[rid]["metrics"]["port_density"],
            "ruin_density": round_info[rid]["metrics"]["ruin_density"],
        }

        # Get regime-adapted priors
        regime_priors = get_regime_adapted_priors(
            other_priors, other_survival, other_metrics, rid_metrics
        )

        # Compare against GT for each seed
        for data in all_rounds[rid]:
            gt = np.array(data["ground_truth"])
            grid = data["initial_grid"]
            H, W = len(grid), len(grid[0])
            sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

            for y in range(H):
                for x in range(W):
                    cat = classify_cell(x, y, grid, sett_set)
                    if cat in ("water", "mountain"):
                        continue

                    prior = regime_priors.get(cat)
                    if prior is None:
                        base_cat = re.sub(r'_ns\d+$', '', cat)
                        prior = regime_priors.get(base_cat)
                    if prior is None:
                        continue
                    if isinstance(prior, list):
                        prior = np.array(prior)

                    bias_sums[cat] += gt[y, x] - prior
                    bias_counts[cat] += 1

    learned_bias = {}
    for cat in bias_sums:
        if bias_counts[cat] >= 20:
            learned_bias[cat] = (bias_sums[cat] / bias_counts[cat]).tolist()

    return learned_bias


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_loo_backtest():
    print("=" * 80)
    print("BACKTEST: Bias Correction Optimization")
    print("  bias_rate x sett_mult x port_coast_mult")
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
        print(f"  {rid[:8]}: surv={survival:.3f} sett={metrics['sett_density']:.4f} "
              f"port={metrics['port_density']:.5f}")

    # Define grid search configs
    BIAS_RATES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    SETT_MULTS = [1.0, 1.05, 1.10, 1.15, 1.20]
    PORT_COAST_MULTS = [1.0, 1.10, 1.20, 1.30, 1.40]

    configs = []
    for br in BIAS_RATES:
        for sm in SETT_MULTS:
            for pm in PORT_COAST_MULTS:
                configs.append({
                    "name": f"br{br:.1f}_sm{sm:.2f}_pm{pm:.2f}",
                    "bias_rate": br,
                    "sett_mult": sm,
                    "port_coast_mult": pm,
                })

    print(f"\nTotal configurations: {len(configs)}")
    print(f"LOO folds: {len(round_ids)}")
    print(f"Estimated computations: {len(configs)} x {len(round_ids)} = {len(configs) * len(round_ids)}")

    # Pre-compute stochastic observations
    rng = np.random.default_rng(42)
    print("\nPre-computing stochastic observations...")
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

    # Pre-compute per-fold: regime priors (after empirical blend) and learned_bias
    print("\nPre-computing per-fold regime priors + empirical blend + learned bias...")
    fold_data = {}  # test_rid -> (blended_priors, learned_bias)

    t0 = time.time()
    for fold_idx, test_rid in enumerate(round_ids):
        train_rids = [r for r in round_ids if r != test_rid]
        train_priors = {r: round_info[r]["priors"] for r in train_rids}
        train_survival = {r: round_info[r]["survival"] for r in train_rids}
        train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

        cat_obs_sum, cat_obs_n, obs_metrics, obs_surv = stochastic_obs[test_rid]

        full_obs_metrics = {
            "survival_rate": obs_surv,
            **obs_metrics,
        }

        # Get regime-adapted priors
        ensemble_priors = get_regime_adapted_priors(
            train_priors, train_survival, train_metrics, full_obs_metrics
        )

        # Run empirical blend with v22.2 floor params
        blended = run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n)

        # Compute learned bias for this fold
        learned_bias = compute_learned_bias_for_fold(train_rids, round_info, all_rounds)

        fold_data[test_rid] = (blended, learned_bias)

        elapsed = time.time() - t0
        eta = elapsed / (fold_idx + 1) * (len(round_ids) - fold_idx - 1)
        print(f"  Fold {fold_idx+1}/{len(round_ids)} ({test_rid[:8]}): "
              f"bias cats={len(learned_bias)} [{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining]")

    print(f"  Pre-computation done in {time.time() - t0:.1f}s")

    # Now run all configs (fast: just apply bias + score)
    print(f"\nRunning {len(configs)} configs x {len(round_ids)} folds...")
    results = {}
    t0 = time.time()

    for ci, config in enumerate(configs):
        config_scores = {}
        br = config["bias_rate"]
        sm = config["sett_mult"]
        pm = config["port_coast_mult"]

        for test_rid in round_ids:
            blended, learned_bias = fold_data[test_rid]
            test_data = all_rounds[test_rid][0]

            pred = build_prediction_with_bias(
                test_data["initial_grid"], blended, learned_bias,
                bias_rate=br, sett_mult=sm, port_coast_mult=pm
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

        if (ci + 1) % 25 == 0 or ci == 0:
            elapsed = time.time() - t0
            eta = elapsed / (ci + 1) * (len(configs) - ci - 1)
            print(f"  Config {ci+1}/{len(configs)}: {config['name']} avg={avg_score:.2f} "
                  f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining]")

    total_time = time.time() - t0
    print(f"\nConfig sweep time: {total_time:.1f}s")

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])

    # Top 10
    print(f"\n{'Rank':<5} {'Config':<35} {'Avg Score':<10} {'bias_rate':<10} {'sett_mult':<10} {'port_mult':<10}")
    print("-" * 90)
    for i, (name, r) in enumerate(ranked[:10]):
        c = r["config"]
        print(f"{i+1:<5} {name:<35} {r['avg']:<10.4f} {c['bias_rate']:<10.1f} {c['sett_mult']:<10.2f} {c['port_coast_mult']:<10.2f}")

    # Current config comparison
    current_name = "br0.5_sm1.15_pm1.30"
    current_avg = results.get(current_name, {}).get("avg", 0)
    best_name, best_result = ranked[0]
    print(f"\n--- Current config ({current_name}): avg={current_avg:.4f} ---")
    print(f"--- Best config ({best_name}): avg={best_result['avg']:.4f} ---")
    print(f"--- Delta: {best_result['avg'] - current_avg:+.4f} ---")

    # No-bias baseline
    no_bias_name = "br0.0_sm1.00_pm1.00"
    no_bias_avg = results.get(no_bias_name, {}).get("avg", 0)
    print(f"--- No-bias baseline ({no_bias_name}): avg={no_bias_avg:.4f} ---")
    print(f"--- Best vs no-bias: {best_result['avg'] - no_bias_avg:+.4f} ---")

    # Per-round breakdown for top 3
    print(f"\n--- Per-round scores for top 3 configs ---")
    for i, (name, r) in enumerate(ranked[:3]):
        print(f"\n  #{i+1} {name} (avg={r['avg']:.4f}):")
        for rid in round_ids:
            surv = round_info[rid]["survival"]
            score = r["scores"][rid]
            # Compare to current
            cur_score = results.get(current_name, {}).get("scores", {}).get(rid, 0)
            delta = score - cur_score
            print(f"    {rid[:8]}: {score:.2f} (surv={surv:.3f}, vs current: {delta:+.2f})")

    # Sensitivity analysis: marginal effect of each parameter
    print(f"\n--- Marginal effects ---")

    # bias_rate effect (averaging over all sett/port combos)
    print(f"\n  bias_rate effect:")
    for br in BIAS_RATES:
        matching = [r["avg"] for n, r in results.items() if r["config"]["bias_rate"] == br]
        print(f"    br={br:.1f}: avg={np.mean(matching):.4f} (over {len(matching)} configs)")

    print(f"\n  sett_mult effect:")
    for sm in SETT_MULTS:
        matching = [r["avg"] for n, r in results.items() if r["config"]["sett_mult"] == sm]
        print(f"    sm={sm:.2f}: avg={np.mean(matching):.4f} (over {len(matching)} configs)")

    print(f"\n  port_coast_mult effect:")
    for pm in PORT_COAST_MULTS:
        matching = [r["avg"] for n, r in results.items() if r["config"]["port_coast_mult"] == pm]
        print(f"    pm={pm:.2f}: avg={np.mean(matching):.4f} (over {len(matching)} configs)")

    # Best config
    print(f"\n{'='*80}")
    print(f"OPTIMAL CONFIG: {best_name}")
    print(f"Average stochastic LOO score: {best_result['avg']:.4f}")
    bc = best_result['config']
    print(f"  bias_rate = {bc['bias_rate']}")
    print(f"  sett_mult = {bc['sett_mult']}")
    print(f"  port_coast_mult = {bc['port_coast_mult']}")
    print(f"{'='*80}")

    # Save results
    output_path = os.path.join(os.path.dirname(__file__), "backtest_bias_results.json")
    serializable = {}
    for name, r in results.items():
        serializable[name] = {
            "avg": float(r["avg"]),
            "scores": {k: float(v) for k, v in r["scores"].items()},
            "config": r["config"],
        }

    # Add ranked summary
    serializable["_ranked_top10"] = [
        {"rank": i+1, "name": name, "avg": float(r["avg"]), "config": r["config"]}
        for i, (name, r) in enumerate(ranked[:10])
    ]
    serializable["_current"] = {"name": current_name, "avg": float(current_avg)}
    serializable["_best"] = {"name": best_name, "avg": float(best_result["avg"]), "config": bc}

    with open(output_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\nFull results saved to: {output_path}")

    return best_name, best_result


if __name__ == "__main__":
    best_name, best_result = run_loo_backtest()
