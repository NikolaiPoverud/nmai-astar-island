#!/usr/bin/env python3
"""
Backtest: Density Scaling OFF vs ON

Tests whether removing density scaling from regime priors improves scores,
since the empirical Bayesian blend already adjusts based on observations.

Config A: Current pipeline (density-scaled priors -> empirical blend -> floor) [BASELINE]
Config B: Blend-only priors -> empirical blend -> floor (NO density scaling)
Config C1: Density-scaled with tighter clamp [0.80, 2.0]
Config C2: Density-scaled with tighter clamp [0.70, 3.0]
Config C3: Density-scaled with tighter clamp [0.90, 1.5]

v22.2/v22.3 parameters:
  K_coast=15, K_inland=100
  FLOOR_FRAC_COAST=0.80, FLOOR_FRAC_INLAND=0.50
  FLOOR_MIN_PROB=0.002
  sett_mult=1.15, no port_coast_mult, no learned bias
  PROB_FLOOR=7.5e-6

16-round stochastic LOO, 5 seeds, 1 sample per cell per seed.
"""

import numpy as np
import json
import os
import re
import time
from collections import defaultdict

GT_DIR = os.path.join(os.path.dirname(__file__), "astar_ground_truth")
STATE_FILE = os.path.join(os.path.dirname(__file__), "astar_state.json")
PROB_FLOOR = 7.5e-6

# v22.2/v22.3 parameters
K_COAST = 15
K_INLAND = 100
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
FLOOR_MIN_PROB = 0.002
SETT_MULT = 1.15

# Regime matching sigmas (v19)
SIGMA_S = 0.03
SIGMA_SETT = 0.05
SIGMA_PORT = 0.002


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

def apply_floor(dist):
    d = np.maximum(dist, PROB_FLOOR)
    return d / d.sum()


# ============================================================================
# REGIME BLENDING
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


def _compute_3d_weights(round_survival, round_metrics, round_priors, obs_surv, obs_sett, obs_port):
    """Compute 3D matching weights (shared by blend-only and density-scaled)."""
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}, valid_rids

    use_3d = round_metrics and obs_sett is not None and obs_port is not None and obs_sett > 0.001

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

    # Min-K floor: k=4, frac=0.08
    total_w = sum(weights.values())
    if total_w > 0:
        sorted_rids = sorted(weights.keys(), key=lambda r: -weights[r])
        min_w = 0.08 * total_w
        for r in sorted_rids[:4]:
            weights[r] = max(weights[r], min_w)
        total_w = sum(weights.values())
        weights = {k: v / total_w for k, v in weights.items()}

    return weights, valid_rids


def _handle_special_regimes(round_priors, round_survival, obs_surv):
    """Handle apocalyptic and LOW regimes. Returns priors or None."""
    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return None

    # Apocalyptic (surv < 0.05)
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

    # LOW regime (0.05-0.12): bracketing interpolation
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

    return None  # Normal regime, use 3D matching


def get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv, obs_sett=None, obs_port=None):
    """Blend-only priors (no density scaling)."""
    special = _handle_special_regimes(round_priors, round_survival, obs_surv)
    if special is not None:
        return special

    weights, valid_rids = _compute_3d_weights(round_survival, round_metrics, round_priors, obs_surv, obs_sett, obs_port)
    if not valid_rids:
        return {}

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


def get_density_scaled_priors(round_priors, round_survival, round_metrics, observed_metrics,
                               clamp_lo=0.60, clamp_hi=5.0):
    """Density-scaled priors with configurable clamp range."""
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

    # Safety fallback
    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        return get_blend_only_priors(round_priors, round_survival, round_metrics, obs_surv)

    special = _handle_special_regimes(round_priors, round_survival, obs_surv)
    if special is not None:
        return special

    weights, valid_rids = _compute_3d_weights(round_survival, round_metrics, round_priors, obs_surv, obs_sett, obs_port)
    if not valid_rids:
        return {}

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


def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n):
    """Run empirical Bayesian blend + channel floor with v22.2/v22.3 params."""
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

            alpha = n / (n + K)
            p = alpha * emp_p + (1 - alpha) * regime_p

        cat_updated_priors[cat] = p

    # Apply channel floor (v22.2)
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


def build_prediction(grid, priors):
    """Build 40x40x6 prediction with v22.3 corrections (sett_mult=1.15 only)."""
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

            # v22.3 corrections: sett_mult=1.15 only, no port_coast_mult, no learned bias
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= SETT_MULT
                total = prior.sum()
                if total > 0: prior = prior / total

            pred[y, x] = apply_floor(prior)

    return pred


# ============================================================================
# CONFIGURATIONS
# ============================================================================

CONFIGS = {
    "A_density_scaled_060_50": {
        "desc": "Current pipeline: density-scaled [0.60, 5.0] -> empirical blend -> floor",
        "mode": "density_scaled",
        "clamp_lo": 0.60,
        "clamp_hi": 5.0,
    },
    "B_blend_only": {
        "desc": "Blend-only priors (NO density scaling) -> empirical blend -> floor",
        "mode": "blend_only",
    },
    "C1_density_080_20": {
        "desc": "Density-scaled with tighter clamp [0.80, 2.0] -> empirical blend -> floor",
        "mode": "density_scaled",
        "clamp_lo": 0.80,
        "clamp_hi": 2.0,
    },
    "C2_density_070_30": {
        "desc": "Density-scaled with tighter clamp [0.70, 3.0] -> empirical blend -> floor",
        "mode": "density_scaled",
        "clamp_lo": 0.70,
        "clamp_hi": 3.0,
    },
    "C3_density_090_15": {
        "desc": "Density-scaled with tighter clamp [0.90, 1.5] -> empirical blend -> floor",
        "mode": "density_scaled",
        "clamp_lo": 0.90,
        "clamp_hi": 1.5,
    },
}


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_backtest():
    print("=" * 80)
    print("BACKTEST: Density Scaling OFF vs ON")
    print("=" * 80)
    print(f"  K_coast={K_COAST}, K_inland={K_INLAND}")
    print(f"  FLOOR_FRAC_COAST={FLOOR_FRAC_COAST}, FLOOR_FRAC_INLAND={FLOOR_FRAC_INLAND}")
    print(f"  FLOOR_MIN_PROB={FLOOR_MIN_PROB}")
    print(f"  sett_mult={SETT_MULT}, no port_coast_mult, no learned bias")
    print(f"  PROB_FLOOR={PROB_FLOOR}")

    # Load GT data
    print("\nLoading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded")

    # Pre-compute per-round priors, survival, metrics
    print("\nPre-computing per-round priors and metrics...")
    round_info = {}
    for rid in round_ids:
        priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid])
        round_info[rid] = {"priors": priors, "survival": survival, "metrics": metrics}
        print(f"  {rid[:12]}: surv={survival:.3f} sett={metrics['sett_density']:.4f} "
              f"port={metrics['port_density']:.5f}")

    # Pre-compute stochastic observations (5 seeds per round)
    print("\nPre-computing stochastic observations (5 seeds each)...")
    rng = np.random.default_rng(42)
    stochastic_obs = {}
    for rid in round_ids:
        test_data = all_rounds[rid][0]
        cat_obs_sum, cat_obs_n = simulate_stochastic_obs(test_data, rng, n_seeds=5)
        obs_metrics = compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n)

        # Compute observed survival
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
        print(f"  {rid[:12]}: obs_surv={obs_surv:.3f} sett={obs_metrics['sett_density']:.4f} "
              f"port={obs_metrics['port_density']:.5f}")

    # Run LOO for each config
    print(f"\n{'='*80}")
    print(f"Running {len(CONFIGS)} configs x {len(round_ids)} rounds LOO...")
    print(f"{'='*80}")

    results = {}
    t0 = time.time()

    for cfg_name, cfg in CONFIGS.items():
        config_scores = {}
        print(f"\n  Config: {cfg_name}")
        print(f"    {cfg['desc']}")

        for test_rid in round_ids:
            # Build training set (exclude test round)
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[r]["priors"] for r in train_rids}
            train_survival = {r: round_info[r]["survival"] for r in train_rids}
            train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

            # Get stochastic obs for test round
            cat_obs_sum, cat_obs_n, obs_metrics, obs_surv = stochastic_obs[test_rid]

            # Get regime priors depending on mode
            if cfg["mode"] == "blend_only":
                ensemble_priors = get_blend_only_priors(
                    train_priors, train_survival, train_metrics,
                    obs_surv, obs_metrics["sett_density"], obs_metrics["port_density"]
                )
            else:
                # density_scaled
                full_obs = {"survival_rate": obs_surv, **obs_metrics}
                ensemble_priors = get_density_scaled_priors(
                    train_priors, train_survival, train_metrics, full_obs,
                    clamp_lo=cfg["clamp_lo"], clamp_hi=cfg["clamp_hi"]
                )

            # Run empirical blend + floor
            blended = run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n)

            # Build prediction and score
            test_data = all_rounds[test_rid][0]
            pred = build_prediction(test_data["initial_grid"], blended)
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = score

        avg_score = np.mean(list(config_scores.values()))
        results[cfg_name] = {
            "scores": config_scores,
            "avg": avg_score,
            "desc": cfg["desc"],
        }
        print(f"    Average: {avg_score:.2f}")

    total_time = time.time() - t0
    print(f"\nTotal time: {total_time:.1f}s")

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])

    print(f"\n{'Rank':<5} {'Config':<30} {'Avg Score':<12} {'Description'}")
    print("-" * 95)
    for i, (name, r) in enumerate(ranked):
        print(f"{i+1:<5} {name:<30} {r['avg']:<12.2f} {r['desc']}")

    # Baseline comparison
    baseline_name = "A_density_scaled_060_50"
    baseline_avg = results[baseline_name]["avg"]
    print(f"\n--- Delta vs Baseline ({baseline_name}, avg={baseline_avg:.2f}) ---")
    for name, r in ranked:
        delta = r["avg"] - baseline_avg
        marker = " <-- BASELINE" if name == baseline_name else ""
        print(f"  {name}: {r['avg']:.2f} ({delta:+.2f}){marker}")

    # Per-round breakdown
    print(f"\n--- Per-round scores ---")
    header = f"{'Round':<14} {'Surv':<8}"
    for name in [n for n, _ in ranked]:
        header += f" {name[:12]:<14}"
    print(header)
    print("-" * (22 + 14 * len(ranked)))

    # Find R12 round_id
    r12_rid = None
    for rid in round_ids:
        surv = round_info[rid]["survival"]
        for name, r in ranked:
            score = r["scores"][rid]

        if abs(surv - 0.601) < 0.01 or abs(surv - 0.595) < 0.01:
            r12_rid = rid

    for rid in round_ids:
        surv = round_info[rid]["survival"]
        marker = " <-- R12" if rid == r12_rid else ""
        line = f"  {rid[:12]:<12} {surv:<8.3f}"
        for name, r in ranked:
            score = r["scores"][rid]
            line += f" {score:<14.2f}"
        print(f"{line}{marker}")

    # Averages row
    line = f"  {'AVERAGE':<12} {'---':<8}"
    for name, r in ranked:
        line += f" {r['avg']:<14.2f}"
    print(line)

    # Improvement/regression analysis
    print(f"\n--- Rounds that IMPROVE most with blend-only (B) vs density-scaled (A) ---")
    blend_name = "B_blend_only"
    if blend_name in results and baseline_name in results:
        deltas = []
        for rid in round_ids:
            d = results[blend_name]["scores"][rid] - results[baseline_name]["scores"][rid]
            surv = round_info[rid]["survival"]
            deltas.append((rid, d, surv))

        deltas.sort(key=lambda x: -x[1])
        print(f"  {'Round':<14} {'Surv':<8} {'A (baseline)':<14} {'B (blend-only)':<16} {'Delta':<8}")
        print(f"  {'-'*60}")
        for rid, d, surv in deltas:
            a = results[baseline_name]["scores"][rid]
            b = results[blend_name]["scores"][rid]
            marker = " IMPROVE" if d > 0.1 else (" REGRESS" if d < -0.1 else "")
            print(f"  {rid[:12]:<12} {surv:<8.3f} {a:<14.2f} {b:<16.2f} {d:+.2f}{marker}")

    # R12 deep analysis
    if r12_rid:
        print(f"\n--- R12 Analysis (surv={round_info[r12_rid]['survival']:.3f}) ---")
        for name, r in ranked:
            print(f"  {name}: {r['scores'][r12_rid]:.2f}")

    # Determine winner
    best_name, best_result = ranked[0]
    print(f"\n{'='*80}")
    print(f"WINNER: {best_name}")
    print(f"Average stochastic LOO score: {best_result['avg']:.2f}")
    print(f"Delta vs baseline: {best_result['avg'] - baseline_avg:+.2f}")
    print(f"{'='*80}")

    # Save results
    save_results = {
        "configs": {},
        "winner": best_name,
        "winner_avg": best_result["avg"],
        "baseline_avg": baseline_avg,
        "delta": best_result["avg"] - baseline_avg,
    }
    for name, r in results.items():
        save_results["configs"][name] = {
            "avg": r["avg"],
            "desc": r["desc"],
            "scores": {k: float(v) for k, v in r["scores"].items()},
        }

    out_path = os.path.join(os.path.dirname(__file__), "backtest_density_results.json")
    with open(out_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return best_name, best_result, baseline_avg


if __name__ == "__main__":
    best_name, best_result, baseline_avg = run_backtest()
