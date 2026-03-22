#!/usr/bin/env python3
"""
Backtest v24 Combined: Cell-Level + ns_cap2 + K_coast=25.

Tests 5 configs via 16-round stochastic LOO (5 seeds, 1 sample/cell/seed):
1. v23 baseline (ns_cap4, K_coast=15, no cell-level)
2. v24 full combined (ns_cap2, K_coast=25, K_cell=30)
3. cell-level + ns_cap2 only (ns_cap2, K_coast=15, K_cell=30)
4. cell-level only (ns_cap4, K_coast=15, K_cell=30)
5. ns_cap2 only (ns_cap2, K_coast=15, no cell-level)
"""

import numpy as np
import json
import os
import re
import time
from collections import defaultdict

GT_DIR = os.path.join(os.path.dirname(__file__), "astar_ground_truth")
PROB_FLOOR = 5e-5  # v23

# v23 parameters
SIGMA_S = 0.05
SIGMA_SETT = 0.10
SIGMA_PORT = 0.005
FLOOR_FRAC_COAST = 0.80
FLOOR_FRAC_INLAND = 0.50
FLOOR_MIN_PROB = 0.002
SETT_MULT = 1.15


# ============================================================================
# CELL CLASSIFICATION HELPERS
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

def make_classify_cell(ns_cap=4):
    """Create classify_cell with given ns cap (4 or 2)."""
    def classify_cell(x, y, grid, sett_set):
        code = int(grid[y][x])
        if (x, y) in sett_set:
            base = "sett_coastal" if is_adj_water(x, y, grid) else "sett_inland"
            ns = count_setts_d3(x, y, sett_set)
            return f"{base}_ns{min(ns, ns_cap)}"
        if code == 10:
            return "water"
        if code == 5:
            return "mountain"
        d = min(get_dist(x, y, sett_set), 8)
        coastal = is_adj_water(x, y, grid)
        terrain = "forest" if code == 4 else "plains"
        ns = count_setts_d3(x, y, sett_set)
        ns_bin = f"_ns{min(ns, ns_cap)}"
        if coastal:
            nw = count_water_neighbors(x, y, grid)
            nw_bin = "w1" if nw <= 1 else ("w2" if nw == 2 else "w3p")
            return f"{terrain}_coast_d{d}_{nw_bin}{ns_bin}"
        return f"{terrain}_d{d}{ns_bin}"
    return classify_cell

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


def get_regime_adapted_priors(round_priors, round_survival, round_metrics, observed_metrics):
    """Full regime-adapted priors with density scaling. v23 parameters."""
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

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


def simulate_stochastic_obs_with_cells(gt_data, rng, classify_fn, n_seeds=5):
    """Simulate stochastic observations: 1 sample per cell per seed.

    Returns:
        cat_obs_sum: dict of cat -> np.zeros(6)
        cat_obs_n: dict of cat -> int
        cell_obs: dict of (y,x) -> np.zeros(6)
    """
    grid = gt_data["initial_grid"]
    gt = np.array(gt_data["ground_truth"])
    H, W = len(grid), len(grid[0])
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    cat_obs_sum = defaultdict(lambda: np.zeros(6))
    cat_obs_n = defaultdict(int)
    cell_obs = {}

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
# EMPIRICAL BLEND
# ============================================================================

def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n, K_coast, K_inland):
    """Run empirical Bayesian blend + channel floor with v23 parameters."""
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


def build_prediction(grid, priors, classify_fn, cell_obs=None, K_cell=None):
    """Build 40x40x6 prediction with optional cell-level update."""
    H, W = len(grid), len(grid[0])
    pred = np.zeros((H, W, 6))
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    for y in range(H):
        for x in range(W):
            cat = classify_fn(x, y, grid, sett_set)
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

            # v23 bias: sett x1.15 only
            if cat not in ("water", "mountain"):
                prior = prior.copy()
                prior[1] *= SETT_MULT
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
    print("BACKTEST v24: Combined Cell-Level + ns_cap2 + K_coast=25")
    print("=" * 80)

    # Load data
    print("\nLoading ground truth data...")
    all_rounds = load_gt_data()
    round_ids = sorted(all_rounds.keys())
    print(f"  {len(round_ids)} rounds loaded")

    # Define configs
    configs = [
        {
            "name": "C1_v23_baseline",
            "ns_cap": 4,
            "K_coast": 15, "K_inland": 100,
            "K_cell": None,
        },
        {
            "name": "C2_v24_full",
            "ns_cap": 2,
            "K_coast": 25, "K_inland": 100,
            "K_cell": 30,
        },
        {
            "name": "C3_cell+ns2_Kc15",
            "ns_cap": 2,
            "K_coast": 15, "K_inland": 100,
            "K_cell": 30,
        },
        {
            "name": "C4_cell_only",
            "ns_cap": 4,
            "K_coast": 15, "K_inland": 100,
            "K_cell": 30,
        },
        {
            "name": "C5_ns2_only",
            "ns_cap": 2,
            "K_coast": 15, "K_inland": 100,
            "K_cell": None,
        },
    ]

    # We need separate priors and obs per ns_cap, so group by ns_cap
    ns_caps_needed = set(c["ns_cap"] for c in configs)
    classify_fns = {cap: make_classify_cell(cap) for cap in ns_caps_needed}

    # Pre-compute per-round priors for each ns_cap
    print("\nPre-computing per-round priors and metrics...")
    round_info = {}  # (ns_cap, rid) -> {priors, survival, metrics}
    for ns_cap in ns_caps_needed:
        cfn = classify_fns[ns_cap]
        for rid in round_ids:
            priors, survival, metrics = compute_round_priors_and_metrics(all_rounds[rid], cfn)
            round_info[(ns_cap, rid)] = {"priors": priors, "survival": survival, "metrics": metrics}
        print(f"  ns_cap={ns_cap}: computed for {len(round_ids)} rounds")

    # Pre-compute stochastic observations for each ns_cap
    print("\nPre-computing stochastic observations...")
    rng = np.random.default_rng(42)
    stochastic_obs = {}  # (ns_cap, rid) -> (cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv)
    for ns_cap in sorted(ns_caps_needed):
        cfn = classify_fns[ns_cap]
        for rid in round_ids:
            test_data = all_rounds[rid][0]
            cat_obs_sum, cat_obs_n, cell_obs = simulate_stochastic_obs_with_cells(test_data, rng, cfn, n_seeds=5)
            obs_metrics = compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n)

            # Compute observed survival
            grid = test_data["initial_grid"]
            H, W = len(grid), len(grid[0])
            sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}
            sett_surv = 0
            sett_total = 0
            for (sx, sy) in sett_set:
                cat = cfn(sx, sy, grid, sett_set)
                if cat in cat_obs_sum:
                    sett_surv += cat_obs_sum[cat][1]
                    sett_total += cat_obs_sum[cat].sum()
            obs_surv = sett_surv / max(sett_total, 1)

            stochastic_obs[(ns_cap, rid)] = (cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv)
        print(f"  ns_cap={ns_cap}: obs for {len(round_ids)} rounds")

    # Run LOO backtest
    print(f"\nRunning LOO backtest: {len(configs)} configs x {len(round_ids)} rounds")
    results = {}
    t0 = time.time()

    for ci, config in enumerate(configs):
        ns_cap = config["ns_cap"]
        cfn = classify_fns[ns_cap]
        config_scores = {}

        for test_rid in round_ids:
            train_rids = [r for r in round_ids if r != test_rid]
            train_priors = {r: round_info[(ns_cap, r)]["priors"] for r in train_rids}
            train_survival = {r: round_info[(ns_cap, r)]["survival"] for r in train_rids}
            train_metrics = {r: round_info[(ns_cap, r)]["metrics"] for r in train_rids}

            cat_obs_sum, cat_obs_n, cell_obs, obs_metrics, obs_surv = stochastic_obs[(ns_cap, test_rid)]
            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            # Get ensemble priors
            ensemble_priors, regime_weights = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics
            )

            # Run empirical blend
            blended = run_empirical_blend(
                ensemble_priors, cat_obs_sum, cat_obs_n,
                K_coast=config["K_coast"],
                K_inland=config["K_inland"],
            )

            # Build prediction
            test_data = all_rounds[test_rid][0]
            pred = build_prediction(
                test_data["initial_grid"], blended, cfn,
                cell_obs=cell_obs if config["K_cell"] is not None else None,
                K_cell=config["K_cell"],
            )
            gt = np.array(test_data["ground_truth"])
            score = entropy_weighted_kl_score(pred, gt)
            config_scores[test_rid] = round(float(score), 4)

        avg_score = np.mean(list(config_scores.values()))
        results[config["name"]] = {
            "scores": config_scores,
            "avg": round(float(avg_score), 4),
            "config": {k: v for k, v in config.items()},
        }

        elapsed = time.time() - t0
        eta = elapsed / (ci + 1) * (len(configs) - ci - 1) if ci > 0 else 0
        print(f"  [{ci+1}/{len(configs)}] {config['name']:<25} avg={avg_score:.4f}  "
              f"[{elapsed:.0f}s, ~{eta:.0f}s left]")

    total_time = time.time() - t0

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    # Sort by avg score
    sorted_configs = sorted(results.items(), key=lambda x: -x[1]["avg"])
    print(f"\n{'Config':<25} {'Avg':>8} {'Delta vs baseline':>18}")
    print("-" * 55)
    baseline_avg = results["C1_v23_baseline"]["avg"]
    for name, r in sorted_configs:
        delta = r["avg"] - baseline_avg
        marker = " ***" if name == "C2_v24_full" else ""
        print(f"{name:<25} {r['avg']:>8.4f} {delta:>+18.4f}{marker}")

    # Per-round comparison: baseline vs full v24
    print(f"\n{'Round':<20} {'C1 baseline':>12} {'C2 v24 full':>12} {'Delta':>8}")
    print("-" * 55)
    baseline_scores = results["C1_v23_baseline"]["scores"]
    v24_scores = results["C2_v24_full"]["scores"]
    wins = 0
    losses = 0
    for rid in round_ids:
        b = baseline_scores[rid]
        v = v24_scores[rid]
        d = v - b
        if d > 0:
            wins += 1
            marker = " W"
        elif d < 0:
            losses += 1
            marker = " L"
        else:
            marker = ""
        print(f"{rid:<20} {b:>12.4f} {v:>12.4f} {d:>+8.4f}{marker}")

    print(f"\nWins: {wins}, Losses: {losses}")
    v24_delta = results["C2_v24_full"]["avg"] - baseline_avg
    print(f"Combined v24 delta: {v24_delta:+.4f}")

    # Check interactions
    cell_delta = results["C4_cell_only"]["avg"] - baseline_avg
    ns2_delta = results["C5_ns2_only"]["avg"] - baseline_avg
    # K_coast delta is embedded in C2 vs C3
    kcoast_delta = results["C2_v24_full"]["avg"] - results["C3_cell+ns2_Kc15"]["avg"]
    sum_independent = cell_delta + ns2_delta + kcoast_delta
    interaction = v24_delta - sum_independent

    print(f"\nIndependent deltas:")
    print(f"  Cell-level (K_cell=30):  {cell_delta:+.4f}")
    print(f"  ns_cap2:                 {ns2_delta:+.4f}")
    print(f"  K_coast=25 (from C2-C3): {kcoast_delta:+.4f}")
    print(f"  Sum independent:         {sum_independent:+.4f}")
    print(f"  Actual combined:         {v24_delta:+.4f}")
    print(f"  Interaction:             {interaction:+.4f}")

    print(f"\nTotal time: {total_time:.1f}s")

    # Save results
    save_results = {
        "configs": {name: {"avg": r["avg"], "scores": r["scores"], "config": r["config"]}
                    for name, r in results.items()},
        "summary": {
            "baseline_avg": baseline_avg,
            "v24_full_avg": results["C2_v24_full"]["avg"],
            "v24_delta": v24_delta,
            "cell_delta": cell_delta,
            "ns2_delta": ns2_delta,
            "kcoast_delta": kcoast_delta,
            "sum_independent": sum_independent,
            "interaction": interaction,
            "wins": wins,
            "losses": losses,
        },
        "per_round_comparison": {
            rid: {
                "baseline": baseline_scores[rid],
                "v24_full": v24_scores[rid],
                "delta": round(v24_scores[rid] - baseline_scores[rid], 4),
            }
            for rid in round_ids
        },
    }

    out_path = os.path.join(os.path.dirname(__file__), "backtest_v24_results.json")
    with open(out_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    run_loo_backtest()
