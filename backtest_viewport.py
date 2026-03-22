#!/usr/bin/env python3
"""
Backtest Viewport Placement Optimization.

LOO over 16 rounds: for each test round, compare viewport placement strategies.
Each strategy selects 8 coverage viewports (15x15), then simulates stochastic
observations ONLY within those viewports. Scores against GT using full
empirical blend pipeline (v22.2: coast=0.80, inland=0.50).

Strategies:
  A) Current 3x3 grid (9 positions) with old scoring (uncovered_land + sett_bonus*0.3)
  B) Current 3x3 grid with information-value scoring
  C) Finer grid (every 5px: 6x6=36 positions) with information-value scoring
  D) Even finer grid (every 3px: 10x10=100 positions) with information-value scoring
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

# ============================================================================
# CELL CLASSIFICATION (copied from backtest_floor.py / astar_auto.py)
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
# REGIME BLENDING (from backtest_floor.py)
# ============================================================================

SIGMA_S = 0.03
SIGMA_SETT = 0.05
SIGMA_PORT = 0.002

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
    obs_surv = observed_metrics.get("survival_rate", 0.3)
    obs_sett = observed_metrics.get("sett_density", 0.10)
    obs_port = observed_metrics.get("port_density", 0.005)
    obs_ruin = observed_metrics.get("ruin_density", 0.01)

    valid_rids = [rid for rid in round_survival if rid in round_priors]
    if not valid_rids:
        return {}

    if obs_sett < 0.001 and obs_port < 0.0001 and obs_ruin < 0.001:
        # Blend-only (no density scaling)
        if obs_surv < 0.05:
            apocalyptic_rids = [rid for rid, s in round_survival.items() if s < 0.05]
            if apocalyptic_rids:
                best_rid = min(apocalyptic_rids, key=lambda r: abs(round_survival[r] - obs_surv))
                return {k: np.array(v) for k, v in round_priors[best_rid].items()}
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

        # Normal blend-only
        weights = {}
        for rid in valid_rids:
            ds = abs(round_survival[rid] - obs_surv)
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
            blended[cat] = blended_dist / w_used if w_used > 0 else np.ones(6) / 6
        return blended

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
# EMPIRICAL BLEND + CHANNEL FLOOR
# ============================================================================

def run_empirical_blend(ensemble_priors, cat_obs_sum, cat_obs_n,
                         K_coast=15, K_inland=100,
                         floor_frac_coast=0.80, floor_frac_inland=0.50,
                         floor_min_prob=0.002):
    K_DEFAULT = K_inland
    K_NEAR = K_inland
    K_FAR = K_inland
    K_COAST = K_coast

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


def build_prediction(grid, priors):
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
                prior[1] *= 1.15
                if "coast" in cat:
                    prior[2] *= 1.30
                total = prior.sum()
                if total > 0: prior = prior / total
            pred[y, x] = apply_floor(prior)
    return pred


# ============================================================================
# VIEWPORT PLACEMENT STRATEGIES
# ============================================================================

def get_detection_viewports(grid, sett_set):
    """Return 2 detection viewport positions centered on settlement centroids.

    Mimics astar_auto.py detection: find 2 clusters of settlements, center
    15x15 viewports on their centroids.
    """
    sett_list = list(sett_set)
    if not sett_list:
        return [(0, 0), (20, 20)]

    # Simple 2-cluster: split by x-median
    xs = [s[0] for s in sett_list]
    x_med = np.median(xs)
    cluster1 = [(sx, sy) for sx, sy in sett_list if sx <= x_med]
    cluster2 = [(sx, sy) for sx, sy in sett_list if sx > x_med]
    if not cluster1:
        cluster1 = sett_list[:len(sett_list)//2]
        cluster2 = sett_list[len(sett_list)//2:]
    if not cluster2:
        cluster2 = cluster1

    viewports = []
    for cluster in [cluster1, cluster2]:
        cx = int(np.mean([s[0] for s in cluster]))
        cy = int(np.mean([s[1] for s in cluster]))
        vx = max(0, min(25, cx - 7))
        vy = max(0, min(25, cy - 7))
        viewports.append((vx, vy))

    return viewports[:2]


def score_tile_old(tx, ty, grid, sett_list, covered):
    """Original scoring: uncovered_land + sett_bonus * 0.3"""
    uncovered_land = 0
    sett_bonus = 0
    for dy in range(15):
        for dx in range(15):
            x, y = tx + dx, ty + dy
            if x < 40 and y < 40:
                if (y, x) not in covered and int(grid[y][x]) not in (10, 5):
                    uncovered_land += 1
                for sx, sy in sett_list:
                    d = max(abs(x - sx), abs(y - sy))
                    if d <= 4:
                        sett_bonus += max(5 - d, 1)
                        break
    return uncovered_land + sett_bonus * 0.3


def score_tile_info_value(tx, ty, grid, sett_list, covered):
    """Information-value scoring: weight by cell importance.

    - Coastal land near settlements (d<=4): 5x
    - Non-coastal land near settlements (d<=4): 3x
    - Other land: 1x
    - Water/mountain: 0x
    - Only count uncovered cells
    """
    score = 0.0
    for dy in range(15):
        for dx in range(15):
            x, y = tx + dx, ty + dy
            if x >= 40 or y >= 40:
                continue
            if (y, x) in covered:
                continue
            code = int(grid[y][x])
            if code in (10, 5):  # water or mountain
                continue

            # Base value for land
            value = 1.0

            # Check settlement proximity
            min_dist = 99
            for sx, sy in sett_list:
                d = max(abs(x - sx), abs(y - sy))
                if d < min_dist:
                    min_dist = d

            if min_dist <= 4:
                coastal = is_adj_water(x, y, grid)
                if coastal:
                    value = 5.0  # High entropy + port signal
                else:
                    value = 3.0  # High entropy near settlements

            score += value
    return score


def select_coverage_viewports(grid, sett_set, detection_vps, tile_positions, scoring_fn, n_coverage=8):
    """Select n_coverage viewports from tile_positions using scoring_fn.

    Greedily picks best tile, updates covered set, repeats.
    """
    sett_list = list(sett_set)

    # Initialize covered set from detection viewports
    covered = set()
    for (vx, vy) in detection_vps:
        for dy in range(15):
            for dx in range(15):
                x, y = vx + dx, vy + dy
                if x < 40 and y < 40:
                    covered.add((y, x))

    selected = []
    for _ in range(n_coverage):
        best_score = -1
        best_tile = None
        for (tx, ty) in tile_positions:
            s = scoring_fn(tx, ty, grid, sett_list, covered)
            if s > best_score:
                best_score = s
                best_tile = (tx, ty)

        if best_tile is None:
            break

        selected.append(best_tile)
        # Update covered
        bx, by = best_tile
        for dy in range(15):
            for dx in range(15):
                x, y = bx + dx, by + dy
                if x < 40 and y < 40:
                    covered.add((y, x))

    return selected


# ============================================================================
# STOCHASTIC OBSERVATION SIMULATION (viewport-aware)
# ============================================================================

def simulate_viewport_observations(gt_data, viewports, rng, n_seeds=5):
    """Simulate stochastic observations ONLY within selected viewports.

    viewports: list of (vx, vy) positions for 15x15 windows (detection + coverage).
    Returns cross-seed aggregated observations per category.
    """
    grid = gt_data["initial_grid"]
    gt = np.array(gt_data["ground_truth"])
    H, W = len(grid), len(grid[0])
    sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

    # Build set of observable cells from viewports
    observable = set()
    for (vx, vy) in viewports:
        for dy in range(15):
            for dx in range(15):
                x, y = vx + dx, vy + dy
                if x < W and y < H:
                    observable.add((x, y))

    cat_obs_sum = defaultdict(lambda: np.zeros(6))
    cat_obs_n = defaultdict(int)

    for obs_seed in range(n_seeds):
        for (x, y) in observable:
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


def compute_obs_survival(cat_obs_sum, cat_obs_n, grid, sett_set):
    sett_surv = 0
    sett_total = 0
    for (sx, sy) in sett_set:
        cat = classify_cell(sx, sy, grid, sett_set)
        if cat in cat_obs_sum:
            sett_surv += cat_obs_sum[cat][1]
            sett_total += cat_obs_sum[cat].sum()
    return sett_surv / max(sett_total, 1)


# ============================================================================
# STRATEGY DEFINITIONS
# ============================================================================

TILE_3x3 = [
    (0, 0), (13, 0), (25, 0),
    (0, 13), (13, 13), (25, 13),
    (0, 25), (13, 25), (25, 25),
]

# Finer: every 5 pixels, capped at 25 so viewport stays in bounds
TILE_5PX = [(x, y) for y in range(0, 26, 5) for x in range(0, 26, 5)]

# Even finer: every 3 pixels
TILE_3PX = [(x, y) for y in range(0, 26, 3) for x in range(0, 26, 3)]

STRATEGIES = {
    "A_3x3_old_scoring": {
        "positions": TILE_3x3,
        "scoring": "old",
    },
    "B_3x3_info_value": {
        "positions": TILE_3x3,
        "scoring": "info_value",
    },
    "C_5px_info_value": {
        "positions": TILE_5PX,
        "scoring": "info_value",
    },
    "D_3px_info_value": {
        "positions": TILE_3PX,
        "scoring": "info_value",
    },
}


# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run_viewport_backtest():
    print("=" * 80)
    print("BACKTEST: Viewport Placement Optimization")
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

    print(f"\nStrategies to test: {list(STRATEGIES.keys())}")
    print(f"Tile positions per strategy: " +
          ", ".join(f"{k}={len(v['positions'])}" for k, v in STRATEGIES.items()))
    print(f"LOO folds: {len(round_ids)}")

    rng = np.random.default_rng(42)

    # Results: strategy -> {scores: {rid: score}, avg: float}
    results = {s: {"scores": {}} for s in STRATEGIES}

    t0 = time.time()

    for fold_idx, test_rid in enumerate(round_ids):
        print(f"\n--- Fold {fold_idx+1}/{len(round_ids)}: test={test_rid[:8]} ---")

        # Build training set
        train_rids = [r for r in round_ids if r != test_rid]
        train_priors = {r: round_info[r]["priors"] for r in train_rids}
        train_survival = {r: round_info[r]["survival"] for r in train_rids}
        train_metrics = {r: round_info[r]["metrics"] for r in train_rids}

        test_data = all_rounds[test_rid][0]  # seed 0's data (all share initial_grid)
        grid = test_data["initial_grid"]
        gt = np.array(test_data["ground_truth"])
        H, W = len(grid), len(grid[0])
        sett_set = {(x, y) for y in range(H) for x in range(W) if int(grid[y][x]) == 1}

        # Detection viewports (same for all strategies)
        detection_vps = get_detection_viewports(grid, sett_set)

        for strat_name, strat_cfg in STRATEGIES.items():
            # Use same RNG state for fair comparison within a fold
            strat_rng = np.random.default_rng(42 + fold_idx * 100)

            tile_positions = strat_cfg["positions"]
            if strat_cfg["scoring"] == "old":
                scoring_fn = score_tile_old
            else:
                scoring_fn = score_tile_info_value

            # Select 8 coverage viewports
            coverage_vps = select_coverage_viewports(
                grid, sett_set, detection_vps, tile_positions, scoring_fn, n_coverage=8
            )

            # All viewports = detection + coverage
            all_viewports = list(detection_vps) + coverage_vps

            # Count unique cells covered
            covered_cells = set()
            for (vx, vy) in all_viewports:
                for dy in range(15):
                    for dx in range(15):
                        x, y = vx + dx, vy + dy
                        if x < 40 and y < 40:
                            covered_cells.add((x, y))

            # Simulate stochastic observations within viewports
            cat_obs_sum, cat_obs_n = simulate_viewport_observations(
                test_data, all_viewports, strat_rng, n_seeds=5
            )

            # Compute observed metrics
            obs_metrics = compute_obs_metrics_from_stochastic(cat_obs_sum, cat_obs_n)
            obs_surv = compute_obs_survival(cat_obs_sum, cat_obs_n, grid, sett_set)

            full_obs_metrics = {"survival_rate": obs_surv, **obs_metrics}

            # Get regime-adapted priors
            ensemble_priors = get_regime_adapted_priors(
                train_priors, train_survival, train_metrics, full_obs_metrics
            )

            # Run empirical blend (v22.2 floors)
            blended = run_empirical_blend(
                ensemble_priors, cat_obs_sum, cat_obs_n,
                K_coast=15, K_inland=100,
                floor_frac_coast=0.80, floor_frac_inland=0.50,
                floor_min_prob=0.002,
            )

            # Build prediction and score
            pred = build_prediction(grid, blended)
            score = entropy_weighted_kl_score(pred, gt)
            results[strat_name]["scores"][test_rid] = score

        # Print fold results
        scores_str = "  ".join(
            f"{s.split('_')[0]}={results[s]['scores'][test_rid]:.2f}"
            for s in STRATEGIES
        )
        print(f"  {scores_str}  (cells covered: {len(covered_cells)})")

    total_time = time.time() - t0

    # Compute averages
    for s in results:
        results[s]["avg"] = float(np.mean(list(results[s]["scores"].values())))

    # ================================================================
    # REPORT
    # ================================================================
    print("\n" + "=" * 80)
    print("RESULTS: Viewport Placement Strategies")
    print("=" * 80)

    # Rankings
    ranked = sorted(results.items(), key=lambda x: -x[1]["avg"])
    print(f"\n{'Rank':<5} {'Strategy':<30} {'Avg Score':<12} {'Delta vs A'}")
    print("-" * 65)
    baseline_avg = results["A_3x3_old_scoring"]["avg"]
    for i, (name, r) in enumerate(ranked):
        delta = r["avg"] - baseline_avg
        print(f"{i+1:<5} {name:<30} {r['avg']:<12.4f} {delta:+.4f}")

    # Per-round breakdown
    print(f"\n--- Per-round scores ---")
    header = f"{'Round':<12} {'Surv':>6}"
    for s in STRATEGIES:
        header += f"  {s.split('_')[0]:>8}"
    print(header)
    print("-" * (14 + 8 + 10 * len(STRATEGIES)))

    for rid in round_ids:
        surv = round_info[rid]["survival"]
        line = f"{rid[:8]:<12} {surv:>6.3f}"
        for s in STRATEGIES:
            sc = results[s]["scores"][rid]
            line += f"  {sc:>8.2f}"
        print(line)

    # Per-round deltas (vs strategy A)
    print(f"\n--- Delta vs A (positive = better) ---")
    header = f"{'Round':<12}"
    strats_no_a = [s for s in STRATEGIES if s != "A_3x3_old_scoring"]
    for s in strats_no_a:
        header += f"  {s.split('_')[0]:>8}"
    print(header)
    print("-" * (14 + 10 * len(strats_no_a)))

    wins = {s: 0 for s in strats_no_a}
    for rid in round_ids:
        base_sc = results["A_3x3_old_scoring"]["scores"][rid]
        line = f"{rid[:8]:<12}"
        for s in strats_no_a:
            delta = results[s]["scores"][rid] - base_sc
            line += f"  {delta:>+8.2f}"
            if delta > 0:
                wins[s] += 1
        print(line)

    print(f"\nWins vs A:  " + "  ".join(f"{s.split('_')[0]}={wins[s]}/{len(round_ids)}" for s in strats_no_a))

    print(f"\nTotal backtest time: {total_time:.1f}s")

    # Save results
    output = {
        "strategies": {},
        "summary": {},
    }
    for s, r in results.items():
        output["strategies"][s] = {
            "avg_score": r["avg"],
            "per_round": {k: float(v) for k, v in r["scores"].items()},
        }
    output["summary"]["baseline"] = "A_3x3_old_scoring"
    output["summary"]["baseline_avg"] = baseline_avg
    output["summary"]["best_strategy"] = ranked[0][0]
    output["summary"]["best_avg"] = ranked[0][1]["avg"]
    output["summary"]["improvement"] = ranked[0][1]["avg"] - baseline_avg

    output_path = os.path.join(os.path.dirname(__file__), "backtest_viewport_results.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return ranked


if __name__ == "__main__":
    ranked = run_viewport_backtest()
