#!/usr/bin/env python3
"""
v12 LOO Backtest — Validates v12 deep-optimized parameters against v11 and v10.
Uses all available GT data with strict leave-one-round-out.
"""
import numpy as np
import json
import os
from collections import defaultdict

GT_DIR = "/home/user/workspace/astar_ground_truth"
STATE_FILE = "/home/user/workspace/astar_state.json"

with open(STATE_FILE) as f:
    state = json.load(f)

def classify_cell(x, y, grid, sett_set):
    H, W = len(grid), len(grid[0])
    terrain = int(grid[y][x])
    if terrain in (10, 11): return "water"
    if terrain == 5: return "mountain"
    base = "plains" if terrain in (0, 1) else "forest"
    is_coast = any(0 <= x+dx < W and 0 <= y+dy < H and int(grid[y+dy][x+dx]) == 10
                   for dx in range(-1,2) for dy in range(-1,2))
    min_d = min((max(abs(x-sx), abs(y-sy)) for sx, sy in sett_set), default=99)
    d = min(min_d, 8)
    if is_coast:
        nw = sum(1 for dx in range(-1,2) for dy in range(-1,2)
                 if not (dx==0 and dy==0) and 0<=x+dx<W and 0<=y+dy<H and int(grid[y+dy][x+dx])==10)
        wb = "w1" if nw <= 1 else ("w2" if nw == 2 else "w3p")
        return f"{base}_coast_d{d}_{wb}"
    return f"{base}_d{d}"

def apply_floor(p, floor):
    p = np.maximum(p, floor)
    return p / p.sum()

def score_pred(pred, gt):
    H, W = pred.shape[:2]
    total_kl = 0
    for y in range(H):
        for x in range(W):
            p = np.array(gt[y][x]) if isinstance(gt[y][x], list) else gt[y][x]
            q = pred[y, x]
            for i in range(6):
                if p[i] > 0:
                    total_kl += p[i] * np.log(p[i] / max(q[i], 1e-10))
    return 100 * np.exp(-3 * total_kl / (H * W))

def geo_mean(cands, ws):
    cats = set()
    for c in cands: cats.update(c.keys())
    tw = sum(ws); ws = [w/tw for w in ws]
    res = {}
    for cat in cats:
        ls = np.zeros(6); wu = 0
        for c, w in zip(cands, ws):
            p = c.get(cat)
            if p is not None:
                p = np.maximum(np.array(p) if isinstance(p, list) else p, 1e-8)
                ls += w * np.log(p); wu += w
        if wu > 0:
            ls /= wu; gm = np.exp(ls); res[cat] = gm / gm.sum()
        else:
            res[cat] = np.ones(6)/6
    return res

def build_pred(grid, sett_set, priors, floor):
    H, W = len(grid), len(grid[0])
    pred = np.zeros((H, W, 6))
    for y in range(H):
        for x in range(W):
            cat = classify_cell(x, y, grid, sett_set)
            p = priors.get(cat)
            if p is None:
                for suf in ["_w1", "_w2", "_w3p"]:
                    if cat.endswith(suf):
                        p = priors.get(cat[:-len(suf)]); break
                if p is None and "coast" in cat:
                    b = cat.split("_coast")[0] + "_d" + cat.split("_d")[-1].split("_")[0]
                    p = priors.get(b, np.ones(6)/6)
                elif p is None:
                    p = np.ones(6)/6
            pred[y, x] = apply_floor(np.array(p) if isinstance(p, list) else p, floor)
    return pred

# Load GT
gt_files = sorted([f for f in os.listdir(GT_DIR) if f.endswith('.json')])
round_files = defaultdict(list)
for fname in gt_files:
    rid = fname.split("_seed")[0]
    round_files[rid].append(fname)

round_priors = {}; round_survival = {}; round_metrics = {}; round_gt_data = {}
for rid, files in round_files.items():
    cats = defaultdict(list); survs, sds, pds, rds = [], [], [], []
    round_gt_data[rid] = []
    for fname in files:
        with open(os.path.join(GT_DIR, fname)) as f: data = json.load(f)
        gt = np.array(data["ground_truth"]); grid = data["initial_grid"]
        H, W = len(grid), len(grid[0])
        ss = {(x,y) for y in range(H) for x in range(W) if int(grid[y][x])==1}
        round_gt_data[rid].append((grid, ss, gt))
        sl = list(ss)
        if sl: survs.append(np.mean([gt[y][x][1] for x,y in sl]))
        lc, sc, pc, rc = 0, 0, 0, 0
        for y in range(H):
            for x in range(W):
                cat = classify_cell(x, y, grid, ss); cats[cat].append(gt[y][x])
                if int(grid[y][x]) not in (10,5): lc+=1; sc+=gt[y][x][1]; pc+=gt[y][x][2]; rc+=gt[y][x][3]
        if lc > 0: sds.append(sc/lc); pds.append(pc/lc); rds.append(rc/lc)
    round_priors[rid] = {c: np.mean(s, axis=0).tolist() for c,s in cats.items() if len(s)>=3}
    if survs: round_survival[rid] = float(np.mean(survs))
    if sds: round_metrics[rid] = {"sett_density": float(np.mean(sds)), "port_density": float(np.mean(pds)), "ruin_density": float(np.mean(rds))}

scores_data = state.get("scores", {})
rn = {rid: scores_data.get(rid, {}).get("round_number", "?") for rid in round_files}

# Version configs
CONFIGS = {
    "v10_blend": {"sigma_s": 0.12, "sigma_sett": None, "sigma_port": None,
                   "surv_u": 0.04, "clamp_lo": 0.5, "clamp_hi": 2.0,
                   "floor": 0.0005, "center_w": 0.6, "n_cand": 3},
    "v11+3D": {"sigma_s": 0.15, "sigma_sett": 0.03, "sigma_port": 0.008,
                "surv_u": 0.04, "clamp_lo": 0.5, "clamp_hi": 2.0,
                "floor": 0.0005, "center_w": 0.6, "n_cand": 3},
    "v12_opt": {"sigma_s": 0.50, "sigma_sett": 0.03, "sigma_port": 0.015,
                "surv_u": 0.16, "clamp_lo": 0.7, "clamp_hi": 2.5,
                "floor": 0.00005, "center_w": 0.6, "n_cand": 3},
}

def run_config(cfg):
    sigma_s = cfg["sigma_s"]
    sigma_sett = cfg.get("sigma_sett")
    sigma_port = cfg.get("sigma_port")
    surv_u = cfg["surv_u"]
    clamp_lo = cfg["clamp_lo"]
    clamp_hi = cfg["clamp_hi"]
    floor = cfg["floor"]
    center_w = cfg["center_w"]
    n_cand = cfg["n_cand"]
    use_3d = sigma_sett is not None and sigma_port is not None
    
    results = {}
    for test_rid in round_files:
        surv = round_survival.get(test_rid, 0)
        om = round_metrics.get(test_rid, {}).copy()
        om["survival_rate"] = surv
        
        def blend(metrics, excl):
            obs_s = metrics.get("survival_rate", 0.3)
            obs_sd = metrics.get("sett_density", 0.1)
            obs_pd = metrics.get("port_density", 0.005)
            obs_rd = metrics.get("ruin_density", 0.01)
            if obs_s < 0.05:
                apoc = [r for r, s in round_survival.items() if s < 0.05 and r != excl]
                if apoc:
                    best = min(apoc, key=lambda r: abs(round_survival[r] - obs_s))
                    return {k: np.array(v) for k, v in round_priors[best].items()}
                return {}
            valids = [r for r in round_survival if r in round_priors and r != excl]
            wts = {}
            for r in valids:
                ds = abs(round_survival[r] - obs_s)
                if use_3d:
                    m = round_metrics.get(r, {})
                    dd = abs(m.get("sett_density", 0.1) - obs_sd)
                    dp = abs(m.get("port_density", 0.005) - obs_pd)
                    wts[r] = np.exp(-0.5 * ((ds/sigma_s)**2 + (dd/sigma_sett)**2 + (dp/sigma_port)**2))
                else:
                    wts[r] = np.exp(-0.5 * (ds / sigma_s) ** 2)
            tw = sum(wts.values())
            if tw > 0: wts = {k: v/tw for k, v in wts.items()}
            all_c = set()
            for r in valids: all_c.update(round_priors[r].keys())
            blended = {}
            for cat in all_c:
                bd = np.zeros(6); wu = 0
                for r, w in wts.items():
                    if cat in round_priors[r]:
                        p = np.array(round_priors[r][cat]).copy()
                        if cat not in ("water", "mountain"):
                            m2 = round_metrics.get(r, {})
                            es = max(obs_sd, 0.01); ep = max(obs_pd, 0.001); er = max(obs_rd, 0.001)
                            ss = max(clamp_lo, min(clamp_hi, es / max(m2.get("sett_density", es), 0.0001)))
                            ps = max(clamp_lo, min(clamp_hi, ep / max(m2.get("port_density", ep), 0.00001)))
                            rs = max(clamp_lo, min(clamp_hi, er / max(m2.get("ruin_density", er), 0.0001)))
                            p[1]*=ss; p[2]*=ps; p[3]*=rs; t=p.sum()
                            if t>0: p=p/t
                        bd += w*p; wu += w
                blended[cat] = bd/wu if wu > 0 else np.ones(6)/6
            if obs_s < 0.12:
                t = max(0, min(1, (0.12 - obs_s) / 0.07))
                apoc = [r for r, s in round_survival.items() if s < 0.05 and r != excl]
                if apoc:
                    best = min(apoc, key=lambda r: abs(round_survival[r] - obs_s))
                    ap = {k: np.array(v) for k, v in round_priors[best].items()}
                    final = {}
                    for cat in set(list(blended.keys()) + list(ap.keys())):
                        b = np.array(blended.get(cat, np.ones(6)/6))
                        a = np.array(ap.get(cat, np.ones(6)/6))
                        final[cat] = t * a + (1 - t) * b
                    return final
            return blended
        
        cands = [blend(om, test_rid)]
        if not cands[0]:
            results[test_rid] = 0; continue
        sw = (1.0 - center_w) / 2
        hm = om.copy(); hm["survival_rate"] = min(1, om["survival_rate"] + surv_u)
        hm["sett_density"] = om.get("sett_density", 0.1) * 1.15
        cands.append(blend(hm, test_rid))
        lm = om.copy(); lm["survival_rate"] = max(0, om["survival_rate"] - surv_u)
        lm["sett_density"] = om.get("sett_density", 0.1) * 0.85
        cands.append(blend(lm, test_rid))
        weights = [center_w, sw, sw]
        ensemble = geo_mean(cands, weights)
        
        seed_scores = []
        for grid, ss, gt in round_gt_data[test_rid]:
            pred = build_pred(grid, ss, ensemble, floor)
            seed_scores.append(score_pred(pred, gt))
        results[test_rid] = np.mean(seed_scores)
    return results

# Run all configs
print("=" * 80)
print("v12 LOO BACKTEST — Comparing v10 → v11 → v12")
print("=" * 80)

all_results = {}
for name, cfg in CONFIGS.items():
    all_results[name] = run_config(cfg)

# Print table
round_weights = {1: 1.05, 2: 1.10, 3: 1.16, 4: 1.22, 5: 1.28, 6: 1.34, 7: 1.4071}

header = f"{'Round':>6} {'Surv':>6}"
for name in CONFIGS: header += f" {name:>12}"
header += f" {'v12-v10':>10} {'Regime':>15}"
print(header)
print("-" * len(header))

for rid in sorted(round_files.keys(), key=lambda r: rn.get(r, 0)):
    r_num = rn[rid]
    surv = round_survival.get(rid, 0)
    regime = "Apocalyptic" if surv < 0.05 else ("High-conf" if surv > 0.4 else ("Moderate" if surv > 0.15 else "Low"))
    row = f"R{r_num:>5} {surv:>6.3f}"
    scores = []
    for name in CONFIGS:
        s = all_results[name].get(rid, 0)
        row += f" {s:>12.2f}"
        scores.append(s)
    delta = scores[-1] - scores[0]
    row += f" {delta:>+10.2f} {regime:>15}"
    print(row)

print("-" * len(header))
row = f"{'AVG':>6} {'':>6}"
for name in CONFIGS:
    vals = [v for v in all_results[name].values() if v > 0]
    row += f" {np.mean(vals):>12.2f}"
row += f" {np.mean([v for v in all_results['v12_opt'].values() if v > 0]) - np.mean([v for v in all_results['v10_blend'].values() if v > 0]):>+10.2f}"
print(row)

print(f"\nNote: R3 (apocalyptic) excluded from averages (LOO leaves only ref round out)")
