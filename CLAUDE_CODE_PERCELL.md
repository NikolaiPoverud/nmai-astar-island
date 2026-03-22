# Claude Code Task: Per-Cell ML Predictions

## SITUATION
- We're #31 (ws=191.69). Top team ws=196.56. Gap = 4.87 pts.
- Our category-based approach has a structural ceiling: all cells in the same category get identical predictions. This loses spatial information.
- Top teams likely use per-cell features. We need to close a 2-3 point gap.
- ~7 rounds left, weights 2.08→3.07. sklearn is available.
- 15 rounds of GT data (75 seeds, ~97K non-static training cells).

## THE APPROACH: sklearn RandomForest/GradientBoosting per-cell model

### Training Data
For each non-static cell in every GT seed, compute:

**Features (17 total):**
```python
# Terrain
terrain_forest = 1 if terrain == 4 else 0
is_settlement = 1 if terrain in (1, 2) else 0
is_port = 1 if terrain == 2 else 0
is_coastal = 1 if adjacent_to_water else 0
n_water = count_water_neighbors_8connected

# Spatial (MOST IMPORTANT — this is what categories miss)
dist_nearest_sett = chebyshev_distance_to_nearest(capped at 8)
dist_2nd_sett = chebyshev_distance_to_2nd_nearest(capped at 12)
n_setts_d2 = count_settlements_within_distance_2
n_setts_d3 = count_settlements_within_distance_3  
n_setts_d5 = count_settlements_within_distance_5

# Neighborhood
n_forest_adj = count_forest_in_8connected
n_plains_adj = count_plains_in_8connected
n_sett_adj = count_settlement_in_8connected

# Regime (same for all cells in a round, from detection queries)
survival_rate = float
sett_density = float
port_density = float
ruin_density = float
```

**Target**: 6-class probability distribution from GT `ground_truth[y][x]`

### Model Architecture
Train 6 separate regressors (one per class), then normalize:
```python
from sklearn.ensemble import GradientBoostingRegressor

models = []
for class_idx in range(6):
    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, min_samples_leaf=20
    )
    model.fit(X_train, y_train[:, class_idx])
    models.append(model)

# Predict: run all 6, then normalize
raw_preds = np.array([m.predict(X_test) for m in models]).T  # (n_cells, 6)
raw_preds = np.maximum(raw_preds, PROB_FLOOR)
preds = raw_preds / raw_preds.sum(axis=1, keepdims=True)
```

### How It Integrates with the Solver

The ML model REPLACES the category priors in `build_prediction()`, NOT the empirical blend. The pipeline becomes:

1. Phase 1: ML model predicts per-cell distributions (REPLACES category priors)
2. Phase 2-3: Queries + regime detection (unchanged)
3. Phase 4: Cross-seed empirical blend ON TOP of ML predictions (unchanged)

The ML model needs regime metrics (survival, sett_density, etc.) as input features. In Phase 1, use the quick-detection metrics. In Phase 4 resubmission, use the refined metrics.

### Implementation

**New function: `train_ml_model(gt_dir, state)`**
- Load all GT files
- Extract features + targets for every non-static cell
- Train 6 GradientBoosting regressors
- Return the trained models

**New function: `ml_predict(models, grid, settlements, regime_metrics)`**
- For each cell, compute the 17 features
- Run through 6 models
- Normalize to probability distributions
- Apply floor

**Modified `build_prediction()`**: Accept optional `ml_models` parameter. If provided, use ML prediction instead of category lookup.

**Modified `main()`**: Train the model once at startup from all GT data. Pass to `process_active_round()`.

### CRITICAL: LOO Validation

Before deploying, validate with 15-round LOO:
1. For each test round, train on other 14 rounds
2. Predict using ML model + regime metrics from the test round
3. Score against GT
4. Compare vs current category-based approach

**The ML model must beat the category approach on MOST rounds, not just average.**

### FALLBACK: Finer Categories (if ML fails)

If ML doesn't help, try extending the category system:
```python
# Add settlement density nearby
n_setts_d3 = count_settlements_within_distance_3
sett_bin = "ns1" if n_setts_d3 == 1 else "ns2" if n_setts_d3 == 2 else "ns3p"
category = f"{base_category}_{sett_bin}"
```

This adds one dimension to our 68 categories → ~200 categories. More granular but still simple.

## FILES
- `astar_ground_truth/` — 75 GT files (15 rounds)
- `astar_state.json` — regime metrics
- `astar_auto.py` — current v20 solver

## SCORING
```python
def score_prediction(pred_np, gt_np):
    eps = 1e-12
    entropy = -np.sum(gt_np * np.log(gt_np + eps), axis=-1)
    kl = np.sum(gt_np * np.log((gt_np + eps) / (pred_np + eps)), axis=-1)
    weighted_kl = np.sum(entropy * kl) / (np.sum(entropy) + eps)
    return 100 * np.exp(-3 * weighted_kl)
```

## RULES
1. Backup: `cp astar_auto.py astar_auto_v20_backup.py`
2. 15-round LOO with the CORRECT entropy-weighted scoring
3. The ML model trains on GT data only (no API calls)
4. The model must be FAST enough to train in <30 seconds (it trains every cron run)
5. If ML doesn't beat categories in LOO, fall back to finer categories
6. Do NOT remove the empirical blend (Phase 4) — ML replaces Phase 1 priors only
7. Write `PERCELL_FINDINGS.md`
