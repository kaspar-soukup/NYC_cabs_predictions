# XGBoost (model 5)

Next-hour pickups per taxi zone with gradient-boosted trees on the shared v1 features. Code: `src/models/xgb.py` (model, cross-validation, final test), `src/models/xgb_tune.py` (search), `src/models/xgb_extras.py` (other experiments and checks), `src/models/xgb_data_check.py` (data file comparison), `tests/test_xgb.py`, `tests/test_xgb_data_check.py`. Every number below is read from a result file under `reports/`: this folder, or `reports/linear/` for the team's linear models and baselines.

## Results in brief

| Combined pickups | Validation RMSE, five folds pooled (961,802 rows) | 2024 test RMSE (2,300,884 rows) |
|:--|--:|--:|
| Historical mean | 39.352 | 39.931 |
| Linear regression | 33.173 | 34.128 |
| Lasso (alpha 1e-4) | 32.585 | 33.745 |
| XGBoost, library defaults (100 trees) | 26.719 | not run |
| **XGBoost, locked settings** | **23.708** | **24.096** |
| XGBoost, locked settings, native missing values (sensitivity only) | 24.171 | 24.100 |

- Locked settings: learning rate 0.1, depth 6, L2 penalty 1000, 4,000 trees, everything else at the library default. They were fixed in `pickups/locked_config.json` before any 2024 prediction was made; 2024 was then predicted once with them, and once with the native-missing ablation declared in the same file.
- Against Lasso the locked model lowers RMSE by 27.2% in validation and 28.6% on 2024. Against the untuned model, tuning lowers validation RMSE by 11.3%.
- **Model-specific preprocessing that departs from the team specification.** The team's v1 features leave lags that land on the repeated hour of the autumn clock change missing, for trees to route natively. This model fills them with the same zone's last observed value before XGBoost sees them (see the section of that name). With native routing the same settings give 24.171 in validation (against 23.708, the whole difference in fold 5) and 24.100 on 2024 (against 24.096). The settings were locked with the carry-over before 2024 was looked at; the native 2024 number is a sensitivity disclosure and was not used to choose anything. XGBoost is far ahead of Lasso either way.
- **Training size.** With the validation month fixed at November 2023, RMSE is 33.89 with one month of training data and 25.44 with ten; the fit time grows about in proportion to the rows (31 s to 272 s).
- **Other service's history.** It changes the pooled RMSE by -1.10% for yellow taxi and -0.24% for ride-hail, with both signs across folds: no consistent gain.
- **Weather (sensitivity analysis, validation only).** Without the 10 weather inputs the validation RMSE is 23.349 (-1.51%), lower in all five folds. The locked model keeps them because the main results are on the team's v1 features. That variant was not run on 2024.
- **Data.** The local tables were checked row by row against Congge's files on 8 December 2026 and are identical (see *Data*).
- Random forest (model 4) had no published results when this was written, so it is not in the tables.

## Data

The feature tables and the evaluation rows were rebuilt on this machine with the team pipeline (`src/data/`, `src/features/build_features.py`; commands under *Reproduce*).

**Checked row by row against Congge's files on 8 December 2026: identical.** `src/models/xgb_data_check.py` compares the four files in `data/processed/` with the copies Congge shared, matching rows on `target`, `hour_utc` and `zone_id` (`data_check.csv`, one row per file and one per column):

| File                                 |       Rows |   Columns |   Keys in one file only |   Duplicate keys |   Missing values |   Missing in different places |   Largest absolute difference |   Rows beyond 1e-9 | Result    |
|:-------------------------------------|-----------:|----------:|------------------------:|-----------------:|-----------------:|------------------------------:|------------------------------:|-------------------:|:----------|
| `features_v1_pickups.parquet`        |  4,791,456 |        44 |                       0 |                0 |          381,683 |                             0 |                             0 |                  0 | identical |
| `features_v1_pickups_yellow.parquet` |  4,791,456 |        48 |                       0 |                0 |          438,537 |                             0 |                             0 |                  0 | identical |
| `features_v1_pickups_fhvhv.parquet`  |  4,791,456 |        48 |                       0 |                0 |          438,537 |                             0 |                             0 |                  0 | identical |
| `evaluation_rows_v1.parquet`         | 14,374,368 |         5 |                       0 |                0 |            3,144 |                             0 |                             0 |                  0 | identical |

Row counts, column names and column order are the same. The keys are the same set, in the same row order, with no duplicate. `feature_version` is `v1` in both. Missing values sit in the same places, and all 145 columns are equal value for value, so the 1e-9 tolerance was not needed. The one difference is the stored type of 11 text columns (`large_string` here, `string` in Congge's files), which comes from the library versions that wrote the files (pandas 3.1.2 and pyarrow 26.0.1 here, pandas 2.3.3 and pyarrow 25.0.1 there). Every result in this report is therefore the same with either copy.

**Reference models.** `python -m src.models.xgb_extras reference-check` refits the committed reference models on these tables and compares them with the published numbers in `reports/linear/pickups/` (`reference_check.csv`). The historical mean reproduces the published validation and 2024 numbers to a relative difference of 1e-15; linear regression (466 design columns) and Lasso reproduce `cv_scores.csv`, fold by fold and pooled, to 2e-13 and 7e-14. The published numbers are those of commit `6e3075a` (8 December 2026).

**Scoring.** Every score comes from the shared `src.evaluate` package. On 8 December 2026 the team moved scoring to `prepare_fold` and `score_prepared`, which take predictions in row order and no longer check keys or coverage, and the final evaluation to one JSON report. `src/models/xgb.py` uses that path and does the check itself: before anything is scored, `check_coverage` requires exactly one prediction for every eligible zone-hour of the period, and the same counts as the shared evaluation rows. The runs in this report were made before that change and scored with the evaluator's key-matched `score`. `python -m src.models.xgb_extras rescore --with-test` scored the saved predictions again with the new path, without refitting or predicting anything (`scorer_check.csv`). For the validation predictions of all 9 runs the largest relative difference from the stored tables is 5e-16 (45 tables). For the two sets of 2024 predictions, scored again on 8 December 2026, it is 5e-16 against the tables written at the time of the test (10 tables). The command writes nothing if that difference is above 1e-9. The 2024 tables are now stored in the team's layout, `test_metrics.json`; the CSV tables written by the original run held the same numbers and remain in the git history of this folder.

## Model and inputs

- `xgboost.XGBRegressor(objective="reg:squarederror", tree_method="hist")` (xgboost 3.4.2), trained on `y = log1p(pickups)`. Predictions stay on the log scale; the shared evaluator converts them with `max(expm1(pred), 0)`.
- Combined pickups use 38 inputs: every v1 feature except `month` (the list is in each `settings_*.json`). `hour_utc`, `target`, `actual`, `y` and `feature_version` are keys or labels, never inputs. The features are already shifted to the forecast cutoff, so nothing is shifted again. The trees keep `hour`, `dow`, `y_momentum` and `y_ratio_1_24`, which the linear models drop.
- `month` is left out. In every validation fold the month is later than all training months, so cross-validation cannot show whether it helps, and in 2024 it would replay month effects learned from the single year 2023 (`src/models/linear.py` leaves it out for the same reason).
- `zone_id` (262 levels) and `borough` are native categorical inputs (`enable_categorical=True`). Their category lists are learned from the training rows of each split and applied to training and prediction rows alike; a value that was not in the training rows becomes missing. This is the only learned preprocessing.
- Rows without an observed target are dropped. Missing inputs stay `NaN` and XGBoost routes them itself, with one exception: the model-specific preprocessing described in the next section.
- Seed 0 and 8 threads everywhere. No early stopping: the number of trees is a searched setting, chosen like the others on the pooled validation metric, with one count for all folds.

## Model-specific preprocessing that departs from the team specification

**What departs.** `docs/features.md` (*Missing data and daylight saving*) leaves every lag that lands on the repeated fall-back hour missing, and has each model handle those values itself: the fold's training median for the linear models, native missing-value handling for trees. This model does not leave them to the native handling. Before the rows are split, `carry_over_gaps` in `src/models/xgb.py` replaces them with the same zone's last observed value. The step belongs to this model only. The shared feature files are unchanged and no other model sees it. It is on in every XGBoost result of this report except the rows marked "native missing values", which are the same runs without it (`--native-missing`, folders ending in `_native_na`).

### Why

1. **The source data cannot tell the two repeated hours apart.** When daylight saving time ends, the local hour 01:00–02:00 happens twice. The trip records carry local timestamps, which cannot be assigned to one of the two UTC hours, so v1 leaves both without a count in every zone: 05:00 and 06:00 UTC on 5 November 2023 and on 3 November 2024. Those rows have no target and are never trained on or scored.
2. **Every input that looks back at those hours is then missing in all 262 zones at once**: `y_lag_1` in the next hour, `y_lag_24` a day later, `y_lag_168` a week later, and the drop-off, duration, borough, city and neighbour lags with them (14 of the 38 inputs at one hour or another).
3. **The training rows of the validation folds do not contain that pattern.** Every fold trains on months before November. In the training rows of fold 5 (January–October 2023), 13 of these 14 inputs have no missing value at all (`pickups_native_na/missing_branches.csv`). The other one is the trip-duration lag, which is also missing wherever a single zone had no arrivals, in training as in validation; XGBoost handles that case in both variants.
4. **So the side a missing lag is sent to was not learned from data.** A split on a column that is never missing in training still has to send missing values somewhere. In the untuned fold-5 model all 2,685 splits on those inputs send them to the upper side, as if the lag had been larger than every split point. With the library defaults the forecast for 02:00 EST on 5 November then averages 366 pickups per zone against 76 observed.
5. **The error is concentrated in fold 5.** Folds 1–4 are identical with and without the step. With the locked settings and native missing values, that single hour, 262 of the 961,802 validation rows, holds 4.3% of the pooled squared error; with the step it holds 0.5%.

### What is done

For each numeric input, a value that is missing in every zone at an hour is replaced by the same zone's value of that input at the latest earlier hour at which the input is not missing in every zone. The two difference columns (`y_momentum`, `y_ratio_1_24`) are then recomputed from the filled values. A value that is missing in only some zones stays missing. No value that was present is changed, and `actual` and `y` are never filled. Nothing is estimated from data, so there is nothing to fit per fold; the step is applied to the whole table, to training and prediction rows alike.

**It uses nothing from after the forecast cutoff.** A filled value is a copy of the same zone's own input from an earlier row, and that row's inputs were already known at its own, earlier cutoff. Every filled pickup lag carries the zone's count of 04:00 UTC on the day of the change, the last hour before the two repeated ones; at 02:00 EST the newest count the model can use is therefore three hours old. This was checked in two ways.

- `tests/test_xgb.py`, four tests on a small table. The values up to any hour stay the same when every later row is removed, and when every later row is replaced by other values, missing or not. Each filled value equals the same zone's value at an earlier hour, against a loop-based restatement of the rule and with counts that name their own hour. Changing other zones' values or the row order changes nothing.
- `python -m src.models.xgb_extras carry-over`, on the real table. It works out, separately from `carry_over_gaps`, which earlier row each filled value has to come from and which count each filled pickup lag has to carry, and stops at the first mismatch. It passes. `carry_over_hours.csv` lists every changed hour with its inputs, the latest row read (1 to 2 hours earlier) and the count read.

### Rows affected

The step changes 16 hours of the table, eight around each clock change: the seven scored hours whose 1, 2, 3, 24 or 168-hour lag lands on a repeated hour, and the second repeated hour itself. 4,787,264 of the 4,791,456 rows are untouched.

| Rows                                                                                             |   Hours |   Rows with a filled input |    Out of |   Share |
|:-------------------------------------------------------------------------------------------------|--------:|---------------------------:|----------:|--------:|
| Whole table, December 2022 to December 2024                                                      |      16 |                      4,192 | 4,791,456 |   0.09% |
| of which rows with a count (the others are the second repeated hour, never trained on or scored) |      14 |                      3,668 |           |         |
| Validation rows, folds 1–4                                                                       |       0 |                          0 |           |         |
| Validation rows, fold 5 (November 2023)                                                          |       7 |                      1,834 |   188,378 |   0.97% |
| Validation rows, five folds pooled                                                               |       7 |                      1,834 |   961,802 |   0.19% |
| Training rows of any validation fold (all end before November 2023)                              |       0 |                          0 |           |         |
| Training rows of the 2024 refit (all of 2023)                                                    |       7 |                      1,834 | 2,294,596 |   0.08% |
| 2024 test rows                                                                                   |       7 |                      1,834 | 2,300,884 |   0.08% |

### Sensitivity to this choice

| Combined pickups, RMSE                                  |   Fold 1 |   Fold 2 |   Fold 3 |   Fold 4 |   Fold 5 |   Five folds pooled |   2024 test |
|:--------------------------------------------------------|---------:|---------:|---------:|---------:|---------:|--------------------:|------------:|
| XGBoost, locked settings, with the carry-over (primary) |   23.715 |   20.493 |   26.106 |   22.498 |   25.436 |              23.708 |      24.096 |
| XGBoost, locked settings, native missing values         |   23.715 |   20.493 |   26.106 |   22.498 |   27.573 |              24.171 |      24.100 |
| Native minus carry-over                                 |   +0.000 |   +0.000 |   +0.000 |   +0.000 |   +2.137 |              +0.463 |      +0.004 |
| Lasso (alpha 1e-4), for reference                       |   31.593 |   26.371 |   35.212 |   32.567 |   36.464 |              32.585 |      33.745 |

- **Selection.** The locked settings were chosen on the five-fold validation metric computed with the carry-over, and written to `pickups/locked_config.json` on 8 December 2026 at 04:12 New York time, before any 2024 prediction existed.
- **Disclosure only.** The same file declares the native-missing run as the one ablation to be scored on 2024. Its 2024 result is shown here so the effect of the choice is visible; it was not used to select settings, inputs or the primary variant.
- **The comparison with Lasso does not depend on the choice.** XGBoost is far ahead under both treatments: 27.2% lower RMSE in validation with the carry-over and 25.8% with native missing values; on 2024, 28.6% with either.
- **The untuned model shows the same pattern**: 26.719 in validation with the carry-over and 27.280 without, again from fold 5 alone.

**Why 2024 hardly moves.** The model refitted on all of 2023 has one such night among its training rows (5 November 2023), which no validation fold has. On the seven scored hours whose lags fall on the repeated hour (1,834 rows each year):

| RMSE on those seven hours | Native missing values | With carry-over |
|:--|--:|--:|
| Validation, November 2023 (no such night in the training rows) | 117.4 | 46.3 |
| 2024 test, November 2024 (one such night in the training rows) | 37.5 | 40.1 |

At 02:00 EST the RMSE over the 262 zones is 302.2 with native missing values and 105.5 with the carry-over on 5 November 2023, against 68.4 and 82.0 on 3 November 2024 (`cv_dst_tuned.csv` and `test_dst.csv` in each folder). The carry-over does not make that hour easy in either year. It matters where the training rows contain no clock-change night: in fold 5, and so in the five-fold numbers behind the choice of settings. It made no practical difference to the 2024 result. All of this rests on one clock-change night per year.

## Tuning

**Metric.** Pickup-count RMSE pooled over all eligible validation rows, `sqrt(sum of squared errors / rows)`, from the same `max(expm1(pred), 0)` predictions the evaluator uses. `xgb cv` stops if this number differs from the evaluator's `pooled / all / model` RMSE.

**Trees.** Each candidate is fitted once per fold with its largest tree count. The error at every smaller count comes from the same fit, because the first k trees of a model are exactly the model stopped after k rounds (tested). The number of trees is then chosen like any other setting: one count for all folds, by the pooled metric.

**Stages.** Seed 0, 8 threads and the same rows for every candidate within a stage. Stages 1 and 2 screen on folds 1–3 (578,496 rows, validation months July–September 2023); stage 3 runs the finalists and the controls on all five folds. All 30 candidates are in `pickups/tuning_screen.csv`, the five-fold ones in `pickups/tuning_best.csv`, and the error at every tree count in `pickups/tuning_curves.csv`.

| Stage | Rows | Candidates | What changes |
|:--|:--|--:|:--|
| 0. Untuned | five folds | 1 | library defaults, 100 trees: 26.719 |
| 1. One setting at a time | folds 1–3 | 22 | each setting moved away from a control (table below) |
| 2. Stronger and combined | folds 1–3 | 9 (7 new) | larger L2 penalty and minimum child weight, both together, other depths |
| 3. Finalists and controls | five folds | 5 (1 new) | lower learning rate with more trees, next to the controls |

A stage that refits an earlier candidate with more trees replaces its earlier rows. Fit times are stored in `pickups/tuning_runs.csv` but were partly recorded while other jobs were running, so they are not used as cost figures; the cost measurements are in the training-size section.

### What each setting does, and what it did here

Stage 1 moves one setting at a time. Learning rate and depth move around the library defaults. The leaf-level settings move around a depth-10 tree, whose leaves are small enough for them to act; the two that helped most are repeated on the default depth-6 tree. Each cell is `value → RMSE on folds 1–3 (trees at the lowest error)`; the control is in bold; † marks a run whose lowest error is at the last tree count fitted.

| Setting | Other settings | Values tried |
|:--|:--|:--|
| `learning_rate` | defaults | 0.1 → 23.90 (2,000) · **0.3 → 24.60 (800)** · 1 → 28.64 (75) |
| `max_depth` | defaults | 2 → 26.34 (1,500)† · 4 → 24.71 (1,000)† · **6 → 24.60 (800)** · 8 → 24.72 (300) · 10 → 24.89 (100) · 12 → 25.27 (75) |
| `min_child_weight` | depth 10 | **1 → 24.89 (100)** · 10 → 24.88 (200) · 100 → 24.66 (200) · 1,000 → 24.36 (300)† |
| `min_child_weight` | defaults (depth 6) | **1 → 24.60 (800)** · 1,000 → 23.98 (1,500) |
| `reg_lambda` | depth 10 | 0 → 25.25 (150) · **1 → 24.89 (100)** · 10 → 24.80 (150) · 100 → 24.28 (300)† |
| `reg_lambda` | defaults (depth 6) | **1 → 24.60 (800)** · 100 → 23.97 (1,250) · 1,000 → 23.76 (1,250) · 10,000 → 23.51 (4,000)† · 100,000 → 23.93 (4,000)† |
| `reg_alpha` | depth 10 | **0 → 24.89 (100)** · 10 → 24.66 (300)† · 100 → 26.77 (300)† |
| `subsample` | depth 10 | 0.5 → 25.70 (150) · 0.75 → 25.36 (150) · **1 → 24.89 (100)** |
| `colsample_bytree` | depth 10 | 0.5 → 25.51 (300)† · 0.75 → 25.12 (250) · **1 → 24.89 (100)** |

![Error against number of trees by learning rate](pickups/tuning_trees_by_learning_rate.png)
![Error against number of trees by depth](pickups/tuning_trees_by_depth.png)
![One setting changed at a time](pickups/tuning_effects.png)

The descriptions follow the [XGBoost parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html); the numbers are the measurements above.

- **Learning rate (`learning_rate`, default 0.3).** Every new tree's leaf values are multiplied by the rate before they are added, so a smaller rate takes smaller steps and needs more trees. A rate of 1 is at its best after 75 trees (28.64) and gets worse from there. 0.3 needs about 800 trees for 24.60, and 0.1 reaches 23.90 with 2,000. The lower rate wins once it is given the trees.
- **Depth and number of trees (`max_depth`, default 6; `n_estimators`).** A deeper tree can isolate smaller groups of zone-hours in one round, so it needs fewer rounds and overfits sooner. Depth 12 is at its best after 75 trees (25.27) and depth 10 after 100 (24.89); depth 6 keeps improving to about 800 trees (24.60); depth 4 is still improving at 1,000 (24.71) and depth 2 at 1,500 (26.34). The two settings cannot be chosen separately: at 100 trees depth 10 (24.89) beats depth 6 (26.26), and with enough trees it is the other way round.
- **Minimum child weight (`min_child_weight`, default 1).** A split is made only if both children keep at least this much total Hessian. For squared error every row's Hessian is 1, so it is a minimum number of training rows per leaf. With the defaults, 64% of the leaves of a depth-10 tree hold fewer than 100 training rows, against 20% at depth 6 (`pickups/leaf_sizes.csv`). At depth 10 a minimum of 10 changes nothing (-0.01), 100 helps (-0.23) and 1,000 helps more (-0.54, still improving at 300 trees); at depth 6, 1,000 gives -0.62.
- **L2 and L1 penalties (`reg_lambda`, default 1; `reg_alpha`, default 0).** A leaf with gradient sum G and Hessian sum H (here its number of rows) gets the value −rate · sign(G) · max(|G| − alpha, 0) / (H + lambda); `tests/test_xgb.py` recovers this from a fitted tree. Lambda therefore shrinks small leaves much more than large ones: lambda 1,000 halves the step of a 1,000-row leaf and barely changes a 100,000-row one. At depth 10, lambda 0 is worse than the default (+0.36) and 100 is better (-0.61); at depth 6, 100 gives -0.63, 1,000 gives -0.84 and 10,000 gives -1.09. Alpha subtracts a fixed amount from |G| and gives a leaf the value zero when its gradient sum is smaller. Alpha 10 is better than the control (-0.24, still improving at 300 trees). Alpha 100 is worse (+1.88): it learns much more slowly and is still at 26.77 after 300 trees, falling by 0.07 over the last 50.
- **Row and column subsampling (`subsample`, `colsample_bytree`, default 1).** Each tree is grown on a random fraction of the rows, or of the columns. At depth 10 and rate 0.3 both made the error worse at every level tried: rows 0.75 +0.47 and 0.5 +0.81; columns 0.75 +0.22 and 0.5 +0.62.

Reading (interpretation, not a separate measurement): what helps is learning slowly, above all in small leaves. The model is trained on `log1p(pickups)` but scored in pickups, so a small log-scale error in a busy zone-hour is a large error in pickups, and the busiest zone-hours are few. Lambda and the minimum child weight slow down or forbid the leaves that are estimated from few rows; subsampling only makes each tree noisier.

### Stage 2: stronger and combined settings (folds 1–3, learning rate 0.3)

The first 5 rows were run first; the last 4 followed because the largest penalty tried kept winning.

|   learning rate |   depth |   min child weight |   lambda |   trees fitted |   best trees |   pooled RMSE |   fold 1 |   fold 2 |   fold 3 |
|----------------:|--------:|-------------------:|---------:|---------------:|-------------:|--------------:|---------:|---------:|---------:|
|             0.3 |       6 |                  1 |      100 |          2,000 |        1,250 |        23.968 |    24.42 |    20.79 |    26.43 |
|             0.3 |       6 |                  1 |    1,000 |          2,000 |        1,250 |        23.757 |    24.02 |    20.85 |    26.18 |
|             0.3 |       6 |              1,000 |        1 |          2,000 |        1,500 |        23.979 |    24.37 |    20.92 |    26.41 |
|             0.3 |       6 |              1,000 |      100 |          2,000 |        1,500 |        23.810 |    24.18 |    20.81 |    26.21 |
|             0.3 |       8 |                  1 |      100 |          1,200 |          600 |        24.139 |    24.62 |    21.00 |    26.55 |
|             0.3 |       6 |                  1 |   10,000 |          4,000 |       4,000† |        23.508 |    23.70 |    20.59 |    26.01 |
|             0.3 |       6 |              1,000 |    1,000 |          2,000 |       2,000† |        23.661 |    24.04 |    20.60 |    26.10 |
|             0.3 |       4 |                  1 |    1,000 |          3,000 |       3,000† |        23.801 |    24.14 |    20.65 |    26.35 |
|             0.3 |       6 |                  1 |  100,000 |          4,000 |       4,000† |        23.929 |    23.82 |    21.05 |    26.68 |

With the learning rate at 0.3, the L2 penalty kept helping as it grew, provided the run got more trees: lambda 100 gives 23.97 at 1,250 trees, 1,000 gives 23.76 at 1,250 and 10,000 gives 23.51 at 4,000. Lambda 100,000 is still falling at the 4,000-tree budget and is behind at that point (23.93), so within the budget the useful range ends below it. The leaf formula says why the two belong together: a leaf with H rows moves by H / (H + lambda) of its Newton step, so a large lambda is a learning rate that is small for small leaves and close to the nominal rate for large ones.

A minimum child weight of 1,000 adds a little on top of the penalty (-0.16 with lambda 100, -0.10 with lambda 1,000, the latter still improving at 2,000 trees). With the penalty on, depth 8 is worse than depth 6 (+0.17 at lambda 100). Depth 4 is +0.04 at lambda 1,000 after 3,000 trees and still improving slowly (-0.03 over its last 500 trees), so depths 4 and 6 are not separated; depth 4 needs more than twice the trees for the same error.

### Stage 3: finalists and controls (five folds)

|   learning rate |   depth |   min child weight |   lambda |   trees fitted |   best trees |   pooled RMSE |   fold 1 |   fold 2 |   fold 3 |   fold 4 |   fold 5 |
|----------------:|--------:|-------------------:|---------:|---------------:|-------------:|--------------:|---------:|---------:|---------:|---------:|---------:|
|             0.3 |       6 |                  1 |        1 |          1,500 |        1,000 |        24.644 |    25.28 |    21.16 |    27.21 |    23.21 |    26.04 |
|             0.1 |       6 |                  1 |        1 |          2,400 |       2,400† |        24.042 |    24.37 |    20.51 |    26.56 |    22.56 |    25.86 |
|             0.3 |       6 |                  1 |    1,000 |          2,000 |       2,000† |        23.981 |    24.10 |    20.86 |    26.11 |    22.76 |    25.81 |
|             0.3 |       6 |                  1 |   10,000 |          4,000 |       4,000† |        23.858 |    23.70 |    20.59 |    26.01 |    22.89 |    25.82 |
|             0.1 |       6 |                  1 |    1,000 |          4,000 |       4,000† |        23.708 |    23.71 |    20.49 |    26.11 |    22.50 |    25.44 |

Stage 3 crosses the two ways of learning slowly on all five folds. Lowering the rate alone (24.042) and raising the penalty alone (23.981) each take about 0.6 off the default structure (24.644); together they take 0.94 off (23.708). The larger penalty at rate 0.3 was marginally ahead on folds 1–3 (23.51 against 23.52) and is behind on all five (23.858 against 23.708); folds 4 and 5 decided it, which is why the finalists are compared on all five folds.

**Locked:** learning rate 0.1, depth 6, lambda 1,000, 4,000 trees, every other setting at its default; five-fold pooled RMSE 23.708. Its error was still falling at the budget (-0.039 over the last 500 trees), so more trees would probably lower it a little further; the budget of 4,000 trees was fixed for cost before stage 3. Not tried: more trees, other penalties at rate 0.1, a minimum child weight on top of the locked settings (worth -0.10 at rate 0.3 on folds 1–3), and subsampling at the lower rate.

## Combined pickups against the other models

Same feature version (v1), folds and rows for every model; the linear models and the historical mean are the team's published numbers in `reports/linear/pickups/` as of commit `6e3075a` (8 December 2026).

| Model                                            |   Pooled RMSE |   vs Lasso |    MAE |   log RMSE |   MASE | RMSE by fold 1–5                      |
|:-------------------------------------------------|--------------:|-----------:|-------:|-----------:|-------:|:--------------------------------------|
| Historical mean                                  |        39.352 |     +20.8% | 17.478 |     0.2850 |  0.916 | 40.31 / 35.27 / 41.83 / 34.60 / 44.13 |
| Linear regression                                |        33.173 |      +1.8% | 14.423 |     0.2570 |  0.756 | 32.44 / 27.74 / 35.25 / 33.09 / 36.82 |
| Lasso (alpha 1e-4)                               |        32.585 |      +0.0% | 14.480 |     0.2589 |  0.759 | 31.59 / 26.37 / 35.21 / 32.57 / 36.46 |
| XGBoost, library defaults, native missing values |        27.280 |     -16.3% | 12.919 |     0.2382 |  0.677 | 26.43 / 22.41 / 29.56 / 25.40 / 31.85 |
| XGBoost, library defaults                        |        26.719 |     -18.0% | 12.849 |     0.2349 |  0.674 | 26.43 / 22.41 / 29.56 / 25.40 / 29.32 |
| XGBoost, tuned, native missing values            |        24.171 |     -25.8% | 11.663 |     0.2305 |  0.611 | 23.71 / 20.49 / 26.11 / 22.50 / 27.57 |
| XGBoost, tuned (locked)                          |        23.708 |     -27.2% | 11.602 |     0.2266 |  0.608 | 23.71 / 20.49 / 26.11 / 22.50 / 25.44 |

The weekly seasonal-naive forecast (same zone, 168 hours earlier) exists for 961,278 of the validation rows (524 have no count a week earlier). On those rows it has RMSE 48.430 and MAE 21.137, against 23.700 and 11.599 for the locked model. MASE divides MAE by the weekly-naive MAE on each fold's training rows.

### 2024 test

Refit on January–December 2023 with the locked settings (2,294,596 rows, 424 s), predicted January–December 2024 once and labelled `test`.

| Model                                 |   RMSE |   vs Lasso |    MAE |   log RMSE |   log MAE |   MASE |
|:--------------------------------------|-------:|-----------:|-------:|-----------:|----------:|-------:|
| Historical mean                       | 39.931 |     +18.3% | 18.049 |     0.2853 |           |  0.875 |
| Linear regression                     | 34.128 |      +1.1% | 14.890 |     0.2540 |    0.1729 |  0.721 |
| Lasso (alpha 1e-4)                    | 33.745 |      +0.0% | 15.019 |     0.2560 |    0.1742 |  0.728 |
| XGBoost, tuned, native missing values | 24.100 |     -28.6% | 11.769 |     0.2215 |    0.1480 |  0.570 |
| XGBoost, tuned (locked)               | 24.096 |     -28.6% | 11.760 |     0.2215 |    0.1479 |  0.570 |

On the 2,300,360 rows that have a weekly-naive forecast:

| Model                                            |   RMSE |    MAE |   log RMSE |   log MAE |   MASE |
|:-------------------------------------------------|-------:|-------:|-----------:|----------:|-------:|
| Linear regression                                | 34.050 | 14.880 |     0.2539 |    0.1728 |  0.721 |
| Lasso (alpha 1e-4)                               | 33.659 | 15.008 |     0.2560 |    0.1741 |  0.727 |
| XGBoost, tuned, native missing values            | 24.094 | 11.767 |     0.2215 |    0.1480 |  0.570 |
| XGBoost, tuned (locked)                          | 24.092 | 11.757 |     0.2215 |    0.1479 |  0.570 |
| Weekly seasonal naive (same zone, 168 h earlier) | 49.233 | 21.688 |     0.3538 |    0.2307 |  1.051 |

The locked model fold by fold, in the evaluator's numbers (`pickups/cv_eval_tuned.csv`, `pickups/test_metrics.json`):

| Rows             |         n |   RMSE |    MAE |   log RMSE |   log MAE |   MASE |
|:-----------------|----------:|-------:|-------:|-----------:|----------:|-------:|
| Fold 1           |   194,928 | 23.715 | 11.700 |     0.2308 |    0.1553 |  0.618 |
| Fold 2           |   194,928 | 20.493 | 10.289 |     0.2199 |    0.1466 |  0.535 |
| Fold 3           |   188,640 | 26.106 | 12.687 |     0.2302 |    0.1552 |  0.680 |
| Fold 4           |   194,928 | 22.498 | 11.203 |     0.2199 |    0.1459 |  0.578 |
| Fold 5           |   188,378 | 25.436 | 12.184 |     0.2323 |    0.1558 |  0.633 |
| Folds 1–5 pooled |   961,802 | 23.708 | 11.602 |     0.2266 |    0.1517 |  0.608 |
| 2024 test        | 2,300,884 | 24.096 | 11.760 |     0.2215 |    0.1479 |  0.570 |

On 2024 the locked model has RMSE 24.096, 28.6% below Lasso (33.745) and 39.7% below the historical mean (39.931). MAE is 11.760 against Lasso's 15.019, and MASE 0.570 against 0.728. The gap to Lasso is 27.2% in validation and 28.6% on 2024.

The test RMSE is 1.6% above the validation RMSE (23.708); Lasso's is 3.6% above its own. 2024 has more pickups per zone-hour than the validation months (122.2 against 116.8), so the two RMSE levels are not on the same footing; log RMSE (0.2215 against 0.2266) and MASE (0.570 against 0.608) are both lower on 2024 than in validation.

With native missing values (the declared ablation) the 2024 RMSE is 24.100 (+0.004); the hours around the clock change are compared in *Model-specific preprocessing that departs from the team specification*. Largest shares of total gain in the refitted model: `y_lag_168` 81%, `y_lag_1` 13%, `y_lag_24` 3%, `zone_id` 1% (`pickups/test_feature_gain.csv`).

The evaluator's breakdowns of the 2024 rows follow (`pickups/test_metrics.json`; collected in `pickups/test_breakdown.csv`), with the published Lasso breakdowns of the same rows from `reports/linear/pickups/`. MASE in these tables divides by the same number as the overall figure (the weekly-naive MAE over the 2023 training pairs, 20.64 pickups), so it puts the groups on one scale; it is not a comparison with the naive forecast inside a group.

By borough:

| Borough       |    Rows |   Mean pickups |   XGBoost RMSE |   Lasso RMSE |   Change |   XGBoost MAE |   XGBoost MASE |
|:--------------|--------:|---------------:|---------------:|-------------:|---------:|--------------:|---------------:|
| Bronx         | 377,626 |           78.7 |          12.34 |        15.03 |   -17.9% |          8.10 |          0.393 |
| Brooklyn      | 535,702 |          119.2 |          20.88 |        27.76 |   -24.8% |         11.69 |          0.566 |
| Manhattan     | 605,958 |          214.3 |          31.57 |        45.53 |   -30.7% |         18.17 |          0.880 |
| Queens        | 605,958 |           89.4 |          26.84 |        37.67 |   -28.8% |         10.10 |          0.489 |
| Staten Island | 175,640 |           20.1 |           5.07 |         5.78 |   -12.3% |          3.48 |          0.168 |

By demand level and busy periods. The evaluator defines both from the 2023 training counts: a row's band is set by its observed count against their 1/3 and 2/3 quantiles, and a busy zone-hour is one whose observed count is at or above their 95th percentile.

| Demand level   |    Rows |   Mean pickups |   XGBoost RMSE |   Lasso RMSE |   Change |   XGBoost MAE |   XGBoost MASE |
|:---------------|--------:|---------------:|---------------:|-------------:|---------:|--------------:|---------------:|
| low            | 748,879 |           14.8 |           4.67 |         5.69 |   -17.9% |          3.14 |          0.152 |
| medium         | 750,128 |           70.6 |          11.01 |        13.38 |   -17.8% |          8.29 |          0.402 |
| high           | 801,877 |          270.6 |          39.14 |        55.40 |   -29.3% |         23.06 |          1.117 |

| Period   |      Rows |   Mean pickups |   XGBoost RMSE |   Lasso RMSE |   Change |   XGBoost MAE |   XGBoost MASE |
|:---------|----------:|---------------:|---------------:|-------------:|---------:|--------------:|---------------:|
| typical  | 2,182,312 |           94.6 |          15.72 |        19.58 |   -19.7% |          9.50 |          0.461 |
| busy     |   118,572 |          628.5 |          81.95 |       122.65 |   -33.2% |         53.27 |          2.581 |

By New York local hour:

![2024 test error by local hour](pickups/test_local_hour.png)

One day in three zones (161 Midtown Center, 132 JFK Airport, 79 East Village; the same day and zones as the linear models' figures, fixed in the code before the test). It is drawn from the saved predictions with the shared `evaluate.plot_day`; each legend gives the RMSE of the model and of the count one week earlier over that day in that zone.

![14 March 2024 in three zones](pickups/test_day.png)

XGBoost has the lower RMSE in every borough, demand band, period and local hour. Against Lasso the change in RMSE runs from -30.7% (Manhattan) to -12.3% (Staten Island) by borough, from -29.3% (high) to -17.8% (medium) by demand band and from -42.0% (02:00) to -12.8% (11:00) by local hour. Unusually busy periods stay the hardest rows: RMSE 82.0 there against 15.7 on typical ones (Lasso 122.6 and 19.6). The high-demand band holds 35% of the rows and 92% of the squared error, so the pooled RMSE is mostly a statement about high-demand zone-hours.

## Does the other service's history help?

Yellow taxi and high-volume ride-hail, each with its own history only and with the other service's four lag columns (`other_*`) added. The four runs share the rows, folds, weather and calendar inputs and the locked settings, trees and seed; `dropoffs_*` and `duration_*` are left out of both because v1 cannot attribute them to one service. The columns match `reports/linear/cross_service.csv`, whose rows are repeated here.

| Target                        | Model               | Setting      |   RMSE own only |   RMSE with other |   Change |   Change % |
|:------------------------------|:--------------------|:-------------|----------------:|------------------:|---------:|-----------:|
| Yellow taxi                   | Linear regression ‡ | linear       |         572.844 |           466.983 | -105.861 |    -18.48% |
| Yellow taxi                   | Lasso               | lasso_1e-06  |          12.812 |            12.636 |   -0.176 |     -1.37% |
| High-volume ride-hail (FHVHV) | Linear regression   | linear       |          26.898 |            26.467 |   -0.430 |     -1.60% |
| High-volume ride-hail (FHVHV) | Lasso               | lasso_0.0001 |          26.434 |            26.010 |   -0.424 |     -1.60% |
| Yellow taxi                   | XGBoost             | tuned        |           8.950 |             8.852 |   -0.099 |     -1.10% |
| High-volume ride-hail (FHVHV) | XGBoost             | tuned        |          20.205 |            20.156 |   -0.048 |     -0.24% |

Own-only runs use 34 inputs and the runs with the other service 38; each pair is scored on the same 961,802 rows.

- **Yellow taxi.** Adding ride-hail history lowers the pooled RMSE from 8.950 to 8.852 (-0.099, -1.10%) and MAE from 2.407 to 2.404. By fold the RMSE change is -0.02 / +0.01 / -0.30 / -0.13 / +0.06: lower in 3 of 5 folds, and the largest single change is an improvement (-0.30 in fold 3).
- **Ride-hail.** Adding yellow-taxi history lowers the pooled RMSE from 20.205 to 20.156 (-0.048, -0.24%) and MAE from 10.479 to 10.456. By fold the RMSE change is -0.21 / -0.09 / +0.36 / -0.02 / -0.32: lower in 4 of 5 folds, and the largest single change is a deterioration (+0.36 in fold 3).

For both services the fold-level changes have both signs and the largest is bigger than the pooled change, so these runs show no consistent gain from the other service's history: a small pooled improvement for yellow taxi (-1.10%) and practically none for ride-hail (-0.24%). Lasso's pooled changes with the same four columns are -1.37% (yellow) and -1.60% (ride-hail); `reports/linear/cross_service.csv` has no per-fold figures to compare. The model matters far more than the four columns: XGBoost on own history alone (8.950 and 20.205) is below Lasso with the other service (12.636 and 26.010). The locked settings use every row and column in every tree, so a fit has no random part and other seeds would give the same numbers.

‡ `reports/linear/cross_service.md` flags this row as invalid (fold 5 failed on the hour after the clock change; rerun pending).

## Training size and cost

Windows of 1, 3, 6 and 10 months ending 31 October 2023, validated on November 2023 (188,378 rows), the same windows as `reports/linear/pickups/learning_curve.csv`. Locked settings, 8 threads, each window fitted 2 times in a fresh process; the repeats gave identical predictions.

|   Training months |   Training rows |   RMSE |    MAE |   Fit s, median (range) |   Predict s |   Peak while fitting (MB) |   Added by the fit (MB) |   Whole run peak (MB) |
|------------------:|----------------:|-------:|-------:|------------------------:|------------:|--------------------------:|------------------------:|----------------------:|
|                 1 |         194,928 | 33.889 | 15.075 |              31 (30–31) |         3.0 |                     2,262 |                      61 |                 2,902 |
|                 3 |         578,496 | 28.400 | 13.225 |             93 (82–104) |         3.1 |                     2,374 |                     328 |                 2,694 |
|                 6 |       1,156,992 | 27.337 | 12.768 |           156 (152–161) |         2.8 |                     2,793 |                     697 |                 2,951 |
|                10 |       1,911,290 | 25.436 | 12.184 |           272 (260–284) |         2.7 |                     3,288 |                   1,100 |                 3,354 |

![Accuracy, time and memory against training size](pickups/learning_curve.png)

**Accuracy.** 1 month 33.89, 3 months 28.40, 6 months 27.34, 10 months 25.44: RMSE falls by 24.9% from one month to ten, and the last step (six to ten months) still gives -1.90. Lasso on the same windows goes from 38.84 to 36.46 (-6.1%); with one month XGBoost is already ahead of Lasso with ten (33.89 against 36.46). The ten-month window is fold 5 and reproduces its RMSE.

**Cost.** Training rows grow 9.8-fold from one month to ten and the median fit time 8.9-fold (31 s to 272 s for 4,000 trees), so time is close to proportional to rows; the two repeats of a window differ by up to 27%. Fit time includes the categorical encoding. Predicting the 188,378 validation rows takes 2.7–3.1 s whatever the training size, because the model always has 4,000 trees. The memory added by the fit grows from 61 MB to 1,100 MB, about 0.61 MB per 1,000 training rows. The refit on all of 2023 for the test (2,294,596 rows) took 424 s, against 327 s if time were exactly proportional to the ten-month window; that is a single run, timed outside this experiment (`pickups/test_run.csv`).

**How memory was measured.** Resident set size of the fitting process, sampled every 20 ms with `psutil`, in MB (2^20 bytes). It includes XGBoost's native memory (the quantised feature matrix and the histograms). Each run loads the whole feature table and cuts it down to the window's rows before fitting; 2,047–2,201 MB are still resident when the fit starts, whatever the window. *Peak while fitting* is the highest resident size during the fit, *added by the fit* is its rise above the level at the start of the fit (an underestimate if the system releases or compresses memory meanwhile), and *whole run peak* is the operating system's peak for the process (`ru_maxrss`), loading included. `reports/linear/pickups/learning_curve.csv` reports `tracemalloc` peaks instead, which count Python and NumPy allocations only, and its machine is not recorded, so its memory and time columns are **not comparable** with these; the row counts and RMSE are. Hardware and versions: Apple M1 Pro, 16 GB, macOS-26.1-x86_64-i386-64bit; Python 3.11.18, xgboost 3.4.2, pandas 3.1.2, numpy 2.4.6. Python is an x86-64 build running under Rosetta 2, so every time in this report is slower than a native build would give; times are comparable with each other, not with other machines.

## Sensitivity analysis: without the weather inputs (validation only)

This is a sensitivity analysis on the validation folds. It was run after the settings and the input list were locked, it did not change them, and it was **not run on 2024**. The other sensitivity analysis of this report, native missing values on the repeated hour, is in *Model-specific preprocessing that departs from the team specification*.

`wx_*` is one hourly series for Central Park from the Open-Meteo archive, so every zone has the same weather values in a given hour. The archive is a reanalysis computed after the fact, so it is not exactly what was known at the forecast cutoff (see `docs/features.md`). With the locked settings on the same validation rows:

| Variant           |   Inputs |   Pooled RMSE |   Change |   Change % | RMSE by fold 1–5                      |
|:------------------|---------:|--------------:|---------:|-----------:|:--------------------------------------|
| locked            |       38 |        23.708 |   +0.000 |     +0.00% | 23.71 / 20.49 / 26.11 / 22.50 / 25.44 |
| no weather (wx_*) |       28 |        23.349 |   -0.359 |     -1.51% | 23.52 / 20.34 / 25.34 / 22.27 / 25.04 |

Removing the 10 weather inputs lowers the pooled RMSE by 0.359 (-1.51%), and the error is lower without them in all five folds (-0.20 / -0.15 / -0.77 / -0.23 / -0.40). In validation the weather inputs did not help this model; they made it slightly worse. Why was not investigated.

The locked model keeps them: this run was made after the settings and the input list were locked, and the main results use the team's v1 features as they are. In the model refitted on 2023 the weather inputs hold 0.1% of the total gain (`pickups/test_feature_gain.csv`). The lead over Lasso does not rest on them: without weather XGBoost is at 23.349, against 32.585 for Lasso, which uses the weather inputs.

## Notes for the team

**Suggestion: handle the repeated fall-back hour once, in the shared feature builder.** `docs/features.md` leaves the lags and rolling means that land on that hour missing and has every model deal with them on its own, and two models have already been hurt on the hours after it in November 2023: the yellow-taxi linear regression failed in fold 5, where the imputed values met two collinear columns (`reports/linear/cross_service.md`), and with native missing values XGBoost has 4.3% of its pooled validation squared error on one hour that holds 0.03% of the rows. I suggest that `src/features/build_features.py` fill these values for every model in a new feature version, with the same zone's last observed value as `carry_over_gaps` does here, and add a flag column that marks the filled rows (4,192 of 4,791,456 in the combined-pickups table, 3,668 of them with a count). All models would then be trained and compared on identical inputs, and this model's own step, the one departure from the team specification in this report, could be removed.

## Limits

- **Search budget.** 30 settings, at most 4,000 trees. The locked model was still improving at its last tree, and the directions listed at the end of the tuning section were not tried. The locked settings use every row and column in each tree, so there is no seed-to-seed variation to average over.
- **One training year.** Every fold trains on part of 2023 and the test model on all of it. `month` is left out for that reason; the `--with-month` variant was not run.
- **The repeated hour** is handled by a model-specific carry-over, which departs from the team specification; the native variant is reported next to it throughout. The validation numbers depend on that choice (fold 5 only), the 2024 result does not.
- **Weather** is a reanalysis, not a forecast, and in validation the model was slightly better without it (sensitivity analysis above); the locked input list keeps it.
- **Cost figures** come from an x86-64 Python under Rosetta 2 on one laptop that was not otherwise idle: a macOS indexing service was using about one core when checked shortly before the final test, and the earlier runs were not checked. Memory is resident set size and is not comparable with the linear models' `tracemalloc` figures.
- **2024** was predicted once with the locked model and once with the declared native-missing ablation; nothing was changed afterwards. When the team changed the scoring path and the layout of the final report, the saved predictions were scored a second time, with the same numbers (see *Data*, Scoring).

## Reproduce

Run from the repository root (Python 3.11; versions and hardware are stored in every `settings_*.json`).

```sh
python -m pip install -r requirements.txt

# data: team pipeline (README.md, docs/features.md)
python src/data/download_tlc.py --include-boundaries --skip-november-2022 --delay 3
python src/data/prepare_tlc.py build-hourly --skip-november-2022
cp data/raw/tlc/taxi_zone_lookup.csv data/processed/taxi_zone_lookup.csv
unzip -o data/raw/tlc/taxi_zones.zip -d data/raw/tlc/taxi_zones
python src/data/download_weather.py
python -m src.features.build_features

python -m pytest tests -q                                  # unit tests
python src/models/xgb_data_check.py --theirs <folder>      # compare data/processed with a second copy of the files
python -m src.models.xgb_extras reference-check            # reproduce the committed reference numbers
python -m src.models.xgb smoke                             # quick check on one fold, writes nothing
python -m src.models.xgb_extras carry-over                 # hours changed by the carry-over
python -m src.models.xgb cv                                # five folds, library defaults
python -m src.models.xgb cv --native-missing               # the same without the carry-over
python -m src.models.xgb_extras leaf-sizes                 # rows per leaf; where missing values are sent

# search (stages 1-3), then lock
python -m src.models.xgb_tune run --grid sweep --folds 1,2,3
python -m src.models.xgb_tune run --grid combine --folds 1,2,3
python -m src.models.xgb_tune run --grid bracket --folds 1,2,3
python -m src.models.xgb_tune run --grid final             # five folds
python -m src.models.xgb_tune summary                      # tuning tables and figures
python -m src.models.xgb_tune lock --candidate lr0.1_d6_mcw1_ss1_cs1_a0_l1000 --trees 4000

# experiments with the locked settings
python -m src.models.xgb cv --config reports/xgboost/pickups/locked_config.json
python -m src.models.xgb cv --config reports/xgboost/pickups/locked_config.json --native-missing
python -m src.models.xgb cv --config reports/xgboost/pickups/locked_config.json --no-weather
python -m src.models.xgb_extras cross-service              # yellow / ride-hail, four runs
python -m src.models.xgb_extras learning-curve --repeats 2   # training size and cost
python -m src.models.xgb_extras sensitivity

# final evaluation (once)
python -m src.models.xgb final-test                        # refit on 2023, score 2024
python -m src.models.xgb final-test --native-missing       # the declared ablation
python -m src.models.xgb_extras compare                    # comparison tables and the local-hour figure
python -m src.models.xgb_extras rescore --with-test        # saved predictions scored again, nothing refitted
```

`lock` refuses to run once a 2024 score exists, and `final-test` refuses a feature list other than the locked one and a missing-value handling that is neither the locked one nor the ablation declared in the lock. Prediction files (`*.parquet`) and the data files are not committed. `final-test` writes its scores and breakdowns to `test_metrics.json`; the files stored here were written by `rescore --with-test` from the predictions of the original run.

## Files

- `pickups/locked_config.json`: locked settings and feature list. `pickups/settings_*.json`: settings, features, split checks, versions and hardware of each run.
- `pickups/cv_scores.csv` (one row per model), `cv_eval_<model>.csv` (the evaluator's table), `cv_{borough,local_hour,demand,busy}_<model>.csv`, `cv_dst_<model>.csv` (hours around the clock change), `cv_runs.csv` (rows and times per fold).
- `pickups/tuning_runs.csv` (every fit, every tree count), `tuning_curves.csv`, `tuning_screen.csv`, `tuning_best.csv`, `tuning_effects.csv`, `leaf_sizes.csv`, `tuning_*.png`.
- `pickups/comparison_cv.csv`, `comparison_cv_weekly.csv`, `comparison_test.csv`, `test_breakdown.csv`: the tables against the other models.
- `pickups/test_metrics.json` (2024 scores, the four breakdowns and the per-zone tables, in the team's layout), `test_dst.csv`, `test_run.csv`, `test_feature_gain.csv`, `settings_test.json`, `test_day.png`, `test_local_hour.png`.
- `pickups/learning_curve.csv`, `learning_curve_runs.csv`, `learning_curve.png`, `sensitivity.csv`.
- `pickups_native_na/` (no carry-over; also `missing_branches.csv`) and `pickups_no_wx/` (no weather): the same files for those variants.
- `pickups_yellow/`, `pickups_yellow_no_other/`, `pickups_fhvhv/`, `pickups_fhvhv_no_other/`, `cross_service.csv`, `cross_service.md`, `cross_service_detail.csv`.
- `data_check.csv` (data files against Congge's copies), `reference_check.csv` (refit of the committed reference models), `scorer_check.csv` (saved validation predictions scored again), `carry_over_hours.csv` (hours changed by the carry-over and the rows read).
