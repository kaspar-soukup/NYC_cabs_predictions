# NYC taxi demand forecasting

Use the [team project plan](docs/project-plan.md) for tasks, ownership, and experiment scope.

## Evaluation periods

Use New York local dates for split boundaries. Use December 2022 for lag history.

| Fold | Training period | Validation period |
| --- | --- | --- |
| 1 | January–June 2023 | July 2023 |
| 2 | January–July 2023 | August 2023 |
| 3 | January–August 2023 | September 2023 |
| 4 | January–September 2023 | October 2023 |
| 5 | January–October 2023 | November 2023 |

Fit the model and all learned preprocessing on each fold's training period. Use only information available at each forecast cutoff. Lock the feature sets and model settings, refit on January–December 2023, and evaluate on January–December 2024.

Import the evaluation package with `from src import evaluate`. Use `evaluate.validation_splits` and `evaluate.final_test_split` for positional indices. Prepare each fold with `evaluate.prepare_fold` and score model predictions with `evaluate.score_prepared` (quick mode for tuning, full mode for reports). The historical mean is a separate model fitted on the training split. Use `evaluate.plot_day` for one local day across three zones. The provisional shared-row contract is documented in [docs/evaluation-data-contract.md](docs/evaluation-data-contract.md).

For final evaluation, save the aggregate scores and diagnostic tables together in one JSON metrics report; save row-level predictions separately. Keep any cross-validation score tables needed by downstream comparisons.

## Prediction rows

For prepared scoring, pass the selected split datasets and prediction arrays in their original order. When saving predictions or plotting, use a table with `target`, `fold`, `hour_utc`, `zone_id`, and `y_pred_log`. Copy `hour_utc` and `zone_id` from the rows sent to the model's prediction function.

Assign the same `fold` value to every prediction in the current batch. Use the strings `"1"` through `"5"` for the validation periods above and `"test"` for the final 2024 predictions. For example, in the July 2023 fold:

```python
predictions["fold"] = "1"
```

For the prepared scoring path, callers must use the complete shared dataset and preserve the order of split rows and predictions. It checks prediction lengths, but does not independently align keys or verify coverage. Prediction tables remain useful for saved output and plots; the legacy scoring path checks their keys and coverage.

## Error metrics

- **Primary metric for model selection:** pickup-count RMSE pooled across the five validation folds. Compute the square root of the mean squared error across all eligible validation rows. Use the same rows for every model within each comparison.
- Train on `log1p(pickups)`. For count-scale metrics, convert predictions with `expm1`, floor at zero, and keep fractional counts.
- Report RMSE and MAE in pickup counts and on the log scale. For count-scale MASE, divide evaluation MAE by the weekly seasonal-naive MAE on valid training pairs for the same target and split. The seasonal prediction is the same zone's pickup count 168 elapsed hours earlier. Mark MASE unavailable if the denominator is zero or undefined. Also score the weekly baseline on the same evaluation rows.
- Report errors by borough, local hour, demand level, and unusually busy periods. Define demand bands and busy-period thresholds using training data.
