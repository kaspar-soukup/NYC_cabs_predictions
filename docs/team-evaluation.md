# Using shared evaluation

Install `requirements.txt`, then run `MPLBACKEND=Agg python -m examples.evaluation_example` from the project root. The example creates an independent fixture and writes a three-zone plot to `/tmp/taxi-evaluation-example.png`. Replace the fixture with the shared data described in the [provisional contract](evaluation-data-contract.md), and replace `DummyRegressor` and the example feature with your model and cutoff-safe features.

From the project root, import the package with `from src import evaluate`.

The loop uses `validation_splits` positional indices and fits a fresh pipeline on each training period. Select both datasets with `rows.iloc[positions]`, then call `prepare_fold(train_rows, validation_rows, fold, history=rows)` once per fold. History includes December 2022 and all earlier rows needed for the 168-hour weekly lookup; training statistics use only the selected training rows.

Pass the prepared folds and corresponding arrays of log predictions to `score_prepared(prepared, predictions, mode="quick")` for tuning, or use `mode="full"` for baseline comparisons and diagnostics. **Compatibility change:** this path checks lengths but assumes complete shared data and predictions in the original split order; it cannot detect dropped or shuffled rows. The existing `score` still accepts prediction tables and checks their keys and coverage. Use `prediction_batch` and `plot_day` for saved predictions and three-zone plots. The `scores` table's `pooled` / `all` / `model` RMSE is the model-selection metric. The `common` rows compare the model and weekly benchmark on identical rows. For the final test use `final_test_split`, refit the pipeline, and use the `test` fold.

Run `python -m examples.benchmark_evaluation` for a reproducible comparison. On a synthetic fixture with 87,600 history rows, 36,680 validation rows, 10 zones and three candidates, preparation plus prediction-batch construction took 0.698 s, legacy full scoring took 1.370 s, and prepared quick scoring took 0.077 s. Both produced the same pooled RMSE. These timings compare full reports with tuning-only scores and will vary by machine.
