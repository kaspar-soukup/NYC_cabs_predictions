# Using shared evaluation

Install `requirements.txt`, then run `MPLBACKEND=Agg python -m examples.evaluation_example` from the project root. The example creates an independent fixture and writes a three-zone plot to `/tmp/taxi-evaluation-example.png`. Replace the fixture with the shared data described in the [provisional contract](evaluation-data-contract.md), and replace `DummyRegressor` and the example feature with your model and cutoff-safe features.

From the project root, import the package with `from src import evaluate`.

The loop uses `validation_splits` positional indices, fits a fresh scikit-learn pipeline on each training period, and copies prediction keys using `prediction_batch`. Concatenate all five batches and pass that same table to `score` and `plot_day`. The `scores` table's `pooled` / `all` / `model` RMSE is the model-selection metric. The `common` rows compare the model and weekly benchmark on identical rows and expose missing benchmark counts. Other named tables contain diagnostics. For the final test use `final_test_split`, refit the pipeline, and label its batch `test`.
