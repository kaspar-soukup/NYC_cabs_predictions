# NYC taxi demand forecasting — team plan

Predict next-hour pickups for each NYC taxi zone. The hourly trip data is ready. Start evaluation and features in parallel. The [assignment brief](../instructions/nyc_cars_project.pdf) lists the requirements. [AGENTS.md](../AGENTS.md) has the fold dates, prediction format, and scoring rules.

## 1. Build scoring, plots, and baselines

**Person 2** gives the team two functions that take the same prediction table. Saved prediction files are optional.

Import the package from the project root with `from src import evaluate`.

- `evaluate.prepare_fold(...)` prepares split references once; `evaluate.score_prepared(...)` scores ordered predictions in quick or full mode. It assumes complete shared rows and preserved prediction order. The legacy `evaluate.score(predictions)` checks prediction keys and coverage independently.
- `evaluate.plot_day(predictions, day=..., target=..., fold=..., zones=None, seed=0)` shows one local day in three zone panels. Each chart shows actual pickups, the model, and the last-week benchmark, with shared axes. Its legends show pickup-count RMSE for each prediction line over that zone's available actual/prediction pairs; missing history can make the weekly RMSE unavailable. Select three zones or use a seed for reproducible selection.
- **Historical mean.** For a given zone and hour of the week, use its average training target at that weekday and hour. This is one of the five required models.
- **Last-week benchmark (weekly seasonal naive).** Use the actual pickup count from the same zone 168 elapsed hours earlier. Score it on common rows and show it on the three-zone plot.

Use `evaluate.validation_splits` and `evaluate.final_test_split` for positional splits, and fit all preprocessing inside each training fold. Person 2 can test the functions on a small example while Person 1 builds the shared features; see the [provisional data contract](evaluation-data-contract.md).

## 2. Build the shared features

**Person 1** publishes one versioned feature dataset with the rows to score for each target: combined pickups, yellow taxi, and high-volume ride-hail. Combined pickups also include green taxis.

- Start from `data/processed/tlc_pickups_hourly.parquet`. See the [README](../README.md) for build commands.
- Check the assignment's feature list and document how each feature is calculated, when it is available, and how missing data and daylight saving are handled. Confirm the weather source and the proposed assumption that a 10 a.m. forecast can use completed trip activity through 9:59 a.m.

## 3. Build the remaining four models

Start with the shared combined-demand features from step 2 and follow the fold dates and prediction format in AGENTS.md.

| Owner | Models |
| --- | --- |
| Person 3 | Linear regression and Lasso. Show how changing the Lasso penalty affects error. |
| Person 4 | Random forest |
| Person 5 | XGBoost. Test the settings listed in the assignment brief. |

Each owner runs the folds for their model, calls the shared scoring function, and records the feature version, model settings, seed, and training row count.

## 4. Run the experiments

1. **Combined demand.** Run all five models and the last-week benchmark. Choose settings by pickup-count RMSE across the five validation folds.
2. **Does the other service's data help?** In the proposed study, each owner reruns their feature-based models for yellow taxi and for high-volume ride-hail. For each target, run once with that service's data and again with the other service's past activity added. Keep the settings, rows, folds, weather, and calendar inputs the same. **Person 3 collects the two RMSE scores for each model and target and puts them in one table with the change in RMSE.** Person 2 adds the historical-mean reference for each target. Use drop-offs and trip duration in these runs only where they can be attributed to one service.
3. **Compare training-set sizes.** The brief asks how accuracy, training time, prediction time, and memory use change with the amount of training data. **Person 4** sets the training windows and collects those results from the model owners. Use the same training end date, validation rows, machine, and thread limit.
4. **Final test.** Fix the settings, refit on all of 2023, and score all of 2024. Each owner saves their scores, three-zone figure, and settings for the report.

## 5. Write the report

**Everyone writes their own part of the shared report.** Person 1 covers data and features. Person 2 covers evaluation and the baselines. Persons 3, 4, and 5 write up their models and add their own results and figures. Person 3 also writes up the service comparison, and Person 4 writes up the training-size results.

Vehicle repositioning is optional. If the team takes it on, agree on how much time vehicles need to move before choosing the hour to forecast.
