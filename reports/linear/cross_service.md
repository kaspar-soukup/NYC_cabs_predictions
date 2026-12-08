| target                        | model             |   rmse_own_only |   rmse_with_other |   change_rmse |   change_pct | setting_own_only   | setting_with_other   |
|:------------------------------|:------------------|----------------:|------------------:|--------------:|-------------:|:-------------------|:---------------------|
| Yellow taxi                   | Linear regression |         572.844 |           466.983 |      -105.861 |      -18.48  | linear             | linear               |
| Yellow taxi                   | Lasso             |          12.812 |            12.636 |        -0.176 |       -1.374 | lasso_1e-06        | lasso_1e-06          |
| High-volume ride-hail (FHVHV) | Linear regression |          26.898 |            26.467 |        -0.43  |       -1.6   | linear             | linear               |
| High-volume ride-hail (FHVHV) | Lasso             |          26.434 |            26.01  |        -0.424 |       -1.604 | lasso_0.0001       | lasso_0.0001         |

**Known issue, rerun pending:** the yellow-taxi *Linear regression* row is invalid. Fold 5 blew up on the hour after the DST fall-back change (RMSE 1054–1294 on that fold, normal on the other four). The cause is the exactly collinear `y_momentum` / `y_ratio_1_24` columns combined with imputation. `src/models/linear.py` now drops these two columns for linear models; a quick fold-5 check gives 13.06. The Lasso rows and all other rows are unaffected. The linear results will be refreshed with the current code.
