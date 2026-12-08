| target                        | model             |   rmse_own_only |   rmse_with_other |   change_rmse |   change_pct | setting_own_only   | setting_with_other   |
|:------------------------------|:------------------|----------------:|------------------:|--------------:|-------------:|:-------------------|:---------------------|
| Yellow taxi                   | Linear regression |          12.567 |            12.453 |        -0.114 |       -0.906 | linear             | linear               |
| Yellow taxi                   | Lasso             |          12.587 |            12.475 |        -0.112 |       -0.89  | lasso_1e-06        | lasso_1e-06          |
| High-volume ride-hail (FHVHV) | Linear regression |          26.956 |            26.65  |        -0.307 |       -1.137 | linear             | linear               |
| High-volume ride-hail (FHVHV) | Lasso             |          26.442 |            26.181 |        -0.262 |       -0.989 | lasso_0.0001       | lasso_0.0001         |
