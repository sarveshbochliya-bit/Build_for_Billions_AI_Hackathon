# Risk model comparison (synthetic data)

Target: default if offered the full request (repays_up_to < request). Break-even default chance for an offer: 9.1%. Held-out = a truth family the model never saw. Higher AUC / PR-AUC is better; lower Brier / ECE is better.

## Average over the three held-out families (scale 1.0)

| model | AUC | PR-AUC | Brier | ECE | AUC under scale shift | Brier under scale shift | approval rate at 9.1% | default rate among approved | safe recall |
|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.902 | 0.947 | 0.123 | 0.058 | 0.871 | 0.141 | 0.064 | 0.067 | 0.183 |
| random_forest | 0.897 | 0.944 | 0.125 | 0.060 | 0.866 | 0.141 | 0.058 | 0.038 | 0.169 |
| lightgbm | 0.900 | 0.947 | 0.125 | 0.062 | 0.869 | 0.142 | 0.068 | 0.054 | 0.195 |
| capacity_model(shipped) | 0.901 | 0.947 | 0.124 | 0.063 | 0.872 | 0.139 | 0.045 | 0.048 | 0.129 |

## Each held-out family (scale 1.0)

| held out | model | AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|
| income_capacity | logistic_regression | 0.895 | 0.950 | 0.118 | 0.064 |
| income_capacity | random_forest | 0.892 | 0.949 | 0.121 | 0.071 |
| income_capacity | lightgbm | 0.892 | 0.949 | 0.121 | 0.078 |
| income_capacity | capacity_model(shipped) | 0.901 | 0.953 | 0.115 | 0.065 |
| history_trust | logistic_regression | 0.900 | 0.938 | 0.138 | 0.090 |
| history_trust | random_forest | 0.899 | 0.934 | 0.136 | 0.088 |
| history_trust | lightgbm | 0.902 | 0.940 | 0.137 | 0.087 |
| history_trust | capacity_model(shipped) | 0.895 | 0.936 | 0.143 | 0.095 |
| mixed_noisy | logistic_regression | 0.910 | 0.954 | 0.113 | 0.021 |
| mixed_noisy | random_forest | 0.901 | 0.948 | 0.118 | 0.022 |
| mixed_noisy | lightgbm | 0.904 | 0.952 | 0.117 | 0.019 |
| mixed_noisy | capacity_model(shipped) | 0.908 | 0.953 | 0.114 | 0.029 |

## In-family reference (optimistic: same truth families as training)

| model | AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| logistic_regression | 0.927 | 0.962 | 0.102 | 0.031 |
| random_forest | 0.922 | 0.959 | 0.106 | 0.040 |
| lightgbm | 0.924 | 0.961 | 0.104 | 0.027 |

## Calibration on held-out families (Brier score; lower is better)

Calibrators are fitted on a separate pool from the training families, so they cannot see the held-out family.

| held out | model | uncalibrated | Platt | isotonic | uncalibrated, scale-shifted | isotonic, scale-shifted |
|---|---|---|---|---|---|---|
| income_capacity | logistic_regression | 0.1180 | 0.1176 | 0.1192 | 0.1341 | 0.1345 |
| income_capacity | random_forest | 0.1206 | 0.1204 | 0.1224 | 0.1352 | 0.1369 |
| income_capacity | lightgbm | 0.1211 | 0.1203 | 0.1200 | 0.1363 | 0.1358 |
| history_trust | logistic_regression | 0.1385 | 0.1384 | 0.1377 | 0.1529 | 0.1534 |
| history_trust | random_forest | 0.1362 | 0.1355 | 0.1357 | 0.1507 | 0.1515 |
| history_trust | lightgbm | 0.1366 | 0.1361 | 0.1372 | 0.1530 | 0.1532 |
| mixed_noisy | logistic_regression | 0.1126 | 0.1126 | 0.1134 | 0.1355 | 0.1362 |
| mixed_noisy | random_forest | 0.1185 | 0.1181 | 0.1180 | 0.1362 | 0.1375 |
| mixed_noisy | lightgbm | 0.1167 | 0.1168 | 0.1163 | 0.1366 | 0.1368 |

## Confusion matrix at threshold 0.5 (held-out family, scale 1.0; positive = default)

| held out | model | TN | FP | FN | TP |
|---|---|---|---|---|---|
| income_capacity | logistic_regression | 655 | 216 | 283 | 1846 |
| income_capacity | random_forest | 646 | 225 | 292 | 1837 |
| income_capacity | lightgbm | 678 | 193 | 308 | 1821 |
| income_capacity | capacity_model(shipped) | 660 | 211 | 263 | 1866 |
| history_trust | logistic_regression | 706 | 467 | 117 | 1710 |
| history_trust | random_forest | 687 | 486 | 115 | 1712 |
| history_trust | lightgbm | 709 | 464 | 136 | 1691 |
| history_trust | capacity_model(shipped) | 685 | 488 | 122 | 1705 |
| mixed_noisy | logistic_regression | 725 | 265 | 215 | 1795 |
| mixed_noisy | random_forest | 693 | 297 | 204 | 1806 |
| mixed_noisy | lightgbm | 728 | 262 | 232 | 1778 |
| mixed_noisy | capacity_model(shipped) | 712 | 278 | 192 | 1818 |

## Logistic regression coefficients (per unit of each feature, in-family fit)

`{"log_income": -0.5687, "log_last_amount": -0.2784, "log1p_last_late": 0.413, "log1p_mean_late": 0.1615, "log1p_max_late": -0.0492, "log_n_closed": -0.305, "ok_share": -0.6608, "has_active": 4.7946, "has_written_off": 7.1673, "log_tenure": -0.2563, "log_request": 0.7222, "log_request_to_income": 1.4447, "log_request_to_last": 1.7403}`

