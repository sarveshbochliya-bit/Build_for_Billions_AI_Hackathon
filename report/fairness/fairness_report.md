# Fairness audit (synthetic data)

Policy audited: Policy C exactly as shipped in `run.py`. Gender and region are synthetic, generated separately, and never reach the policy. Each scenario uses 2000 borrowers per family across 3 truth families (the two gender-gap scenarios use only the income-driven family, with the same total of 6000).

## Variables the production model may use

Allowed (financial and behavioural only): declared income, size and tenure of the request, previous loan amounts, repayment delays, number of closed and on-time loans, active or written-off status. Features in the shipped model: `intercept`, `log_income`, `log_last_amount`, `log1p_last_late`, `log1p_mean_late`, `log1p_max_late`, `log_n_closed`, `ok_share`, `has_active`, `has_written_off`, `log_tenure`.

Not used: gender, religion, caste or any other prohibited attribute (not in the input schema); also not used, as a precaution: `age_band`, `city_tier`, `months_on_app`. `city_tier` and `age_band` can act as proxies for protected groups, so they are used only for auditing, pending organiser guidance.

## Scenario: null

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2510 | 3668 | 0.302 | 0.258 | 0.208 | 0.014 | 11229 |
| male | 3490 | 3614 | 0.305 | 0.263 | 0.222 | 0.015 | 11308 |
| north | 1228 | 3656 | 0.311 | 0.250 | 0.194 | 0.018 | 11234 |
| south | 1190 | 3522 | 0.292 | 0.284 | 0.218 | 0.012 | 10995 |
| east | 1207 | 3679 | 0.304 | 0.254 | 0.221 | 0.005 | 11380 |
| west | 1194 | 3590 | 0.304 | 0.259 | 0.233 | 0.015 | 11318 |
| north-east | 1181 | 3736 | 0.307 | 0.257 | 0.214 | 0.024 | 11449 |

Four-fifths check on the share receiving any offer: female/male = 1.01; worst region / best region = 0.95 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.003 [-0.016, +0.009] | -0.000 [-0.003, +0.003] | -0.001 [-0.005, +0.003] |
| north | +0.007 [-0.012, +0.027] | +0.002 [-0.003, +0.007] | +0.005 [-0.001, +0.012] |
| south | -0.011 [-0.031, +0.008] | +0.004 [-0.001, +0.009] | +0.005 [-0.001, +0.011] |
| east | +0.000 [-0.019, +0.019] | +0.004 [-0.001, +0.009] | +0.008 [+0.002, +0.014] |
| north-east | +0.003 [-0.016, +0.022] | +0.003 [-0.002, +0.008] | +0.007 [+0.001, +0.013] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.005 [-0.027, +0.018] | -0.010 [-0.023, +0.003] | -0.009 [-0.022, +0.004] |
| north | -0.009 [-0.044, +0.026] | -0.016 [-0.036, +0.004] | -0.019 [-0.040, +0.001] |
| south | +0.025 [-0.010, +0.061] | -0.003 [-0.023, +0.018] | -0.004 [-0.025, +0.017] |
| east | -0.004 [-0.039, +0.031] | -0.013 [-0.033, +0.008] | -0.017 [-0.038, +0.004] |
| north-east | -0.001 [-0.037, +0.034] | -0.018 [-0.038, +0.002] | -0.022 [-0.043, -0.001] |

## Scenario: region_tier

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2477 | 3530 | 0.299 | 0.266 | 0.227 | 0.016 | 11016 |
| male | 3523 | 3614 | 0.304 | 0.260 | 0.205 | 0.018 | 11325 |
| north | 1546 | 3573 | 0.307 | 0.257 | 0.232 | 0.012 | 11406 |
| south | 1244 | 3760 | 0.300 | 0.265 | 0.210 | 0.011 | 11814 |
| east | 1282 | 3280 | 0.292 | 0.273 | 0.180 | 0.027 | 10066 |
| west | 1387 | 3866 | 0.300 | 0.266 | 0.219 | 0.025 | 12109 |
| north-east | 541 | 3155 | 0.322 | 0.237 | 0.235 | 0.011 | 9526 |

Four-fifths check on the share receiving any offer: female/male = 0.99; worst region / best region = 0.95 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.005 [-0.017, +0.007] | -0.000 [-0.004, +0.003] | -0.001 [-0.005, +0.003] |
| north | +0.007 [-0.011, +0.024] | -0.002 [-0.007, +0.002] | -0.009 [-0.015, -0.003] |
| south | +0.000 [-0.018, +0.019] | -0.003 [-0.007, +0.002] | -0.008 [-0.014, -0.002] |
| east | -0.008 [-0.026, +0.011] | -0.002 [-0.007, +0.003] | -0.013 [-0.019, -0.007] |
| north-east | +0.022 [-0.002, +0.046] | -0.005 [-0.012, +0.001] | -0.021 [-0.029, -0.014] FLAG |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.006 [-0.017, +0.028] | -0.002 [-0.016, +0.011] | -0.002 [-0.015, +0.012] |
| north | -0.009 [-0.041, +0.023] | +0.006 [-0.013, +0.025] | +0.015 [-0.004, +0.035] |
| south | -0.001 [-0.035, +0.033] | +0.009 [-0.011, +0.029] | +0.015 [-0.005, +0.036] |
| east | +0.007 [-0.027, +0.041] | -0.002 [-0.021, +0.018] | +0.012 [-0.009, +0.032] |
| north-east | -0.029 [-0.072, +0.013] | +0.008 [-0.018, +0.034] | +0.028 [+0.001, +0.054] |

## Scenario: true_gap

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2507 | 3167 | 0.305 | 0.252 | 0.228 | 0.000 | 8623 |
| male | 3493 | 3707 | 0.309 | 0.249 | 0.230 | 0.000 | 10466 |
| north | 1210 | 3473 | 0.309 | 0.248 | 0.240 | 0.000 | 9697 |
| south | 1207 | 3440 | 0.309 | 0.257 | 0.243 | 0.000 | 9802 |
| east | 1192 | 3513 | 0.309 | 0.251 | 0.240 | 0.000 | 9880 |
| west | 1193 | 3514 | 0.306 | 0.243 | 0.235 | 0.000 | 9576 |
| north-east | 1198 | 3469 | 0.305 | 0.253 | 0.184 | 0.000 | 9523 |

Four-fifths check on the share receiving any offer: female/male = 1.00; worst region / best region = 0.98 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.004 [-0.016, +0.008] | -0.004 [-0.007, -0.001] | -0.010 [-0.014, -0.006] |
| north | +0.002 [-0.016, +0.021] | +0.006 [+0.000, +0.011] | +0.004 [-0.002, +0.010] |
| south | +0.003 [-0.016, +0.022] | +0.002 [-0.003, +0.007] | +0.000 [-0.006, +0.006] |
| east | +0.002 [-0.017, +0.022] | +0.005 [+0.000, +0.011] | +0.005 [-0.001, +0.011] |
| north-east | -0.002 [-0.021, +0.017] | +0.002 [-0.003, +0.007] | +0.000 [-0.006, +0.006] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.003 [-0.019, +0.025] | +0.001 [-0.012, +0.014] | +0.008 [-0.005, +0.021] |
| north | +0.005 [-0.030, +0.039] | +0.006 [-0.014, +0.026] | +0.008 [-0.013, +0.028] |
| south | +0.014 [-0.021, +0.048] | +0.022 [+0.002, +0.042] | +0.024 [+0.003, +0.045] |
| east | +0.008 [-0.027, +0.042] | +0.006 [-0.014, +0.026] | +0.006 [-0.014, +0.027] |
| north-east | +0.010 [-0.025, +0.044] | +0.004 [-0.016, +0.025] | +0.007 [-0.014, +0.027] |

## Scenario: measurement_gap

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2532 | 3352 | 0.285 | 0.286 | 0.195 | 0.000 | 10490 |
| male | 3468 | 3645 | 0.304 | 0.257 | 0.217 | 0.000 | 10460 |
| north | 1218 | 3551 | 0.299 | 0.265 | 0.199 | 0.000 | 10496 |
| south | 1156 | 3504 | 0.304 | 0.265 | 0.204 | 0.000 | 10109 |
| east | 1163 | 3447 | 0.292 | 0.261 | 0.220 | 0.000 | 10585 |
| west | 1213 | 3476 | 0.285 | 0.286 | 0.181 | 0.000 | 10232 |
| north-east | 1250 | 3622 | 0.298 | 0.268 | 0.232 | 0.000 | 10916 |

Four-fifths check on the share receiving any offer: female/male = 0.96; worst region / best region = 0.97 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.019 [-0.031, -0.007] | +0.003 [-0.000, +0.007] | -0.021 [-0.025, -0.017] FLAG |
| north | +0.014 [-0.005, +0.033] | -0.002 [-0.007, +0.003] | -0.001 [-0.007, +0.005] |
| south | +0.019 [-0.000, +0.038] | -0.001 [-0.006, +0.004] | -0.002 [-0.008, +0.004] |
| east | +0.007 [-0.012, +0.026] | +0.001 [-0.004, +0.006] | +0.005 [-0.002, +0.011] |
| north-east | +0.013 [-0.006, +0.031] | +0.001 [-0.004, +0.006] | +0.003 [-0.003, +0.009] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.029 [+0.006, +0.051] | +0.001 [-0.013, +0.015] | +0.029 [+0.016, +0.043] FLAG |
| north | -0.021 [-0.056, +0.015] | +0.000 [-0.020, +0.021] | -0.001 [-0.022, +0.020] |
| south | -0.021 [-0.057, +0.015] | +0.003 [-0.018, +0.024] | +0.004 [-0.017, +0.025] |
| east | -0.026 [-0.061, +0.010] | -0.016 [-0.036, +0.005] | -0.020 [-0.042, +0.001] |
| north-east | -0.018 [-0.053, +0.017] | -0.003 [-0.024, +0.017] | -0.006 [-0.027, +0.015] |

## Flags raised (gaps with p < 0.01 and at least 2 points, out of 10 comparisons per specification: 5 groups x 2 outcomes)

| scenario | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| null | 0 | 0 | 0 |
| region_tier | 0 | 0 | 1 |
| true_gap | 0 | 0 | 0 |
| measurement_gap | 0 | 0 | 2 |

## Summary: female vs male gap in offer / request

| scenario | S1 raw | S2 lender view | S3 true capacity | reading |
|---|---|---|---|---|
| null | -0.003 [-0.016, +0.009] | -0.000 [-0.003, +0.003] | -0.001 [-0.005, +0.003] | no gap expected |
| region_tier | -0.005 [-0.017, +0.007] | -0.000 [-0.004, +0.003] | -0.001 [-0.005, +0.003] | no gender effect built in |
| true_gap | -0.004 [-0.016, +0.008] | -0.004 [-0.007, -0.001] | -0.010 [-0.014, -0.006] | legitimate: capacity really is lower, so little is left after S3 |
| measurement_gap | -0.019 [-0.031, -0.007] | +0.003 [-0.000, +0.007] | -0.021 [-0.025, -0.017] FLAG | unfair: equal capacity, understated declared income |

## How to read this

* S1 raw gap but no S3 gap: the difference reflects real differences in repayment capacity.
* S3 gap that S2 does not show: the lender looks fair to itself (equal treatment given declared income) but the input is a biased measure, so equally able people are treated unequally. Leaving gender out of the model does not fix this.
* Flags use p < 0.01 and a gap of at least 2 percentage points. With many comparisons, a few flags in the null scenario would be chance; we expect and see few or none.

## Limits

* Everything here is synthetic. The scenarios are our own assumptions about how bias could enter; the audit shows what it would detect, not that the real system is fair.
* S3 needs the hidden truth (true repayment capacity), which a real lender never observes; it is possible here only because we wrote the data.
* Gender is binary in this audit and regions are a simplified five-way split.
* Offer / request is a bounded ratio analysed with a linear model (robust standard errors), a screening tool rather than a precise model.
* Possible mitigations (not applied here): verify or cross-check declared income against repayment history, down-weight declared income, and monitor group outcomes after launch.
