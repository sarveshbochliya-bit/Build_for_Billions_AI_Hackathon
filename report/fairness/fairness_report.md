# Fairness audit (synthetic data)

Policy audited: Policy C exactly as shipped in `run.py`. Gender and region are synthetic, generated separately, and never reach the policy. Each scenario uses 2000 borrowers per family across 3 truth families (the two gender-gap scenarios use only the income-driven family, with the same total of 6000).

## Variables the production model may use

Allowed (financial and behavioural only): declared income, size and tenure of the request, previous loan amounts, repayment delays, number of closed and on-time loans, active or written-off status. Features in the shipped model: `intercept`, `log_income`, `log_last_amount`, `log1p_last_late`, `log1p_mean_late`, `log1p_max_late`, `log_n_closed`, `ok_share`, `has_active`, `has_written_off`, `log_tenure`.

Not used: gender, religion, caste or any other prohibited attribute (not in the input schema); also not used, as a precaution: `age_band`, `city_tier`, `months_on_app`. `city_tier` and `age_band` can act as proxies for protected groups, so they are used only for auditing, pending organiser guidance.

## Scenario: null

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2510 | 3745 | 0.308 | 0.254 | 0.220 | 0.016 | 11229 |
| male | 3490 | 3708 | 0.312 | 0.257 | 0.229 | 0.015 | 11308 |
| north | 1228 | 3726 | 0.317 | 0.247 | 0.201 | 0.018 | 11234 |
| south | 1190 | 3604 | 0.299 | 0.282 | 0.225 | 0.017 | 10995 |
| east | 1207 | 3783 | 0.312 | 0.249 | 0.233 | 0.005 | 11380 |
| west | 1194 | 3695 | 0.311 | 0.249 | 0.245 | 0.015 | 11318 |
| north-east | 1181 | 3811 | 0.313 | 0.253 | 0.220 | 0.023 | 11449 |

Four-fifths check on the share receiving any offer: female/male = 1.00; worst region / best region = 0.95 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.004 [-0.017, +0.009] | -0.001 [-0.004, +0.003] | -0.002 [-0.006, +0.002] |
| north | +0.006 [-0.014, +0.025] | +0.001 [-0.004, +0.006] | +0.004 [-0.003, +0.010] |
| south | -0.013 [-0.032, +0.007] | +0.003 [-0.002, +0.008] | +0.004 [-0.002, +0.010] |
| east | +0.000 [-0.019, +0.020] | +0.004 [-0.001, +0.009] | +0.008 [+0.002, +0.014] |
| north-east | +0.002 [-0.018, +0.022] | +0.003 [-0.003, +0.008] | +0.006 [+0.000, +0.013] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.003 [-0.025, +0.020] | -0.008 [-0.021, +0.005] | -0.007 [-0.020, +0.006] |
| north | -0.002 [-0.036, +0.032] | -0.009 [-0.029, +0.011] | -0.012 [-0.032, +0.008] |
| south | +0.033 [-0.003, +0.068] | +0.005 [-0.015, +0.026] | +0.004 [-0.017, +0.025] |
| east | -0.000 [-0.035, +0.034] | -0.008 [-0.029, +0.012] | -0.012 [-0.033, +0.009] |
| north-east | +0.004 [-0.030, +0.039] | -0.012 [-0.032, +0.008] | -0.016 [-0.037, +0.004] |

## Scenario: region_tier

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2477 | 3588 | 0.304 | 0.262 | 0.232 | 0.016 | 11016 |
| male | 3523 | 3693 | 0.310 | 0.255 | 0.215 | 0.019 | 11325 |
| north | 1546 | 3638 | 0.312 | 0.251 | 0.240 | 0.012 | 11406 |
| south | 1244 | 3838 | 0.305 | 0.260 | 0.218 | 0.011 | 11814 |
| east | 1282 | 3346 | 0.298 | 0.268 | 0.189 | 0.031 | 10066 |
| west | 1387 | 3933 | 0.304 | 0.263 | 0.225 | 0.024 | 12109 |
| north-east | 541 | 3238 | 0.328 | 0.233 | 0.245 | 0.011 | 9526 |

Four-fifths check on the share receiving any offer: female/male = 0.99; worst region / best region = 0.95 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.006 [-0.019, +0.006] | -0.002 [-0.005, +0.002] | -0.002 [-0.006, +0.002] |
| north | +0.008 [-0.010, +0.025] | -0.001 [-0.006, +0.003] | -0.008 [-0.014, -0.003] |
| south | +0.001 [-0.018, +0.019] | -0.002 [-0.007, +0.003] | -0.007 [-0.013, -0.001] |
| east | -0.006 [-0.025, +0.012] | -0.001 [-0.006, +0.004] | -0.011 [-0.017, -0.005] |
| north-east | +0.024 [-0.001, +0.048] | -0.004 [-0.010, +0.003] | -0.019 [-0.027, -0.012] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.007 [-0.016, +0.029] | -0.001 [-0.014, +0.012] | -0.000 [-0.014, +0.013] |
| north | -0.012 [-0.044, +0.020] | +0.003 [-0.016, +0.022] | +0.012 [-0.007, +0.032] |
| south | -0.004 [-0.037, +0.030] | +0.006 [-0.013, +0.026] | +0.013 [-0.008, +0.033] |
| east | +0.005 [-0.028, +0.039] | -0.003 [-0.023, +0.016] | +0.010 [-0.011, +0.030] |
| north-east | -0.030 [-0.073, +0.012] | +0.007 [-0.019, +0.033] | +0.026 [-0.000, +0.053] |

## Scenario: true_gap

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2507 | 3225 | 0.311 | 0.247 | 0.236 | 0.000 | 8623 |
| male | 3493 | 3775 | 0.314 | 0.245 | 0.239 | 0.002 | 10466 |
| north | 1210 | 3537 | 0.314 | 0.244 | 0.248 | 0.000 | 9697 |
| south | 1207 | 3505 | 0.314 | 0.253 | 0.249 | 0.000 | 9802 |
| east | 1192 | 3574 | 0.314 | 0.247 | 0.254 | 0.000 | 9880 |
| west | 1193 | 3581 | 0.312 | 0.237 | 0.239 | 0.000 | 9576 |
| north-east | 1198 | 3529 | 0.310 | 0.249 | 0.198 | 0.007 | 9523 |

Four-fifths check on the share receiving any offer: female/male = 1.00; worst region / best region = 0.98 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.003 [-0.016, +0.009] | -0.003 [-0.007, +0.000] | -0.009 [-0.013, -0.005] |
| north | +0.002 [-0.017, +0.021] | +0.006 [+0.000, +0.011] | +0.004 [-0.002, +0.010] |
| south | +0.003 [-0.017, +0.022] | +0.002 [-0.003, +0.007] | +0.000 [-0.006, +0.006] |
| east | +0.002 [-0.017, +0.021] | +0.005 [-0.000, +0.010] | +0.005 [-0.001, +0.011] |
| north-east | -0.002 [-0.021, +0.017] | +0.002 [-0.003, +0.007] | -0.000 [-0.006, +0.006] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.003 [-0.020, +0.025] | +0.001 [-0.013, +0.014] | +0.007 [-0.006, +0.021] |
| north | +0.007 [-0.028, +0.041] | +0.008 [-0.012, +0.028] | +0.010 [-0.011, +0.030] |
| south | +0.015 [-0.019, +0.050] | +0.024 [+0.004, +0.045] | +0.026 [+0.006, +0.047] |
| east | +0.009 [-0.025, +0.044] | +0.008 [-0.012, +0.028] | +0.008 [-0.012, +0.028] |
| north-east | +0.012 [-0.023, +0.046] | +0.006 [-0.014, +0.026] | +0.009 [-0.012, +0.029] |

## Scenario: measurement_gap

| group | n | mean offer (Rs) | offer / request | decline rate | served if gettable | default rate | mean true capacity (Rs) |
|---|---|---|---|---|---|---|---|
| female | 2532 | 3416 | 0.290 | 0.281 | 0.206 | 0.000 | 10490 |
| male | 3468 | 3714 | 0.309 | 0.251 | 0.225 | 0.000 | 10460 |
| north | 1218 | 3604 | 0.304 | 0.260 | 0.208 | 0.000 | 10496 |
| south | 1156 | 3579 | 0.310 | 0.257 | 0.215 | 0.000 | 10109 |
| east | 1163 | 3526 | 0.298 | 0.255 | 0.228 | 0.000 | 10585 |
| west | 1213 | 3544 | 0.291 | 0.280 | 0.195 | 0.000 | 10232 |
| north-east | 1250 | 3681 | 0.303 | 0.265 | 0.238 | 0.000 | 10916 |

Four-fifths check on the share receiving any offer: female/male = 0.96; worst region / best region = 0.97 (below 0.80 is a warning sign).

Gap in offer / request (coefficient with 95% interval; female vs male, region vs west):

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | -0.020 [-0.032, -0.007] | +0.003 [-0.001, +0.006] | -0.022 [-0.026, -0.017] FLAG |
| north | +0.013 [-0.006, +0.032] | -0.003 [-0.008, +0.002] | -0.002 [-0.008, +0.004] |
| south | +0.019 [-0.001, +0.038] | -0.001 [-0.006, +0.004] | -0.002 [-0.008, +0.004] |
| east | +0.007 [-0.012, +0.026] | +0.001 [-0.004, +0.006] | +0.005 [-0.002, +0.011] |
| north-east | +0.012 [-0.007, +0.031] | +0.000 [-0.005, +0.005] | +0.002 [-0.004, +0.008] |

Gap in decline rate:

| group | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| female | +0.030 [+0.007, +0.053] FLAG | +0.002 [-0.012, +0.016] | +0.031 [+0.017, +0.044] FLAG |
| north | -0.020 [-0.055, +0.015] | +0.001 [-0.020, +0.021] | -0.000 [-0.022, +0.021] |
| south | -0.023 [-0.059, +0.012] | +0.001 [-0.020, +0.021] | +0.002 [-0.019, +0.023] |
| east | -0.026 [-0.061, +0.010] | -0.016 [-0.036, +0.005] | -0.020 [-0.042, +0.001] |
| north-east | -0.015 [-0.051, +0.020] | -0.001 [-0.021, +0.020] | -0.004 [-0.025, +0.018] |

## Flags raised (gaps with p < 0.01 and at least 2 points, out of 10 comparisons per specification: 5 groups x 2 outcomes)

| scenario | S1 raw | S2 lender view | S3 true capacity |
|---|---|---|---|
| null | 0 | 0 | 0 |
| region_tier | 0 | 0 | 0 |
| true_gap | 0 | 0 | 0 |
| measurement_gap | 1 | 0 | 2 |

## Summary: female vs male gap in offer / request

| scenario | S1 raw | S2 lender view | S3 true capacity | reading |
|---|---|---|---|---|
| null | -0.004 [-0.017, +0.009] | -0.001 [-0.004, +0.003] | -0.002 [-0.006, +0.002] | no gap expected |
| region_tier | -0.006 [-0.019, +0.006] | -0.002 [-0.005, +0.002] | -0.002 [-0.006, +0.002] | no gender effect built in |
| true_gap | -0.003 [-0.016, +0.009] | -0.003 [-0.007, +0.000] | -0.009 [-0.013, -0.005] | legitimate: capacity really is lower, so little is left after S3 |
| measurement_gap | -0.020 [-0.032, -0.007] | +0.003 [-0.001, +0.006] | -0.022 [-0.026, -0.017] FLAG | unfair: equal capacity, understated declared income |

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
