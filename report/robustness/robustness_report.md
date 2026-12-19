# Phase 6 robustness report (synthetic data only)

n = 1500 borrowers per world. Every number is from simulated worlds and shows behaviour under stress, not real-world performance.

## A. Noisy outcomes (9 held-out worlds per row; gain = points over declining everyone)

| noise sigma | policy | mean gain | worst gain | mean loss | max loss | worlds over 4% loss | accept rate |
|---|---|---|---|---|---|---|---|
| 0.0 | B tau=.05 | +1.20 | -1.24 | 0.025 | 0.079 | 1/9 | 0.16 |
| 0.0 | C 4% | +1.17 | -0.64 | 0.024 | 0.067 | 2/9 | 0.16 |
| 0.0 | C 4% + ladder cap | +1.24 | -0.64 | 0.023 | 0.067 | 2/9 | 0.16 |
| 0.0 | C 2% | +1.00 | -0.64 | 0.021 | 0.067 | 2/9 | 0.14 |
| 0.0 | C 1% | +0.40 | -0.28 | 0.013 | 0.061 | 2/9 | 0.07 |
| 0.2 | B tau=.05 | +0.39 | -2.68 | 0.043 | 0.111 | 4/9 | 0.15 |
| 0.2 | C 4% | +0.46 | -1.58 | 0.042 | 0.095 | 4/9 | 0.15 |
| 0.2 | C 4% + ladder cap | +0.54 | -1.58 | 0.040 | 0.095 | 4/9 | 0.15 |
| 0.2 | C 2% | +0.50 | -1.58 | 0.036 | 0.095 | 4/9 | 0.13 |
| 0.2 | C 1% | +0.25 | -0.65 | 0.021 | 0.077 | 2/9 | 0.06 |
| 0.4 | B tau=.05 | -0.44 | -5.21 | 0.059 | 0.147 | 5/9 | 0.20 |
| 0.4 | C 4% | -0.30 | -4.05 | 0.059 | 0.144 | 5/9 | 0.19 |
| 0.4 | C 4% + ladder cap | -0.25 | -4.06 | 0.058 | 0.144 | 5/9 | 0.19 |
| 0.4 | C 2% | -0.10 | -4.05 | 0.052 | 0.144 | 4/9 | 0.17 |
| 0.4 | C 1% | +0.06 | -2.15 | 0.033 | 0.120 | 3/9 | 0.09 |

## B. Selection bias (model trained on ladder survivors only)

| training sample | policy | mean gain | worst gain | mean loss | max loss | worlds over 4% loss | accept rate |
|---|---|---|---|---|---|---|---|
| trained on everyone | B tau=.05 | +1.32 | -0.97 | 0.026 | 0.067 | 3/9 | 0.16 |
| trained on everyone | C 4% | +1.34 | -0.73 | 0.026 | 0.069 | 3/9 | 0.16 |
| trained on everyone | C 4% + ladder cap | +1.39 | -0.73 | 0.025 | 0.069 | 3/9 | 0.16 |
| trained on ladder survivors only | B tau=.05 | -38.12 | -70.91 | 0.191 | 0.390 | 8/9 | 0.66 |
| trained on ladder survivors only | C 4% | -30.54 | -59.49 | 0.178 | 0.370 | 8/9 | 0.61 |
| trained on ladder survivors only | C 4% + ladder cap | -29.51 | -59.21 | 0.176 | 0.370 | 8/9 | 0.61 |
