| Quant | Task | B | Drafter | K | TPOT (ms) | Throughput (tok/s) | Speedup (×) | τ | α |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 | Math | 1 | Baseline (Qwen3-8B BF16) | k0 | 13.31 | 75.1 | 1.00× | — | — |
| BF16 | Math | 1 | DSpark | adapt | 4.57 | 223.1 | 2.91× | 3.71 | 0.387 |
| BF16 | Math | 1 | DSpark | k7 | 4.53 | 229.6 | 2.94× | 3.77 | 0.396 |
| BF16 | Math | 1 | DSpark | k7triton | 4.51 | 227.2 | 2.95× | 3.74 | 0.392 |
| BF16 | Math | 1 | Small Draft (Qwen3-0.6B) | k3 | 6.62 | 147.7 | 2.01× | 3.15 | 0.717 |
| BF16 | Math | 1 | Small Draft (Qwen3-0.6B) | k5 | 6.25 | 157.7 | 2.13× | 4.08 | 0.616 |
| BF16 | Math | 1 | Small Draft (Qwen3-0.6B) | k7 | 6.42 | 151.9 | 2.07× | 4.74 | 0.534 |
| BF16 | Math | 2 | Baseline (Qwen3-8B BF16) | k0 | 13.43 | 148.5 | 1.00× | — | — |
| BF16 | Math | 2 | DSpark | adapt | 4.79 | 411.6 | 2.80× | 3.81 | 0.401 |
| BF16 | Math | 2 | DSpark | k7 | 4.52 | 436.8 | 2.97× | 3.88 | 0.411 |
| BF16 | Math | 2 | DSpark | k7triton | 4.50 | 437.8 | 2.98× | 3.84 | 0.406 |
| BF16 | Math | 2 | Small Draft (Qwen3-0.6B) | k5 | 7.02 | 281.1 | 1.91× | 4.03 | 0.605 |
| BF16 | Math | 4 | Baseline (Qwen3-8B BF16) | k0 | 13.70 | 291.0 | 1.00× | — | — |
| BF16 | Math | 4 | DSpark | adapt | 5.26 | 748.8 | 2.60× | 3.80 | 0.400 |
| BF16 | Math | 4 | DSpark | k7 | 5.08 | 776.8 | 2.70× | 3.82 | 0.403 |
| BF16 | Math | 4 | DSpark | k7triton | 4.95 | 796.4 | 2.77× | 3.78 | 0.398 |
| BF16 | Math | 4 | Small Draft (Qwen3-0.6B) | k5 | 7.59 | 519.4 | 1.81× | 4.01 | 0.602 |
| BF16 | Math | 8 | Baseline (Qwen3-8B BF16) | k0 | 14.07 | 566.6 | 1.00× | — | — |
| BF16 | Math | 8 | DSpark | adapt | 5.75 | 1370.2 | 2.45× | 3.85 | 0.408 |
| BF16 | Math | 8 | DSpark | k7 | 5.45 | 1444.3 | 2.58× | 3.86 | 0.408 |
| BF16 | Math | 8 | DSpark | k7triton | 5.45 | 1441.7 | 2.58× | 3.82 | 0.403 |
| BF16 | Math | 8 | Small Draft (Qwen3-0.6B) | k3 | 8.59 | 920.5 | 1.64× | 3.15 | 0.715 |
| BF16 | Math | 8 | Small Draft (Qwen3-0.6B) | k5 | 8.27 | 952.9 | 1.70× | 4.02 | 0.605 |
| BF16 | Math | 8 | Small Draft (Qwen3-0.6B) | k7 | 8.67 | 905.8 | 1.62× | 4.70 | 0.529 |
| BF16 | Math | 16 | Baseline (Qwen3-8B BF16) | k0 | 15.07 | 1059.2 | 1.00× | — | — |
| BF16 | Math | 16 | DSpark | adapt | 6.92 | 2282.1 | 2.18× | 3.80 | 0.400 |
| BF16 | Math | 16 | DSpark | k3 | 8.00 | 1983.4 | 1.88× | 2.81 | 0.605 |
| BF16 | Math | 16 | DSpark | k5 | 7.47 | 2112.1 | 2.02× | 3.44 | 0.488 |
| BF16 | Math | 16 | DSpark | k7 | 6.99 | 2259.4 | 2.16× | 3.86 | 0.408 |
| BF16 | Math | 16 | DSpark | k7triton | 7.07 | 2235.2 | 2.13× | 3.81 | 0.401 |
| BF16 | Math | 16 | Small Draft (Qwen3-0.6B) | k5 | 10.35 | 1525.5 | 1.46× | 4.04 | 0.608 |
| BF16 | Math | 32 | Baseline (Qwen3-8B BF16) | k0 | 17.57 | 1815.7 | 1.00× | — | — |
| BF16 | Math | 32 | DSpark | adapt | 10.10 | 3132.4 | 1.74× | 3.64 | 0.377 |
| BF16 | Math | 32 | DSpark | k3 | 10.98 | 2884.8 | 1.60× | 2.80 | 0.601 |
| BF16 | Math | 32 | DSpark | k5 | 11.64 | 2717.2 | 1.51× | 3.45 | 0.489 |
| BF16 | Math | 32 | DSpark | k7 | 11.40 | 2773.9 | 1.54× | 3.82 | 0.402 |
| BF16 | Math | 32 | DSpark | k7triton | 10.77 | 2934.0 | 1.63× | 3.78 | 0.397 |
| BF16 | Math | 32 | Small Draft (Qwen3-0.6B) | k3 | 13.95 | 2272.9 | 1.26× | 3.13 | 0.709 |
| BF16 | Math | 32 | Small Draft (Qwen3-0.6B) | k5 | 15.29 | 2066.3 | 1.15× | 4.01 | 0.602 |
| BF16 | Math | 32 | Small Draft (Qwen3-0.6B) | k7 | 16.00 | 1971.7 | 1.10× | 4.62 | 0.517 |
| BF16 | Sum | 1 | Baseline (Qwen3-8B BF16) | k0 | 13.35 | 75.4 | 1.00× | — | — |
| BF16 | Sum | 1 | DSpark | adapt | 9.06 | 103.7 | 1.47× | 1.88 | 0.126 |
| BF16 | Sum | 1 | DSpark | k7 | 9.18 | 109.5 | 1.45× | 1.90 | 0.128 |
| BF16 | Sum | 1 | DSpark | k7triton | 8.94 | 105.2 | 1.49× | 1.90 | 0.128 |
| BF16 | Sum | 1 | Small Draft (Qwen3-0.6B) | k3 | 8.43 | 111.1 | 1.58× | 2.55 | 0.517 |
| BF16 | Sum | 1 | Small Draft (Qwen3-0.6B) | k5 | 8.92 | 112.8 | 1.50× | 2.98 | 0.396 |
| BF16 | Sum | 1 | Small Draft (Qwen3-0.6B) | k7 | 9.91 | 94.6 | 1.35× | 3.18 | 0.312 |
| BF16 | Sum | 2 | Baseline (Qwen3-8B BF16) | k0 | 13.67 | 140.9 | 1.00× | — | — |
| BF16 | Sum | 2 | DSpark | adapt | 10.38 | 180.5 | 1.32× | 1.87 | 0.125 |
| BF16 | Sum | 2 | DSpark | k7 | 9.81 | 191.6 | 1.39× | 1.87 | 0.125 |
| BF16 | Sum | 2 | DSpark | k7triton | 9.70 | 192.7 | 1.41× | 1.88 | 0.126 |
| BF16 | Sum | 2 | Small Draft (Qwen3-0.6B) | k5 | 10.06 | 183.8 | 1.36× | 2.94 | 0.388 |
| BF16 | Sum | 4 | Baseline (Qwen3-8B BF16) | k0 | 14.90 | 258.3 | 1.00× | — | — |
| BF16 | Sum | 4 | DSpark | adapt | 11.83 | 318.3 | 1.26× | 1.87 | 0.124 |
| BF16 | Sum | 4 | DSpark | k7 | 11.58 | 326.3 | 1.29× | 1.88 | 0.125 |
| BF16 | Sum | 4 | DSpark | k7triton | 11.35 | 330.9 | 1.31× | 1.88 | 0.126 |
| BF16 | Sum | 4 | Small Draft (Qwen3-0.6B) | k5 | 11.80 | 314.0 | 1.26× | 2.92 | 0.385 |
| BF16 | Sum | 8 | Baseline (Qwen3-8B BF16) | k0 | 16.81 | 458.9 | 1.00× | — | — |
| BF16 | Sum | 8 | DSpark | adapt | 14.34 | 526.2 | 1.17× | 1.89 | 0.127 |
| BF16 | Sum | 8 | DSpark | k7 | 13.91 | 540.5 | 1.21× | 1.90 | 0.128 |
| BF16 | Sum | 8 | DSpark | k7triton | 14.14 | 533.2 | 1.19× | 1.90 | 0.128 |
| BF16 | Sum | 8 | Small Draft (Qwen3-0.6B) | k3 | 13.73 | 542.8 | 1.22× | 2.53 | 0.510 |
| BF16 | Sum | 8 | Small Draft (Qwen3-0.6B) | k5 | 14.40 | 515.8 | 1.17× | 2.96 | 0.393 |
| BF16 | Sum | 8 | Small Draft (Qwen3-0.6B) | k7 | 16.06 | 459.6 | 1.05× | 3.16 | 0.309 |
| BF16 | Sum | 16 | Baseline (Qwen3-8B BF16) | k0 | 21.05 | 737.2 | 1.00× | — | — |
| BF16 | Sum | 16 | DSpark | adapt | 18.88 | 805.1 | 1.12× | 1.89 | 0.127 |
| BF16 | Sum | 16 | DSpark | k3 | 19.31 | 796.0 | 1.09× | 1.68 | 0.228 |
| BF16 | Sum | 16 | DSpark | k5 | 20.18 | 756.7 | 1.04× | 1.80 | 0.160 |
| BF16 | Sum | 16 | DSpark | k7 | 20.47 | 746.6 | 1.03× | 1.90 | 0.128 |
| BF16 | Sum | 16 | DSpark | k7triton | 20.17 | 752.1 | 1.04× | 1.90 | 0.129 |
| BF16 | Sum | 16 | Small Draft (Qwen3-0.6B) | k5 | 20.77 | 718.1 | 1.01× | 2.98 | 0.395 |
| BF16 | Sum | 32 | Baseline (Qwen3-8B BF16) | k0 | 30.09 | 1034.9 | 1.00× | — | — |
| BF16 | Sum | 32 | DSpark | adapt | 29.12 | 1051.7 | 1.03× | 1.87 | 0.124 |
| BF16 | Sum | 32 | DSpark | k3 | 30.99 | 998.7 | 0.97× | 1.67 | 0.224 |
| BF16 | Sum | 32 | DSpark | k5 | 34.88 | 883.9 | 0.86× | 1.78 | 0.156 |
| BF16 | Sum | 32 | DSpark | k7 | 35.42 | 864.9 | 0.85× | 1.89 | 0.128 |
| BF16 | Sum | 32 | DSpark | k7triton | 33.37 | 915.7 | 0.90× | 1.89 | 0.127 |
| BF16 | Sum | 32 | Small Draft (Qwen3-0.6B) | k3 | 31.16 | 966.3 | 0.97× | 2.54 | 0.514 |
| BF16 | Sum | 32 | Small Draft (Qwen3-0.6B) | k5 | 34.56 | 868.6 | 0.87× | 2.96 | 0.393 |
| BF16 | Sum | 32 | Small Draft (Qwen3-0.6B) | k7 | 38.07 | 790.9 | 0.79× | 3.13 | 0.304 |
