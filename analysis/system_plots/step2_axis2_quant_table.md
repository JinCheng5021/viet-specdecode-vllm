| Quant | Task | B | Drafter | K | TPOT (ms) | Throughput (tok/s) | Speedup (×) | τ | α |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 | Math | 1 | Baseline (Qwen3-8B BF16) | k0 | 13.31 | 75.1 | 1.00× | — | — |
| BF16 | Math | 1 | DSpark | k7 | 4.53 | 229.6 | 2.94× | 3.77 | 0.396 |
| BF16 | Math | 1 | Small Draft (Qwen3-0.6B) | k5 | 6.25 | 157.7 | 2.13× | 4.08 | 0.616 |
| BF16 | Math | 8 | Baseline (Qwen3-8B BF16) | k0 | 14.07 | 566.6 | 1.00× | — | — |
| BF16 | Math | 8 | DSpark | k7 | 5.45 | 1444.3 | 2.58× | 3.86 | 0.408 |
| BF16 | Math | 8 | Small Draft (Qwen3-0.6B) | k5 | 8.27 | 952.9 | 1.70× | 4.02 | 0.605 |
| BF16 | Math | 32 | Baseline (Qwen3-8B BF16) | k0 | 17.57 | 1815.7 | 1.00× | — | — |
| BF16 | Math | 32 | DSpark | k7 | 11.40 | 2773.9 | 1.54× | 3.82 | 0.402 |
| BF16 | Math | 32 | Small Draft (Qwen3-0.6B) | k5 | 15.29 | 2066.3 | 1.15× | 4.01 | 0.602 |
| W4A16 (INT4) | Math | 1 | Baseline (Qwen3-8B BF16) | k0 | 6.25 | 158.5 | 1.00× | — | — |
| W4A16 (INT4) | Math | 1 | DSpark | k7 | 2.77 | 371.5 | 2.26× | 3.65 | 0.378 |
| W4A16 (INT4) | Math | 1 | Small Draft (Qwen3-0.6B) | k5 | 4.58 | 211.3 | 1.36× | 4.04 | 0.608 |
| W4A16 (INT4) | Math | 8 | Baseline (Qwen3-8B BF16) | k0 | 7.39 | 1074.8 | 1.00× | — | — |
| W4A16 (INT4) | Math | 8 | DSpark | k7 | 4.83 | 1625.6 | 1.53× | 3.83 | 0.404 |
| W4A16 (INT4) | Math | 8 | Small Draft (Qwen3-0.6B) | k5 | 7.12 | 1104.7 | 1.04× | 4.04 | 0.607 |
| W4A16 (INT4) | Math | 32 | Baseline (Qwen3-8B BF16) | k0 | 11.87 | 2687.4 | 1.00× | — | — |
| W4A16 (INT4) | Math | 32 | DSpark | k7 | 12.59 | 2509.2 | 0.94× | 3.77 | 0.395 |
| W4A16 (INT4) | Math | 32 | Small Draft (Qwen3-0.6B) | k5 | 15.33 | 2060.9 | 0.77× | 4.04 | 0.609 |
| W8A8 (INT8) | Math | 1 | Baseline (Qwen3-8B BF16) | k0 | 9.39 | 105.9 | 1.00× | — | — |
| W8A8 (INT8) | Math | 1 | DSpark | k7 | 3.58 | 291.5 | 2.62× | 3.73 | 0.390 |
| W8A8 (INT8) | Math | 1 | Small Draft (Qwen3-0.6B) | k5 | 5.35 | 182.9 | 1.76× | 4.05 | 0.611 |
| W8A8 (INT8) | Math | 8 | Baseline (Qwen3-8B BF16) | k0 | 10.48 | 761.2 | 1.00× | — | — |
| W8A8 (INT8) | Math | 8 | DSpark | k7 | 4.58 | 1720.8 | 2.29× | 3.82 | 0.403 |
| W8A8 (INT8) | Math | 8 | Small Draft (Qwen3-0.6B) | k5 | 7.44 | 1060.1 | 1.41× | 4.04 | 0.609 |
| W8A8 (INT8) | Math | 32 | Baseline (Qwen3-8B BF16) | k0 | 13.60 | 2347.2 | 1.00× | — | — |
| W8A8 (INT8) | Math | 32 | DSpark | k7 | 9.16 | 3453.6 | 1.48× | 3.79 | 0.399 |
| W8A8 (INT8) | Math | 32 | Small Draft (Qwen3-0.6B) | k5 | 13.30 | 2377.9 | 1.02× | 4.01 | 0.602 |
| BF16 | Sum | 1 | Baseline (Qwen3-8B BF16) | k0 | 13.35 | 75.4 | 1.00× | — | — |
| BF16 | Sum | 1 | DSpark | k7 | 9.18 | 109.5 | 1.45× | 1.90 | 0.128 |
| BF16 | Sum | 1 | Small Draft (Qwen3-0.6B) | k5 | 8.92 | 112.8 | 1.50× | 2.98 | 0.396 |
| BF16 | Sum | 8 | Baseline (Qwen3-8B BF16) | k0 | 16.81 | 458.9 | 1.00× | — | — |
| BF16 | Sum | 8 | DSpark | k7 | 13.91 | 540.5 | 1.21× | 1.90 | 0.128 |
| BF16 | Sum | 8 | Small Draft (Qwen3-0.6B) | k5 | 14.40 | 515.8 | 1.17× | 2.96 | 0.393 |
| BF16 | Sum | 32 | Baseline (Qwen3-8B BF16) | k0 | 30.09 | 1034.9 | 1.00× | — | — |
| BF16 | Sum | 32 | DSpark | k7 | 35.42 | 864.9 | 0.85× | 1.89 | 0.128 |
| BF16 | Sum | 32 | Small Draft (Qwen3-0.6B) | k5 | 34.56 | 868.6 | 0.87× | 2.96 | 0.393 |
| W4A16 (INT4) | Sum | 1 | Baseline (Qwen3-8B BF16) | k0 | 6.18 | 148.8 | 1.00× | — | — |
| W4A16 (INT4) | Sum | 1 | DSpark | k7 | 5.73 | 176.0 | 1.08× | 1.82 | 0.118 |
| W4A16 (INT4) | Sum | 1 | Small Draft (Qwen3-0.6B) | k5 | 6.73 | 135.7 | 0.92× | 2.91 | 0.381 |
| W4A16 (INT4) | Sum | 8 | Baseline (Qwen3-8B BF16) | k0 | 11.00 | 681.3 | 1.00× | — | — |
| W4A16 (INT4) | Sum | 8 | DSpark | k7 | 13.69 | 546.9 | 0.80× | 1.81 | 0.116 |
| W4A16 (INT4) | Sum | 8 | Small Draft (Qwen3-0.6B) | k5 | 13.88 | 533.1 | 0.79× | 2.87 | 0.374 |
| W4A16 (INT4) | Sum | 32 | Baseline (Qwen3-8B BF16) | k0 | 27.51 | 1129.0 | 1.00× | — | — |
| W4A16 (INT4) | Sum | 32 | DSpark | k7 | 41.05 | 748.5 | 0.67× | 1.81 | 0.116 |
| W4A16 (INT4) | Sum | 32 | Small Draft (Qwen3-0.6B) | k5 | 37.33 | 797.9 | 0.74× | 2.89 | 0.378 |
| W8A8 (INT8) | Sum | 1 | Baseline (Qwen3-8B BF16) | k0 | 9.38 | 102.8 | 1.00× | — | — |
| W8A8 (INT8) | Sum | 1 | DSpark | k7 | 7.13 | 141.0 | 1.31× | 1.91 | 0.130 |
| W8A8 (INT8) | Sum | 1 | Small Draft (Qwen3-0.6B) | k5 | 7.68 | 123.3 | 1.22× | 2.95 | 0.390 |
| W8A8 (INT8) | Sum | 8 | Baseline (Qwen3-8B BF16) | k0 | 12.37 | 626.6 | 1.00× | — | — |
| W8A8 (INT8) | Sum | 8 | DSpark | k7 | 11.10 | 685.8 | 1.11× | 1.89 | 0.128 |
| W8A8 (INT8) | Sum | 8 | Small Draft (Qwen3-0.6B) | k5 | 12.39 | 606.7 | 1.00× | 2.94 | 0.388 |
| W8A8 (INT8) | Sum | 32 | Baseline (Qwen3-8B BF16) | k0 | 22.40 | 1393.5 | 1.00× | — | — |
| W8A8 (INT8) | Sum | 32 | DSpark | k7 | 27.15 | 1133.7 | 0.82× | 1.90 | 0.129 |
| W8A8 (INT8) | Sum | 32 | Small Draft (Qwen3-0.6B) | k5 | 28.22 | 1065.1 | 0.79× | 2.92 | 0.384 |
