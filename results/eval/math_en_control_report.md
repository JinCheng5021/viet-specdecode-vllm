# Đối chứng Chéo ngôn ngữ Tiếng Anh — `MGSM-EN-64` (`task=math_en`, BF16, B=1, T=0)

## 1. Tổng hợp 4 cấu hình `MGSM-EN-64` (`global_mgsm_en_sweep64.jsonl`)

| Drafter | `config_id` | N | Pass@1 (%) | CJK (%) | Rep Loop (%) | Trunc (%) | Mean Tokens | Mean τ | Mean α | TPOT (ms) | Speedup | Extraction Methods |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base` | `bf16__base__k0__b1__ctxstd__cg__t0__math_en` | 64 | 95.31 | 0.00 | 0.00 | 4.69 | 942.0 | — | — | 13.38 | 1.00× | `primary_prefix=61, none=3` |
| `small06b` | `bf16__small06b__k5__b1__ctxstd__cg__t0__math_en` | 64 | 95.31 | 0.00 | 0.00 | 4.69 | 914.2 | 4.13 | 0.625 | 6.21 | 2.15× | `primary_prefix=61, none=3` |
| `eagle3` | `bf16__eagle3__k5__b1__ctxstd__cg__t0__math_en` | 64 | 95.31 | 0.00 | 0.00 | 4.69 | 914.2 | 3.53 | 0.506 | 5.69 | 2.35× | `primary_prefix=61, none=3` |
| `dspark` | `bf16__dspark__k7__b1__ctxstd__cg__t0__math_en` | 64 | 95.31 | 0.00 | 0.00 | 4.69 | 914.2 | 4.19 | 0.455 | 4.03 | 3.32× | `primary_prefix=61, none=3` |

## 2. Đối chiếu cặp trên đúng cùng 64 `sample_id` (`VI-64` vs. `EN-64`)

| Drafter | Pass@1 VI / EN (Δ pp) | Trunc VI / EN (Δ pp) | Mean Tokens VI / EN | Mean τ VI / EN (Δ) | Speedup VI / EN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | 90.62 / **95.31** (+4.69) | 7.81 / 4.69 (-3.12) | 823.2 / 942.0 | — / — (—) | 1.00× / 1.00× |
| `small06b` | 85.94 / **95.31** (+9.38) | 12.50 / 4.69 (-7.81) | 870.5 / 914.2 | 4.08 / 4.13 (+0.05) | 2.16× / 2.15× |
| `eagle3` | 85.94 / **95.31** (+9.38) | 12.50 / 4.69 (-7.81) | 870.5 / 914.2 | 3.14 / 3.53 (+0.39) | 2.08× / 2.35× |
| `dspark` | 85.94 / **95.31** (+9.38) | 12.50 / 4.69 (-7.81) | 870.5 / 914.2 | 3.77 / 4.19 (+0.41) | 2.98× / 3.32× |

## 3. Kiểm chứng bảo toàn Exact Match trên `MGSM-EN-64`

| Cặp so khớp | N | Source | Seq EM (%) | Token Match (%) | Med 1st Div | Answer-Changing Divs |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `small06b` vs. `base` | 64 | `vllm_api` | 12.50 | 26.93 | 162.5 | 2 (0/60 non-trunc, 2 trunc) |
| `eagle3` vs. `base` | 64 | `vllm_api` | 12.50 | 26.93 | 162.5 | 2 (0/60 non-trunc, 2 trunc) |
| `dspark` vs. `base` | 64 | `vllm_api` | 12.50 | 26.93 | 162.5 | 2 (0/60 non-trunc, 2 trunc) |
| `eagle3` vs. `small06b` | 64 | `vllm_api` | **100.00** | **100.00** | — | 0 |
| `dspark` vs. `small06b` | 64 | `vllm_api` | **100.00** | **100.00** | — | 0 |

## 4. Rà soát mẫu sai trên `bf16__base__math_en` (tổng 3 mẫu: `non-trunc=0`, `trunc=3`)

- **`mgsm_0061`** — GT=`17`, Pred=`None` (`method=none`, `is_truncated=True`, `has_cjk=False`, `has_rep_loop=False`)
  - Đề bài: A basket contains 25 oranges among which 1 is bad, 20% are unripe, 2 are sour and the rest are good. How many oranges are good?
  - Cuối `output_text`: `...ad) - 5 (unripe) - 2 (sour) = 17. But this assumes that the categories are distinct. However, if the sour oranges are part of the unripe or bad, then the actual number of good oranges would be different. But since the problem doesn't specify overlaps, maybe we`
- **`mgsm_0099`** — GT=`5`, Pred=`None` (`method=none`, `is_truncated=True`, `has_cjk=False`, `has_rep_loop=False`)
  - Đề bài: Cars have lined up on the motorway. Some of the cars drive through in the first 15 minutes of the traffic jam, then 20 more cars drive through in the remaining 15 minutes of the ja...
  - Cuối `output_text`: `... the jam is x + 20, and the 5 that took an exit are not part of that. Therefore, the total number of cars is x + 20 + 5 = 30. So, x = 5.   Yes, that seems to be the case. Therefore, the answer is 5. But let me check again. If x is 5, then total cars that drove`
- **`mgsm_0237`** — GT=`31`, Pred=`None` (`method=none`, `is_truncated=True`, `has_cjk=False`, `has_rep_loop=False`)
  - Đề bài: Ram uses a lot of pens. He discovered that he can save money by mixing the ink from five empty pens to make one full pen. If he buys 25 pens and then uses them to make new pens whe...
  - Cuối `output_text`: `...ber of pens he has in his possession. Initially, he has 25. After exchanging, he has 5 new pens. Then, after using those, he has 5 empty pens, but then exchanges them for 1 new pen. So, the total number of pens he has is 25 (original) + 5 (from first exchange)`
