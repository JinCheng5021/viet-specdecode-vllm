# Báo cáo Đối chiếu Pilot Thinking (50 mẫu `pilot_vigsm8k_50`)

## 1. Bảng tổng hợp `pilot_math_think` vs. `pilot_math_nothink`

| Drafter | Mode (`task`) | N | Pass@1 (%) | Truncation (%) | CJK (%) | Rep Loop (%) | Mean Tokens | Mean τ | Mean α |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `pilot_math_think` | 50 | 96.00 | 4.00 | 0.00 | 2.00 | 695.0 | — | — |
| `base` | `pilot_math_nothink` | 50 | 86.00 | 0.00 | 0.00 | 0.00 | 289.7 | — | — |
| `small06b` | `pilot_math_think` | 50 | 92.00 | 4.00 | 0.00 | 0.00 | 691.2 | 4.21 | 0.642 |
| `small06b` | `pilot_math_nothink` | 50 | 86.00 | 0.00 | 0.00 | 0.00 | 288.5 | 4.49 | 0.698 |
| `eagle3` | `pilot_math_think` | 50 | 92.00 | 4.00 | 0.00 | 0.00 | 691.2 | 3.18 | 0.437 |
| `eagle3` | `pilot_math_nothink` | 50 | 86.00 | 0.00 | 0.00 | 0.00 | 288.5 | 3.09 | 0.418 |
| `dflash` | `pilot_math_think` | 50 | 92.00 | 4.00 | 0.00 | 0.00 | 691.2 | 3.42 | 0.345 |
| `dflash` | `pilot_math_nothink` | 50 | 86.00 | 0.00 | 0.00 | 0.00 | 288.5 | 3.24 | 0.320 |
| `dspark` | `pilot_math_think` | 50 | 92.00 | 4.00 | 0.00 | 0.00 | 691.2 | 3.88 | 0.412 |
| `dspark` | `pilot_math_nothink` | 50 | 86.00 | 0.00 | 0.00 | 0.00 | 288.5 | 3.51 | 0.359 |

## 2. Phân tích đối cặp từng mẫu (Paired Sample Comparison)

| Drafter | N | Both Correct | Think Only | Non-Think Only | Both Wrong | Δ Pass@1 (pp) | Δ Trunc (pp) | Δ τ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | 50 | 43 | 5 | 0 | 2 | +10.00 | +4.00 | — |
| `small06b` | 50 | 43 | 3 | 0 | 4 | +6.00 | +4.00 | -0.28 |
| `eagle3` | 50 | 43 | 3 | 0 | 4 | +6.00 | +4.00 | +0.09 |
| `dflash` | 50 | 43 | 3 | 0 | 4 | +6.00 | +4.00 | +0.18 |
| `dspark` | 50 | 43 | 3 | 0 | 4 | +6.00 | +4.00 | +0.37 |

## 3. Kết luận & Đề xuất chốt `enable_thinking`

- Đề xuất chốt **`enable_thinking: true`** (dùng `math_thinking.yaml`, `max_tokens=2048`) vì Pass@1 trung bình đổi +6.80 điểm %, chênh lệch cắt cụt +4.00 điểm %, chênh lệch τ trung bình +0.09.
