# Vietnamese Speculative Decoding on Qwen3-8B with vLLM

Evaluating 4 Drafter architectures (**Small Draft Model**, **EAGLE-3**, **DFlash**, **DSpark**) and optimizing Speculative Decoding systems configurations on `NVIDIA A100-PCIE-40GB` (SM80) for Vietnamese Summarization (`xlsum`) and Mathematical Reasoning (`global-mgsm`).

## Key Documents
- `docs/PROPOSAL.md`: Master technical specification (Single Source of Truth).
- `docs/SCHEMA_CONTRACT.md`: Data interface contract across all 5 team members.
- `docs/go_nogo_week1.md`: Turn 0 smoke-test verification log on `MV-DZ-A100-01`.

## Project Goals (3 Steps)
1. **Step 1 — Compare 4 Drafter Generations on Vietnamese:** Benchmark `Qwen/Qwen3-0.6B`, `EAGLE-3`, `DFlash`, and `DSpark` on `Qwen/Qwen3-8B` via vLLM across Summarization (`csebuetnlp/xlsum`) and Mathematical Reasoning (`CohereLabs/global-mgsm`), and analyze Vietnamese subword fertility effects.
2. **Step 2 — Deep Systems Optimization & GPU Profiling:** Sweep 5 serving axes (Batch Size `1..32`, fixed `K` vs. Adaptive Verification, Quantization `BF16/W4A16/W8A8`, CUDA Graph, and Context Length `1K..16K`) and profile bottlenecks with NVIDIA Nsight Systems (`nsys`).
3. **Step 3 — Lossless Verification & Speed–Quality Pareto Frontier:** Measure exact token preservation at `T=0`, evaluate Vietnamese quality (Math Pass@1/errors, syllable-normalized ROUGE, and `gemini-3.5-flash-lite` LLM-as-a-Judge), and map the speed–quality Pareto frontier.

## Team Roles
| Member | Focus Area | Primary Directories |
| :--- | :--- | :--- |
| **Thành (TV1)** | Core vLLM Inference, Nsight Profiling & Live A100 Capture | `configs/serving/`, `profiling/`, `docs/` |
| **Sơn (TV2)** | Async Benchmark Client, Long-Context Builder & ACL Plots | `benchmarks/`, `analysis/` |
| **Quang (TV3)** | Quantization Check, Streamlit Demo, Video & ACL LaTeX | `configs/serving/quant_check.py`, `demo_app/`, `paper/`, `README.md` |
| **Tín (TV4)** | Vietnamese Dataset Freeze, Prompts, Math Eval & Lossless Check | `data/`, `configs/prompts/`, `eval_nlp/math_eval/`, `eval_nlp/exact_match/` |
| **Hoàng (TV5)** | ROUGE-vi, Gemini Judge & Vietnamese Tokenizer Analysis | `eval_nlp/sum_eval/`, `eval_nlp/vn_analysis/` |

## Repository Structure
```text
viet-specdecode-vllm/
├── README.md
├── pyproject.toml
├── docs/
│   ├── SCHEMA_CONTRACT.md
│   ├── go_nogo_week1.md
│   └── weekly_reports/
├── data/
│   ├── scripts/
│   └── frozen/
├── configs/
│   ├── serving/
│   │   ├── quant_check.py
│   │   └── quant_verification_report.md
│   └── prompts/
├── benchmarks/
├── eval_nlp/
│   ├── exact_match/
│   ├── math_eval/
│   ├── sum_eval/
│   └── vn_analysis/
├── analysis/
├── results/
│   ├── raw/
│   ├── eval/
│   └── figures/
├── demo_app/
│   ├── app.py
│   ├── mock_server.py
│   └── README.md
└── paper/
    ├── acl_en/
    ├── acl_vi/
    └── slides/
```

## Environment Setup (`uv`)
Requires Python `>=3.12,<3.13`. Install dependencies by role using `uv`:
```bash
# Core dependencies
uv sync

# Install optional extras as needed: bench, data, eval, plots, demo, dev
uv sync --extra demo --extra dev
```

## Quickstart (Week 1 Verification & Demo)
1. **Verify HuggingFace Quantization & Drafter metadata:**
   ```bash
   uv run python configs/serving/quant_check.py
   ```
2. **Run the Streamlit Demo locally without a GPU:**
   ```bash
   # Terminal 1
   uv run python demo_app/mock_server.py
   # Terminal 2
   uv run streamlit run demo_app/app.py
   ```

## Collaboration Rules
- Never commit directly to `main`; always work on a personal branch and merge via Pull Request after passing the checklist in `docs/SCHEMA_CONTRACT.md` Section 8.
- All text files must use **UTF-8**, **LF (`\n`)** line endings, and **Unicode NFC** normalization for Vietnamese text.
