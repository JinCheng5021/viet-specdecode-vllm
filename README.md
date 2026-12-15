# Vietnamese Speculative Decoding on Qwen3-8B with vLLM

Evaluating 4 Drafter architectures (**Small Draft Model**, **EAGLE-3**, **DFlash**, **DSpark**) and optimizing Speculative Decoding systems configurations on `NVIDIA A100-PCIE-40GB` (SM80) for Vietnamese Summarization (`xlsum`) and Mathematical Reasoning (`global-mgsm`).

## Key Documents
- `docs/PROPOSAL.md`: Master technical specification (Single Source of Truth).
- `docs/SCHEMA_CONTRACT.md`: Data interface contract across all 5 team members.
- `docs/go_nogo_week1.md`: Turn 0 smoke-test verification log on `MV-DZ-A100-01` (`vllm==0.34.0`, CUDA 13.2).

## Project Goals (3 Steps)
1. **Step 1 — Compare 4 Drafter Generations on Vietnamese:** Benchmark `Qwen/Qwen3-0.6B`, `EAGLE-3` (via `plugins/vllm_deepspec_eagle3`), `DFlash`, and `DSpark` on `Qwen/Qwen3-8B` (BF16) across Summarization (`csebuetnlp/xlsum`) and Mathematical Reasoning (`CohereLabs/global-mgsm`), plus Vietnamese tokenizer fertility and acceptance correlation.
2. **Step 2 — Deep Systems Optimization & GPU Profiling:** Sweep 5 serving axes (Batch Size `1..32`, fixed `K` vs. Adaptive Verification on `TRITON_ATTN`, Quantization `BF16` / `W4A16 Marlin` / `W8A8 CUTLASS INT8`, CUDA Graph, and Context Length `1K..16K`) and profile hardware bottlenecks with NVIDIA Nsight Systems (`nsys`).
3. **Step 3 — Lossless Verification & Speed–Quality Pareto Frontier:** Measure exact token preservation at `T=0`, evaluate Vietnamese quality (Math Pass@1 & CJK/repetition errors, syllable-normalized ROUGE, and `gemini-3.5-flash-lite` LLM-as-a-Judge), and map the speed–quality Pareto frontier.

## Team Roles
| Member | Focus Area | Primary Directories |
| :--- | :--- | :--- |
| **Thành (TV1)** | Core vLLM Inference, DeepSpec Plugin, Nsight Profiling & A100 Runs | `configs/serving/`, `plugins/vllm_deepspec_eagle3/`, `profiling/`, `docs/` |
| **Sơn (TV2)** | Async Benchmark Client, Prometheus Scraper, Long-Context Builder & Plots | `benchmarks/`, `analysis/system_plots/` |
| **Quang (TV3)** | Quantization Check, Streamlit Demo, Video & ACL LaTeX | `configs/serving/quant_check.py`, `demo_app/`, `paper/`, `README.md` |
| **Tín (TV4)** | Vietnamese Dataset Freeze, Prompts, Math Eval & Lossless Check | `data/`, `configs/prompts/`, `eval_nlp/math_eval/`, `eval_nlp/exact_match/` |
| **Hoàng (TV5)** | ROUGE-vi, Gemini Judge & Vietnamese Tokenizer Analysis | `eval_nlp/sum_eval/`, `eval_nlp/vn_analysis/` |

## Repository Structure
```text
viet-specdecode-vllm/
├── README.md
├── pyproject.toml
├── plugins/
│   └── vllm_deepspec_eagle3/      # vLLM general plugin for DeepSpec Qwen3 EAGLE-3
├── configs/
│   ├── prompts/                   # summarization, math_cot, math_thinking, longctx YAMLs
│   └── serving/                   # env.sh, serve_wrapper.sh, quant_check.py & report
├── data/
│   ├── scripts/                   # build_datasets.py, validate_frozen.py
│   └── frozen/                    # xlsum (300/64), global-mgsm (250/64), pilot (50)
├── benchmarks/
│   ├── run_bench.py               # Async OpenAI-compatible benchmark client
│   ├── metrics_scraper.py         # Steady-state [t1, t2] Prometheus scraper
│   └── build_longctx.py           # 1K/4K/8K/16K Vietnamese context builder
├── profiling/
│   ├── run_nsys.sh                # Nsight Systems capture wrapper
│   └── parse_nsys_sqlite.py       # Export .nsys-rep SQLite -> step & hardware CSVs
├── eval_nlp/
│   ├── exact_match/               # Part 3A: token-level lossless exact match
│   ├── math_eval/                 # Part 3B: Pass@1, CJK leakage, repetition loop
│   ├── sum_eval/                  # Part 3B: ROUGE-vi & Gemini LLM-as-a-Judge
│   └── vn_analysis/               # Tokenizer fertility & Vietnamese tau correlation
├── analysis/
│   └── system_plots/              # Step 1 & Step 2 ACL vector/PNG plotting scripts
├── results/
│   ├── raw/                       # Compressed per-run outputs ({config_id}.jsonl.gz)
│   ├── eval/                      # vn_fertility_summary.csv & Part 3 eval tables
│   └── figures/                   # Final exported figures for ACL paper & Demo
├── demo_app/
│   ├── app.py                     # 2-tab Streamlit app (streaming + dashboard)
│   ├── client.py                  # Frozen dataset/prompt loader & payload builder
│   ├── mock_server.py             # Local 2-port OpenAI-compatible mock server
│   └── README.md
├── paper/
│   ├── acl_en/                    # Primary English ACL LaTeX draft + custom.bib
│   ├── acl_vi/                    # Vietnamese XeLaTeX translation scaffold
│   └── slides/                    # Presentation slides (<= 20 slides)
├── tests/                         # Pytest suites across TV2–TV5 modules
└── docs/
    ├── SCHEMA_CONTRACT.md
    ├── go_nogo_week1.md
    └── weekly_reports/
```

## Environment Setup (`uv`)
Requires Python `>=3.12,<3.13`. Install dependencies by role:
```bash
# Core dependencies + local DeepSpec EAGLE-3 plugin entry point
uv sync

# Install optional extras as needed: bench, data, eval, plots, demo, dev
uv sync --extra demo --extra dev
```

## Quickstart
1. **Verify Quantization & Drafter metadata (`lm_head` in BF16):**
   ```bash
   uv run python configs/serving/quant_check.py
   ```
2. **Run unit tests:**
   ```bash
   uv run pytest
   ```
3. **Run the Streamlit Demo locally without a GPU:**
   ```bash
   # Terminal 1: start Baseline (8001) & Optimized (8002) mock servers
   uv run python demo_app/mock_server.py

   # Terminal 2: launch Streamlit UI
   uv run streamlit run demo_app/app.py
   ```

## Collaboration Rules
- Sync with `git pull origin main` before starting new work; never commit directly to `main`.
- Always verify `git config user.email` matches your GitHub account email and pass the Section 8 PR checklist in `docs/SCHEMA_CONTRACT.md`.
- All text files must use **UTF-8**, **LF (`\n`)** line endings, and **Unicode NFC** normalization for Vietnamese text.
