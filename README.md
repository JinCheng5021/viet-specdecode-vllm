# Vietnamese Speculative Decoding on Qwen3-8B with vLLM

Evaluating 4 Drafter architectures (**Small Draft Model**, **EAGLE-3**, **DFlash**, **DSpark**) and optimizing Speculative Decoding systems configurations on `NVIDIA A100-PCIE-40GB` (SM80) for Vietnamese Summarization (`xlsum`) and Mathematical Reasoning (`global-mgsm`).

## Key Documents
- `docs/PROPOSAL.md`: Master technical specification (Single Source of Truth).
- `docs/SCHEMA_CONTRACT.md`: Data interface contract across all 5 team members.
- `docs/go_nogo_week1.md`: Turn 0 smoke-test verification log on `MV-DZ-A100-01` (`vllm==0.34.0`, CUDA 13.2).

## Project Goals (3 Steps)
1. **Step 1 — Compare 4 Drafter Generations on Vietnamese:** Benchmark `Qwen/Qwen3-0.6B`, `EAGLE-3` (via `plugins/vllm_deepspec_eagle3`), `DFlash`, and `DSpark` on `Qwen/Qwen3-8B` (BF16) across Summarization (`csebuetnlp/xlsum`) and Mathematical Reasoning (`CohereLabs/global-mgsm`), plus Vietnamese tokenizer fertility and acceptance correlation.
2. **Step 2 — Deep Systems Optimization & GPU Profiling:** Sweep 5 serving axes (Batch Size `1..32`, fixed `K` vs. Adaptive Verification on `TRITON_ATTN`, Quantization `BF16` / `W4A16 Marlin` / `W8A8 CUTLASS INT8`, CUDA Graph vs. Eager, Context Length `1K..16K`, plus `MGSM-EN-64` cross-lingual control) and profile hardware bottlenecks with NVIDIA Nsight Systems (`nsys`, 8 points).
3. **Step 3 — Lossless Verification & Speed–Quality Pareto Frontier:** Measure exact token preservation at `T=0` (`BF16`, `W4A16`, `W8A8`), evaluate Vietnamese quality (Math Pass@1 & CJK/repetition errors, syllable-normalized ROUGE, and `gemini-3.5-flash-lite` LLM-as-a-Judge across 900 summaries), and map the speed–quality Pareto frontier.

## Team Roles
| Member | Focus Area | Primary Directories |
| :--- | :--- | :--- |
| **Thành (TV1)** | Core vLLM Inference, DeepSpec Plugin, Turn 1–2 A100 Runs & Nsight Profiling | `configs/serving/`, `plugins/vllm_deepspec_eagle3/`, `profiling/`, `docs/` |
| **Sơn (TV2)** | Async Benchmark Client, Prometheus Scraper, Long-Context Builder & ACL Plots | `benchmarks/`, `analysis/system_plots/`, `results/figures/` |
| **Quang (TV3)** | Quantization Check, Streamlit Demo, Video Script/Editing & ACL LaTeX/Slides | `configs/serving/quant_check.py`, `demo_app/`, `paper/`, `README.md` |
| **Tín (TV4)** | Vietnamese Dataset Freeze, Prompts, Math Eval, EN-64 Control & Lossless Check | `data/`, `configs/prompts/`, `eval_nlp/math_eval/`, `eval_nlp/exact_match/` |
| **Hoàng (TV5)** | ROUGE-vi, Gemini Judge (900 samples) & Vietnamese Tokenizer/Correlation Analysis | `eval_nlp/sum_eval/`, `eval_nlp/vn_analysis/` |

## Repository Structure
```text
viet-specdecode-vllm/
├── README.md
├── pyproject.toml
├── plugins/
│   └── vllm_deepspec_eagle3/      # vLLM general plugin for DeepSpec Qwen3 EAGLE-3
├── configs/
│   ├── prompts/                   # summarization, math_cot, math_thinking, longctx YAMLs
│   └── serving/                   # env.sh, serve_wrapper.sh, run_turn1/2 scripts, quant_check.py
├── data/
│   ├── scripts/                   # build_datasets.py, validate_frozen.py
│   └── frozen/                    # xlsum (300/64), global-mgsm (250/64/en64), pilot (50), longctx (1K–16K)
├── benchmarks/
│   ├── run_bench.py               # Async OpenAI-compatible benchmark client
│   ├── metrics_scraper.py         # Steady-state [t1, t2] Prometheus scraper
│   ├── manifest.py                # Turn 1/2 manifest & summary aggregator
│   └── build_longctx.py           # 1K/4K/8K/16K Vietnamese context builder
├── profiling/
│   ├── run_nsys.sh                # Nsight Systems capture wrapper
│   ├── run_turn2_nsys.sh          # Turn 2 8-point Nsight runner
│   ├── parse_nsys_sqlite.py       # Export .nsys-rep SQLite -> step & hardware CSVs
│   ├── step_breakdown.csv         # Measured Draft / Verify / CPU overhead (8 points)
│   └── hw_bottleneck.csv          # Measured DRAM BW%, Tensor Core%, GEMM/Attn (8 points)
├── eval_nlp/
│   ├── exact_match/               # Part 3A: token-level lossless exact match
│   ├── math_eval/                 # Part 3B: Pass@1, CJK leakage, repetition loop (VI & EN-64)
│   ├── sum_eval/                  # Part 3B: ROUGE-vi & Gemini LLM-as-a-Judge
│   └── vn_analysis/               # Tokenizer fertility & Vietnamese tau correlation
├── analysis/
│   └── system_plots/              # plot_step1.py, plot_step2.py, plot_nsys.py, plot_pareto.py + tables
├── results/
│   ├── run_manifest.csv           # Full manifest of all A100 runs
│   ├── system_summary.csv         # Aggregated latency/throughput/speedup metrics
│   ├── raw/                       # Compressed per-run outputs ({config_id}.jsonl.gz)
│   ├── eval/                      # Part 3A/3B eval CSVs, audits, and VN analysis tables
│   └── figures/                   # Final ACL vector .pdf & 300-DPI .png figures
├── demo_app/
│   ├── app.py                     # 2-tab Streamlit app (real vLLM usage/metrics + dashboard)
│   ├── client.py                  # Frozen dataset/prompt loader, payload builder & 14 plot labels
│   ├── mock_server.py             # Local 2-port OpenAI-compatible mock server
│   ├── video_script.md            # 2–3 min live A100 Demo script & shot list
│   ├── video_subtitles.srt        # Synchronized Vietnamese subtitles for Demo Video
│   └── README.md
├── paper/
│   ├── acl_en/                    # English ACL LaTeX source (acl.sty, acl_natbib.bst, custom.bib)
│   ├── acl_vi/                    # Vietnamese XeLaTeX ACL translation (acl.sty, acl_natbib.bst)
│   └── slides/                    # Marp Markdown + XeLaTeX Beamer slides (20 slides total)
├── tests/                         # Pytest suites across TV1–TV5 modules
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
4. **Compile ACL Paper PDFs (Overleaf or TeX Live):**
   - `paper/acl_en/main.tex` (`pdfLaTeX`, `acl.sty` + `acl_natbib.bst` included).
   - `paper/acl_vi/main.tex` (`XeLaTeX`, `acl.sty` + `acl_natbib.bst` included).

## Collaboration Rules
- Sync with `git pull origin main` before starting new work; never commit directly to `main`.
- Always verify `git config user.email` matches your GitHub account email and pass the Section 8 PR checklist in `docs/SCHEMA_CONTRACT.md`.
- All text files must use **UTF-8**, **LF (`\n`)** line endings, and **Unicode NFC** normalization for Vietnamese text.
