"""Parse Nsight Systems SQLite exports into clean CSV tables for Step 2 analysis.

Implements the exact CSV schemas and consistency checks required by
`docs/SCHEMA_CONTRACT.md` (Section 6.1, 6.2, and 8):
  - `profiling/step_breakdown.csv`
  - `profiling/hw_bottleneck.csv`

Verified against `nsys 2026.2.1.210` (`--gpu-metrics-set=ga100`) and
`vllm 0.34.0` (`VLLM_NVTX_SCOPES_FOR_PROFILING=1`).
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

STEP_COLUMNS = [
    "config_id",
    "target_quant",
    "drafter",
    "k_mode",
    "batch_size",
    "context_len",
    "cuda_graph",
    "trace_mode",
    "draft_ms",
    "verify_ms",
    "cpu_overhead_ms",
    "total_step_ms",
    "n_steps_measured",
]

HW_COLUMNS = [
    "config_id",
    "target_quant",
    "drafter",
    "k_mode",
    "batch_size",
    "context_len",
    "cuda_graph",
    "trace_mode",
    "dram_bw_pct",
    "sm_active_pct",
    "tensor_core_pct",
    "gemm_ms",
    "attn_ms",
    "other_kernel_ms",
]

VALID_TRACE_MODES = ("node_only", "graph_only", "split_graph_node")

ATTN_PATTERNS = (
    "flash_fwd",
    "flash_attn",
    "fmha",
    "sdpa",
    "unified_attention",
    "triton_attention",
    "paged_attention",
    "reshape_and_cache",
    "flashinfer",
)

GEMM_PATTERNS = (
    "gemm",
    "gemv",
    "cutlass",
    "cublas",
    "marlin",
    "scaled_mm",
    "nvjet",
    "splitkreduce",
    "wmma",
    "mma_",
    "tensorop",
)

DRAFT_EAGER_MARKERS = (
    "prepare_dflash",
    "dflash_",
    "dspark_",
    "eagle_",
    "propose",
)

VERIFY_EAGER_MARKERS = (
    "gather_draft_sampled",
    "combine_sampled_and_draft",
    "rejection",
    "resample",
    "local_logits_stats",
    "num_sampled_and_rejected",
    "post_update",
    "insert_resampled",
    "gather_block_tables",
    "compute_slot_mappings",
)

_BATCH_RE = re.compile(r"^b(\d+)$")


@dataclass(frozen=True)
class RunMetadata:
    """Metadata fields shared across step_breakdown.csv and hw_bottleneck.csv."""

    config_id: str
    target_quant: str
    drafter: str
    k_mode: str
    batch_size: int
    context_len: str
    cuda_graph: str
    trace_mode: str


@dataclass(frozen=True)
class KernelRecord:
    """Single row from `CUPTI_ACTIVITY_KIND_KERNEL` joined with `StringIds`."""

    start: int
    end: int
    short_name: str
    demangled_name: str
    graph_id: int | None

    @property
    def duration_ns(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True)
class GraphTraceRecord:
    """Single row from `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`."""

    start: int
    end: int
    graph_id: int | None

    @property
    def duration_ns(self) -> int:
        return max(0, self.end - self.start)


@dataclass(frozen=True)
class GraphGroupStats:
    """Aggregated statistics for one CUDA graphId."""

    graph_id: int | None
    kernel_count: int
    total_ns: int
    sample_names: tuple[str, ...]


@dataclass(frozen=True)
class TimelineSummary:
    """Window bounds and GPU busy duration extracted from a trace SQLite."""

    t_start: int
    t_end: int
    span_ns: int
    gpu_busy_ns: int
    n_steps: int
    step_source: str


def parse_config_id(config_id: str, trace_mode: str) -> RunMetadata:
    """Parse an 8-segment `SCHEMA_CONTRACT.md` `config_id` string."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(
            f"config_id must have 8 '__'-separated segments, got {len(parts)}: {config_id!r}"
        )
    target_quant, drafter, k_mode, batch_seg, ctx_seg, cg_seg, _, _ = parts
    batch_match = _BATCH_RE.match(batch_seg)
    if not batch_match:
        raise ValueError(f"Invalid batch segment {batch_seg!r} in config_id {config_id!r}")
    if not ctx_seg.startswith("ctx") or len(ctx_seg) <= 3:
        raise ValueError(f"Invalid context segment {ctx_seg!r} in config_id {config_id!r}")
    if cg_seg == "cg":
        cuda_graph = "true"
    elif cg_seg == "eager":
        cuda_graph = "false"
    else:
        raise ValueError(f"Invalid cuda_graph segment {cg_seg!r}; expected 'cg' or 'eager'")

    return RunMetadata(
        config_id=config_id,
        target_quant=target_quant,
        drafter=drafter,
        k_mode=k_mode,
        batch_size=int(batch_match.group(1)),
        context_len=ctx_seg[3:],
        cuda_graph=cuda_graph,
        trace_mode=trace_mode,
    )


def merge_intervals_ns(intervals: list[tuple[int, int]]) -> int:
    """Return total covered nanoseconds after merging overlapping intervals."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0
    valid.sort()
    cur_s, cur_e = valid[0]
    total = 0
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def get_tables(conn: sqlite3.Connection) -> set[str]:
    """Return all table names present in the SQLite database."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row[0] for row in rows}


def detect_n_steps(
    conn: sqlite3.Connection,
    tables: set[str],
    expected_steps: int,
    override_steps: int | None,
) -> tuple[int, str]:
    """Detect measured decode steps via vLLM NVTX scopes or explicit fallback."""
    if override_steps is not None:
        if override_steps <= 0:
            raise ValueError(f"--n-steps must be positive, got {override_steps}")
        return override_steps, "cli"

    if "NVTX_EVENTS" in tables and "StringIds" in tables:
        cnt = conn.execute(
            """
            SELECT COUNT(*)
            FROM NVTX_EVENTS n
            LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL
              AND n.end > n.start
              AND COALESCE(n.text, s.value, '') LIKE 'execute_context%'
            """
        ).fetchone()[0]
        if cnt and int(cnt) > 0:
            return int(cnt), "nvtx:execute_context"

    if expected_steps <= 0:
        raise ValueError(f"--expected-steps must be positive, got {expected_steps}")
    return expected_steps, "default"


def load_kernels(conn: sqlite3.Connection, tables: set[str]) -> list[KernelRecord]:
    """Load CUDA kernel records joined with `StringIds`."""
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return []
    has_strings = "StringIds" in tables
    cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    graph_expr = "k.graphId" if "graphId" in cols else "NULL"
    if has_strings:
        sql = f"""
            SELECT
                k.start,
                k.end,
                COALESCE(sn.value, CAST(k.shortName AS TEXT), ''),
                COALESCE(dn.value, ''),
                {graph_expr}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds sn ON k.shortName = sn.id
            LEFT JOIN StringIds dn ON k.demangledName = dn.id
            ORDER BY k.start ASC
        """
    else:
        sql = f"""
            SELECT k.start, k.end, CAST(k.shortName AS TEXT), '', {graph_expr}
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            ORDER BY k.start ASC
        """
    return [
        KernelRecord(int(s), int(e), str(sn), str(dn), int(gid) if gid is not None else None)
        for s, e, sn, dn, gid in conn.execute(sql)
    ]


def load_graph_traces(conn: sqlite3.Connection, tables: set[str]) -> list[GraphTraceRecord]:
    """Load graph-level GPU spans when `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` is present."""
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" not in tables:
        return []
    cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_GRAPH_TRACE)")}
    graph_expr = "graphId" if "graphId" in cols else "NULL"
    sql = f"SELECT start, end, {graph_expr} FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE ORDER BY start ASC"
    return [
        GraphTraceRecord(int(s), int(e), int(gid) if gid is not None else None)
        for s, e, gid in conn.execute(sql)
    ]


def summarize_timeline(
    kernels: list[KernelRecord],
    graph_traces: list[GraphTraceRecord],
    n_steps: int,
    step_source: str,
    use_graph_traces: bool,
) -> TimelineSummary:
    """Compute window `[t_start, t_end]` and non-overlapping GPU busy time."""
    intervals: list[tuple[int, int]] = [(k.start, k.end) for k in kernels if k.end > k.start]
    if use_graph_traces or not intervals:
        intervals.extend((g.start, g.end) for g in graph_traces if g.end > g.start)
    if not intervals:
        raise ValueError("No GPU kernel or graph-trace intervals found in SQLite trace.")
    t_start = min(s for s, _ in intervals)
    t_end = max(e for _, e in intervals)
    return TimelineSummary(
        t_start=t_start,
        t_end=t_end,
        span_ns=t_end - t_start,
        gpu_busy_ns=merge_intervals_ns(intervals),
        n_steps=n_steps,
        step_source=step_source,
    )


def group_kernels_by_graph_id(kernels: list[KernelRecord]) -> list[GraphGroupStats]:
    """Group kernel durations and sample names by `graphId`, sorted descending."""
    buckets: dict[int | None, dict[str, object]] = {}
    for k in kernels:
        entry = buckets.get(k.graph_id)
        if entry is None:
            entry = {"count": 0, "total_ns": 0, "names": {}}
            buckets[k.graph_id] = entry
        entry["count"] = int(entry["count"]) + 1
        entry["total_ns"] = int(entry["total_ns"]) + k.duration_ns
        names: dict[str, int] = entry["names"]  # type: ignore[assignment]
        names[k.short_name] = names.get(k.short_name, 0) + k.duration_ns

    groups = []
    for gid, entry in buckets.items():
        names = entry["names"]  # type: ignore[assignment]
        top_names = tuple(
            n for n, _ in sorted(names.items(), key=lambda kv: kv[1], reverse=True)[:4]
        )
        groups.append(
            GraphGroupStats(
                graph_id=gid,
                kernel_count=int(entry["count"]),
                total_ns=int(entry["total_ns"]),
                sample_names=top_names,
            )
        )
    groups.sort(key=lambda g: g.total_ns, reverse=True)
    return groups


def classify_eager_kernel(kernel: KernelRecord) -> str:
    """Attribute a non-graphed kernel (`graphId is None`) to `'draft'` or `'verify'`."""
    full = f"{kernel.short_name} {kernel.demangled_name}".lower()
    if any(marker in full for marker in VERIFY_EAGER_MARKERS):
        return "verify"
    if any(marker in full for marker in DRAFT_EAGER_MARKERS):
        return "draft"
    return "verify"


def resolve_graph_roles(
    graph_ids: set[int],
    totals_by_gid: dict[int, int],
    target_ids_override: set[int] | None,
    draft_ids_override: set[int] | None,
) -> tuple[set[int], set[int]]:
    """Assign each non-null CUDA `graphId` to Target Verify vs. Draft."""
    if target_ids_override is not None and draft_ids_override is not None:
        overlap = target_ids_override & draft_ids_override
        if overlap:
            raise ValueError(f"Overlapping target/draft graph IDs: {sorted(overlap)}")
        return target_ids_override, draft_ids_override
    if target_ids_override is not None:
        return target_ids_override, graph_ids - target_ids_override
    if draft_ids_override is not None:
        return graph_ids - draft_ids_override, draft_ids_override
    if not graph_ids:
        return set(), set()

    largest_gid = max(graph_ids, key=lambda gid: totals_by_gid.get(gid, 0))
    return {largest_gid}, graph_ids - {largest_gid}


def attribute_draft_verify(
    meta: RunMetadata,
    kernels: list[KernelRecord],
    graph_traces: list[GraphTraceRecord],
    gpu_busy_step_ms: float,
    target_ids_override: set[int] | None,
    draft_ids_override: set[int] | None,
    baseline_verify_ms: float | None,
) -> tuple[float, float]:
    """Split GPU busy step time into `(draft_ms, verify_ms)` summing to `gpu_busy_step_ms`."""
    if meta.drafter == "base":
        return 0.0, gpu_busy_step_ms

    if meta.trace_mode == "graph_only" and graph_traces:
        totals_by_gid: dict[int, int] = {}
        for g in graph_traces:
            if g.graph_id is not None:
                totals_by_gid[g.graph_id] = totals_by_gid.get(g.graph_id, 0) + g.duration_ns
        target_gids, draft_gids = resolve_graph_roles(
            set(totals_by_gid), totals_by_gid, target_ids_override, draft_ids_override
        )
        draft_ns = sum(g.duration_ns for g in graph_traces if g.graph_id in draft_gids)
        verify_ns = sum(g.duration_ns for g in graph_traces if g.graph_id in target_gids)
        for k in kernels:
            if classify_eager_kernel(k) == "draft":
                draft_ns += k.duration_ns
            else:
                verify_ns += k.duration_ns
        total_raw = draft_ns + verify_ns
        if total_raw > 0:
            draft_ms = gpu_busy_step_ms * (draft_ns / total_raw)
            return draft_ms, gpu_busy_step_ms - draft_ms

    graphed_gids = {k.graph_id for k in kernels if k.graph_id is not None}
    if graphed_gids:
        totals_by_gid = {}
        for k in kernels:
            if k.graph_id is not None:
                totals_by_gid[k.graph_id] = totals_by_gid.get(k.graph_id, 0) + k.duration_ns
        target_gids, draft_gids = resolve_graph_roles(
            graphed_gids, totals_by_gid, target_ids_override, draft_ids_override
        )
        draft_ns = 0
        verify_ns = 0
        for k in kernels:
            if k.graph_id is not None:
                if k.graph_id in draft_gids:
                    draft_ns += k.duration_ns
                else:
                    verify_ns += k.duration_ns
            elif classify_eager_kernel(k) == "draft":
                draft_ns += k.duration_ns
            else:
                verify_ns += k.duration_ns
        total_raw = draft_ns + verify_ns
        if total_raw > 0:
            draft_ms = gpu_busy_step_ms * (draft_ns / total_raw)
            return draft_ms, gpu_busy_step_ms - draft_ms

    if baseline_verify_ms is not None:
        verify_ms = min(gpu_busy_step_ms, max(0.0, baseline_verify_ms))
        return max(0.0, gpu_busy_step_ms - verify_ms), verify_ms

    print(
        f"WARNING: No CUDA graphId found for eager spec-decode run {meta.config_id}; "
        "pass --baseline-verify-ms to isolate draft vs. verify cleanly.",
        file=sys.stderr,
    )
    draft_ns = sum(k.duration_ns for k in kernels if classify_eager_kernel(k) == "draft")
    verify_ns = sum(k.duration_ns for k in kernels if classify_eager_kernel(k) != "draft")
    total_raw = draft_ns + verify_ns
    if total_raw <= 0:
        return 0.0, gpu_busy_step_ms
    draft_ms = gpu_busy_step_ms * (draft_ns / total_raw)
    return draft_ms, gpu_busy_step_ms - draft_ms


def classify_kernel_category(kernel: KernelRecord) -> str:
    """Classify a GPU kernel into `'gemm'`, `'attn'`, or `'other'`."""
    full = f"{kernel.short_name} {kernel.demangled_name}".lower()
    if any(pat in full for pat in ATTN_PATTERNS):
        return "attn"
    if any(pat in full for pat in GEMM_PATTERNS):
        return "gemm"
    return "other"


def compute_kernel_category_ms(
    kernels: list[KernelRecord],
    gpu_busy_step_ms: float,
) -> tuple[float, float, float]:
    """Compute `(gemm_ms, attn_ms, other_kernel_ms)` scaled to `gpu_busy_step_ms`."""
    totals = {"gemm": 0, "attn": 0, "other": 0}
    for k in kernels:
        totals[classify_kernel_category(k)] += k.duration_ns
    raw_sum = totals["gemm"] + totals["attn"] + totals["other"]
    if raw_sum <= 0:
        return 0.0, 0.0, gpu_busy_step_ms
    gemm_ms = gpu_busy_step_ms * (totals["gemm"] / raw_sum)
    attn_ms = gpu_busy_step_ms * (totals["attn"] / raw_sum)
    other_ms = max(0.0, gpu_busy_step_ms - gemm_ms - attn_ms)
    return gemm_ms, attn_ms, other_ms


def extract_gpu_metrics(
    conn: sqlite3.Connection,
    tables: set[str],
    t_start: int,
    t_end: int,
    allow_missing: bool,
) -> tuple[dict[str, float], dict[str, tuple[int, float, int, float]]]:
    """Query `GPU_METRICS` strictly inside `[t_start, t_end]` plus unfiltered comparison."""
    if "GPU_METRICS" not in tables or "TARGET_INFO_GPU_METRICS" not in tables:
        if allow_missing:
            return {"dram_bw_pct": 0.0, "sm_active_pct": 0.0, "tensor_core_pct": 0.0}, {}
        raise ValueError("SQLite trace lacks GPU_METRICS / TARGET_INFO_GPU_METRICS tables.")

    metric_defs = conn.execute(
        "SELECT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
    ).fetchall()
    window_avgs: dict[str, tuple[int, float, int, float]] = {}
    for type_id, metric_id, name in metric_defs:
        w_cnt, w_avg = conn.execute(
            """
            SELECT COUNT(value), AVG(value)
            FROM GPU_METRICS
            WHERE typeId = ? AND metricId = ? AND timestamp BETWEEN ? AND ?
            """,
            (type_id, metric_id, t_start, t_end),
        ).fetchone()
        r_cnt, r_avg = conn.execute(
            """
            SELECT COUNT(value), AVG(value)
            FROM GPU_METRICS
            WHERE typeId = ? AND metricId = ?
            """,
            (type_id, metric_id),
        ).fetchone()
        window_avgs[str(name)] = (
            int(w_cnt or 0),
            float(w_avg or 0.0),
            int(r_cnt or 0),
            float(r_avg or 0.0),
        )

    def lookup(exact_name: str) -> float | None:
        entry = window_avgs.get(exact_name)
        if entry is None or entry[0] == 0:
            return None
        return entry[1]

    dram_read = lookup("DRAM Read Bandwidth [Throughput %]")
    dram_write = lookup("DRAM Write Bandwidth [Throughput %]")
    sm_active = lookup("SMs Active [Throughput %]")
    tensor_active = lookup("Tensor Active [Throughput %]")

    missing = [
        lbl
        for lbl, val in [
            ("DRAM Read Bandwidth [Throughput %]", dram_read),
            ("DRAM Write Bandwidth [Throughput %]", dram_write),
            ("SMs Active [Throughput %]", sm_active),
            ("Tensor Active [Throughput %]", tensor_active),
        ]
        if val is None
    ]
    if missing and not allow_missing:
        raise ValueError(
            f"Missing non-empty GA100 GPU_METRICS inside [{t_start}, {t_end}]: {missing}"
        )

    summary = {
        "dram_bw_pct": (dram_read or 0.0) + (dram_write or 0.0),
        "sm_active_pct": sm_active or 0.0,
        "tensor_core_pct": tensor_active or 0.0,
    }
    return summary, window_avgs


def upsert_csv_row(csv_path: Path, columns: list[str], row: dict[str, str]) -> None:
    """Insert or replace a single `config_id` row in a UTF-8 LF CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, str]] = []
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                raise ValueError(
                    f"Existing CSV {csv_path} header {reader.fieldnames} != expected {columns}"
                )
            existing_rows = [r for r in reader if r.get("config_id") != row["config_id"]]

    existing_rows.append(row)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(existing_rows)


def print_inspection_report(
    meta: RunMetadata,
    timeline: TimelineSummary,
    kernels: list[KernelRecord],
    groups: list[GraphGroupStats],
    gpu_summary: dict[str, float],
    window_avgs: dict[str, tuple[int, float, int, float]],
    step_row: dict[str, str],
    hw_row: dict[str, str],
) -> None:
    """Print detailed verification output for `--inspect`."""
    print(f"=== Inspect: {meta.config_id} ({meta.trace_mode}) ===")
    print(
        f"Window: [{timeline.t_start}, {timeline.t_end}] ns | "
        f"span={timeline.span_ns / 1e6:.3f} ms | gpu_busy={timeline.gpu_busy_ns / 1e6:.3f} ms | "
        f"n_steps={timeline.n_steps} (source={timeline.step_source})"
    )

    if groups:
        print("Kernel groups by graphId:")
        for g in groups:
            ms_step = g.total_ns / 1e6 / timeline.n_steps
            print(
                f"  graphId={str(g.graph_id):>5s} | {g.kernel_count:6d} kernels "
                f"({g.kernel_count / timeline.n_steps:6.1f}/step) | {ms_step:7.3f} ms/step | "
                f"top={', '.join(g.sample_names[:3])}"
            )

    agg: dict[tuple[str, str, str], list[int]] = {}
    for k in kernels:
        key = (k.short_name, k.demangled_name, classify_kernel_category(k))
        if key not in agg:
            agg[key] = [0, 0]
        agg[key][0] += 1
        agg[key][1] += k.duration_ns
    top_kernels = sorted(agg.items(), key=lambda kv: kv[1][1], reverse=True)[:15]
    print("Top 15 kernels (shortName | category | demangledName):")
    for (sn, dn, cat), (cnt, dur_ns) in top_kernels:
        print(
            f"  {cnt:5d}x | {dur_ns / 1e6:7.3f} ms | [{cat:5s}] {sn[:55]} | {dn[:90]}"
        )

    if window_avgs:
        print("GA100 GPU_METRICS (windowed [t_start, t_end] vs. unfiltered):")
        for mname in (
            "GR Active [Throughput %]",
            "SMs Active [Throughput %]",
            "Tensor Active [Throughput %]",
            "DRAM Read Bandwidth [Throughput %]",
            "DRAM Write Bandwidth [Throughput %]",
        ):
            if mname in window_avgs:
                wc, wa, rc, ra = window_avgs[mname]
                print(f"  {mname:40s} | win={wa:6.2f}% (n={wc}) | raw={ra:6.2f}% (n={rc})")
        print(
            f"  => dram_bw_pct={gpu_summary['dram_bw_pct']:.2f}%, "
            f"sm_active_pct={gpu_summary['sm_active_pct']:.2f}%, "
            f"tensor_core_pct={gpu_summary['tensor_core_pct']:.2f}%"
        )

    print("step_breakdown.csv row:", step_row)
    print("hw_bottleneck.csv  row:", hw_row)


def parse_id_list(raw: str | None) -> set[int] | None:
    """Parse a comma-separated list of integer CUDA graphIds."""
    if not raw:
        return None
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse Nsight Systems SQLite traces into step_breakdown.csv and hw_bottleneck.csv."
    )
    parser.add_argument("--sqlite", required=True, type=Path, help="Path to main .sqlite export.")
    parser.add_argument(
        "--graph-sqlite",
        type=Path,
        default=None,
        help="Optional --cuda-graph-trace=graph .sqlite when --trace-mode split_graph_node.",
    )
    parser.add_argument(
        "--config-id",
        required=True,
        help="8-segment SCHEMA_CONTRACT config_id (e.g. bf16__dspark__k7__b1__ctxstd__cg__t0__prof).",
    )
    parser.add_argument(
        "--trace-mode",
        choices=VALID_TRACE_MODES,
        default="node_only",
        help="Capture mode (default: node_only).",
    )
    parser.add_argument("--expected-steps", type=int, default=40, help="Fallback step count if NVTX absent.")
    parser.add_argument("--n-steps", type=int, default=None, help="Explicit step count override.")
    parser.add_argument("--target-graph-ids", default=None, help="Comma-separated Target graphId overrides.")
    parser.add_argument("--draft-graph-ids", default=None, help="Comma-separated Draft graphId overrides.")
    parser.add_argument(
        "--baseline-verify-ms",
        type=float,
        default=None,
        help="Optional Target-only GPU busy ms/step for eager SpecDecode runs without graphId.",
    )
    parser.add_argument("--allow-missing-gpu-metrics", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Print detailed breakdown and kernel inspection.")
    parser.add_argument("--write-csv", action="store_true", help="Upsert rows into output CSV files.")
    parser.add_argument(
        "--step-csv",
        type=Path,
        default=Path("profiling/step_breakdown.csv"),
        help="Output path for step_breakdown.csv.",
    )
    parser.add_argument(
        "--hw-csv",
        type=Path,
        default=Path("profiling/hw_bottleneck.csv"),
        help="Output path for hw_bottleneck.csv.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    meta = parse_config_id(args.config_id, args.trace_mode)
    target_override = parse_id_list(args.target_graph_ids)
    draft_override = parse_id_list(args.draft_graph_ids)

    with sqlite3.connect(args.sqlite) as conn:
        tables = get_tables(conn)
        n_steps, step_source = detect_n_steps(conn, tables, args.expected_steps, args.n_steps)
        kernels = load_kernels(conn, tables)
        graph_traces = load_graph_traces(conn, tables)
        timeline = summarize_timeline(
            kernels,
            graph_traces,
            n_steps=n_steps,
            step_source=step_source,
            use_graph_traces=(meta.trace_mode == "graph_only"),
        )
        gpu_summary, window_avgs = extract_gpu_metrics(
            conn,
            tables,
            timeline.t_start,
            timeline.t_end,
            allow_missing=args.allow_missing_gpu_metrics,
        )

    total_step_ms = timeline.span_ns / 1e6 / timeline.n_steps
    gpu_busy_step_ms = timeline.gpu_busy_ns / 1e6 / timeline.n_steps

    if meta.trace_mode == "split_graph_node":
        if args.graph_sqlite is None:
            raise ValueError("--graph-sqlite is required when --trace-mode split_graph_node")
        with sqlite3.connect(args.graph_sqlite) as gconn:
            gtables = get_tables(gconn)
            gn_steps, _ = detect_n_steps(gconn, gtables, args.expected_steps, args.n_steps)
            gkernels = load_kernels(gconn, gtables)
            gtraces = load_graph_traces(gconn, gtables)
            gtimeline = summarize_timeline(
                gkernels, gtraces, n_steps=gn_steps, step_source="graph_sqlite", use_graph_traces=True
            )
            total_step_ms = gtimeline.span_ns / 1e6 / gtimeline.n_steps
            gpu_busy_step_ms = gtimeline.gpu_busy_ns / 1e6 / gtimeline.n_steps

    draft_ms_raw, verify_ms_raw = attribute_draft_verify(
        meta,
        kernels,
        graph_traces,
        gpu_busy_step_ms,
        target_override,
        draft_override,
        args.baseline_verify_ms,
    )
    gemm_ms_raw, attn_ms_raw, other_ms_raw = compute_kernel_category_ms(kernels, gpu_busy_step_ms)

    total_rounded = round(total_step_ms, 4)
    draft_rounded = round(draft_ms_raw, 4)
    verify_rounded = round(verify_ms_raw, 4)
    cpu_rounded = round(max(0.0, total_rounded - draft_rounded - verify_rounded), 4)
    residual = abs(draft_rounded + verify_rounded + cpu_rounded - total_rounded)
    if residual >= 0.05:
        raise RuntimeError(
            f"Step breakdown invariant violated (residual={residual:.4f} ms >= 0.05 ms)"
        )

    gemm_rounded = round(gemm_ms_raw, 4)
    attn_rounded = round(attn_ms_raw, 4)
    other_rounded = round(max(0.0, (draft_rounded + verify_rounded) - gemm_rounded - attn_rounded), 4)

    step_row = {
        "config_id": meta.config_id,
        "target_quant": meta.target_quant,
        "drafter": meta.drafter,
        "k_mode": meta.k_mode,
        "batch_size": str(meta.batch_size),
        "context_len": meta.context_len,
        "cuda_graph": meta.cuda_graph,
        "trace_mode": meta.trace_mode,
        "draft_ms": f"{draft_rounded:.4f}",
        "verify_ms": f"{verify_rounded:.4f}",
        "cpu_overhead_ms": f"{cpu_rounded:.4f}",
        "total_step_ms": f"{total_rounded:.4f}",
        "n_steps_measured": str(timeline.n_steps),
    }

    hw_row = {
        "config_id": meta.config_id,
        "target_quant": meta.target_quant,
        "drafter": meta.drafter,
        "k_mode": meta.k_mode,
        "batch_size": str(meta.batch_size),
        "context_len": meta.context_len,
        "cuda_graph": meta.cuda_graph,
        "trace_mode": meta.trace_mode,
        "dram_bw_pct": f"{gpu_summary['dram_bw_pct']:.2f}",
        "sm_active_pct": f"{gpu_summary['sm_active_pct']:.2f}",
        "tensor_core_pct": f"{gpu_summary['tensor_core_pct']:.2f}",
        "gemm_ms": f"{gemm_rounded:.4f}",
        "attn_ms": f"{attn_rounded:.4f}",
        "other_kernel_ms": f"{other_rounded:.4f}",
    }

    if args.inspect or not args.write_csv:
        groups = group_kernels_by_graph_id(kernels)
        print_inspection_report(
            meta, timeline, kernels, groups, gpu_summary, window_avgs, step_row, hw_row
        )

    if args.write_csv:
        upsert_csv_row(args.step_csv, STEP_COLUMNS, step_row)
        upsert_csv_row(args.hw_csv, HW_COLUMNS, hw_row)
        print(f"Updated {args.step_csv} and {args.hw_csv} for {meta.config_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
