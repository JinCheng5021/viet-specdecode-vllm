"""Giao diện Streamlit cho demo Speculative Decoding tiếng Việt trên Qwen3-8B & vLLM.

- Tab 1: So sánh streaming song song 2 cột (Baseline vs. Speculative Decoding) với cờ
  enable_thinking=False tường minh và đồng hồ đo TTFT, TPOT, tok/s, tổng thời gian,
  Speedup và tau.
- Tab 2: Dashboard tự động nạp biểu đồ Bước 1/2/3 và bảng số liệu CSV thật từ repo.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx
import pandas as pd
import streamlit as st

# Đảm bảo chạy trực tiếp `streamlit run demo_app/app.py` vẫn import được demo_app.client
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo_app.client import (  # noqa: E402
    STEP1_EXPECTED_PLOTS,
    TASK_CONFIG,
    StreamStats,
    build_chat_payload,
    collect_csv_files,
    collect_plot_files,
    compute_step1_highlights,
    format_user_prompt,
    group_csv_files,
    group_plot_files,
    load_frozen_samples,
    load_prompt_config,
    parse_prom_metric,
    plot_caption,
)


async def _read_spec_counters(client: httpx.AsyncClient, base_url: str) -> tuple[float, float] | None:
    try:
        resp = await client.get(f"{base_url.rstrip('/')}/metrics", timeout=2.0)
        if resp.status_code != 200:
            return None
        drafts = parse_prom_metric(resp.text, "vllm:spec_decode_num_drafts_total")
        accepted = parse_prom_metric(resp.text, "vllm:spec_decode_num_accepted_tokens_total")
        if drafts is None or accepted is None:
            return None
        return drafts, accepted
    except httpx.HTTPError:
        return None


async def _stream_one_endpoint(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    stats: StreamStats,
    text_box: Any,
    render_fn: Any,
    is_optimized: bool = False,
) -> None:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    before_spec = await _read_spec_counters(client, base_url) if is_optimized else None
    t_start = time.perf_counter()
    first_token_time: float | None = None
    last_token_time: float | None = None
    final_completion_tokens: int | None = None
    final_metrics: dict[str, Any] | None = None
    last_render = 0.0

    try:
        async with client.stream("POST", url, json=payload, timeout=120.0) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                stats.error = f"HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')[:200]}"
                render_fn()
                return

            async for raw_line in resp.aiter_lines():
                if not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    final_completion_tokens = int(usage["completion_tokens"])
                metrics_obj = chunk.get("metrics")
                if isinstance(metrics_obj, dict):
                    final_metrics = metrics_obj

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if not piece:
                    continue

                now = time.perf_counter()
                if first_token_time is None:
                    first_token_time = now
                    stats.ttft_ms = (first_token_time - t_start) * 1000.0
                last_token_time = now

                stats.text += piece
                if is_optimized:
                    # vLLM streaming gom nhiều token (~tau) vào một SSE chunk khi bật SpecDecode
                    stats.tokens += max(1, len(re.findall(r"\S+", piece)))
                else:
                    stats.tokens += 1
                stats.elapsed_s = now - t_start

                decode_s = max(1e-6, now - first_token_time)
                if stats.tokens > 1:
                    stats.tpot_ms = (decode_s / (stats.tokens - 1)) * 1000.0
                    stats.tok_per_s = (stats.tokens - 1) / decode_s
                else:
                    stats.tok_per_s = stats.tokens / max(1e-3, stats.elapsed_s)

                # Giới hạn tần suất vẽ lại (~25fps) để UI không bị giật
                if now - last_render >= 0.04:
                    text_box.markdown(stats.text)
                    render_fn()
                    last_render = now

        stats.elapsed_s = time.perf_counter() - t_start
        if final_completion_tokens is not None and final_completion_tokens > 0:
            stats.tokens = final_completion_tokens

        mean_itl_ms = final_metrics.get("mean_itl_ms") if final_metrics else None
        if isinstance(mean_itl_ms, (int, float)) and mean_itl_ms > 0:
            stats.tpot_ms = float(mean_itl_ms)
            stats.tok_per_s = 1000.0 / stats.tpot_ms
            srv_ttft = final_metrics.get("time_to_first_token_ms") if final_metrics else None
            if isinstance(srv_ttft, (int, float)) and srv_ttft >= 0:
                stats.ttft_ms = float(srv_ttft)
        elif first_token_time is not None and stats.tokens > 1:
            decode_s = max(1e-6, (last_token_time or time.perf_counter()) - first_token_time)
            stats.tpot_ms = (decode_s / (stats.tokens - 1)) * 1000.0
            stats.tok_per_s = (stats.tokens - 1) / decode_s

        if is_optimized and before_spec is not None:
            after_spec = await _read_spec_counters(client, base_url)
            if after_spec is not None:
                d_drafts = after_spec[0] - before_spec[0]
                d_acc = after_spec[1] - before_spec[1]
                if d_drafts > 0:
                    stats.tau = 1.0 + (d_acc / d_drafts)
        if is_optimized and stats.tau is None and final_metrics:
            spec_obj = final_metrics.get("speculative_decoding")
            if isinstance(spec_obj, dict):
                srv_tau = spec_obj.get("mean_acceptance_length")
                if isinstance(srv_tau, (int, float)) and srv_tau > 0:
                    stats.tau = float(srv_tau)

        text_box.markdown(stats.text or "_Không có nội dung trả về._")
        render_fn()
    except httpx.HTTPError as exc:
        stats.error = f"Lỗi kết nối tới {base_url}: {exc}"
        render_fn()


def _render_metrics_panel(
    container: Any,
    stats: StreamStats,
    baseline_stats: StreamStats | None = None,
    is_optimized: bool = False,
) -> None:
    with container.container():
        if stats.error:
            st.error(stats.error)
            return

        ttft_str = f"{stats.ttft_ms:.0f} ms" if stats.ttft_ms is not None else "—"
        tpot_str = f"{stats.tpot_ms:.1f} ms" if stats.tpot_ms is not None else "—"
        tps_str = f"{stats.tok_per_s:.1f} tok/s" if stats.tok_per_s > 0 else "—"
        total_str = f"{stats.elapsed_s:.2f} s" if stats.elapsed_s > 0 else "—"

        r1 = st.columns(3)
        r1[0].metric("Tốc độ sinh", tps_str)
        r1[1].metric("TPOT", tpot_str)
        r1[2].metric("TTFT", ttft_str)

        if is_optimized:
            speedup_str = "—"
            if baseline_stats and baseline_stats.tok_per_s > 0 and stats.tok_per_s > 0:
                speedup_str = f"{stats.tok_per_s / baseline_stats.tok_per_s:.2f}×"
            tau_str = f"{stats.tau:.2f}" if stats.tau is not None else "N/A"
            r2 = st.columns(3)
            r2[0].metric("Tổng thời gian", total_str)
            r2[1].metric("Hệ số tăng tốc", speedup_str)
            r2[2].metric("Độ dài chấp nhận (τ)", tau_str)
        else:
            r2 = st.columns(2)
            r2[0].metric("Tổng thời gian", total_str)
            r2[1].metric("Số mảnh/token", str(stats.tokens))


async def _run_comparison(
    base_url: str,
    opt_url: str,
    base_payload: dict[str, Any],
    opt_payload: dict[str, Any],
    base_text_box: Any,
    opt_text_box: Any,
    base_metrics_box: Any,
    opt_metrics_box: Any,
) -> None:
    base_stats = StreamStats()
    opt_stats = StreamStats()

    def render_both() -> None:
        _render_metrics_panel(base_metrics_box, base_stats, is_optimized=False)
        _render_metrics_panel(
            opt_metrics_box, opt_stats, baseline_stats=base_stats, is_optimized=True
        )

    async with httpx.AsyncClient() as client:
        await asyncio.gather(
            _stream_one_endpoint(
                client=client,
                base_url=base_url,
                payload=base_payload,
                stats=base_stats,
                text_box=base_text_box,
                render_fn=render_both,
                is_optimized=False,
            ),
            _stream_one_endpoint(
                client=client,
                base_url=opt_url,
                payload=opt_payload,
                stats=opt_stats,
                text_box=opt_text_box,
                render_fn=render_both,
                is_optimized=True,
            ),
        )


def _check_health(url: str) -> tuple[bool, str]:
    try:
        resp = httpx.get(f"{url.rstrip('/')}/health", timeout=2.0)
        if resp.status_code == 200:
            return True, f"Sẵn sàng ({resp.status_code})"
        return False, f"HTTP {resp.status_code}"
    except httpx.HTTPError as exc:
        return False, f"Không kết nối được ({exc.__class__.__name__})"


def _sample_label(sample: dict[str, Any], task_key: str) -> str:
    sid = sample.get("sample_id", "sample")
    lbin = sample.get("length_bin", "")
    preview = sample.get("title") if task_key == "sum" else sample.get("question", "")
    preview_short = str(preview)[:65].replace("\n", " ")
    return f"[{sid} | {lbin}] {preview_short}"


def _render_tab_streaming(
    base_url: str,
    opt_url: str,
    base_model: str,
    opt_model: str,
    temperature: float,
    max_tokens_override: int | None,
) -> None:
    task_name = st.selectbox("Chọn tác vụ tiếng Việt", list(TASK_CONFIG.keys()))
    cfg = TASK_CONFIG[task_name]
    task_key = cfg["task_key"]

    prompt_cfg = load_prompt_config(cfg["prompt_file"])
    samples = load_frozen_samples(cfg["dataset_file"], task_key=task_key)
    labels = [_sample_label(s, task_key) for s in samples]
    selected_idx = st.selectbox(
        "Chọn mẫu từ tập dữ liệu đóng băng (`data/frozen/`)",
        range(len(samples)),
        format_func=lambda i: labels[i],
    )
    sample = samples[selected_idx]

    default_user_prompt = format_user_prompt(sample, prompt_cfg)
    system_prompt = str(prompt_cfg.get("system", ""))
    user_prompt = st.text_area(
        "Prompt gửi vào mô hình (có thể chỉnh sửa)",
        value=default_user_prompt,
        height=170,
        key=f"prompt_{task_key}_{sample.get('sample_id')}",
    )

    ref_text = (
        sample.get("reference_summary") if task_key == "sum" else sample.get("ground_truth_num")
    )
    if ref_text:
        with st.expander("Xem đáp án / tóm tắt tham chiếu"):
            st.write(ref_text)

    run_clicked = st.button("Chạy so sánh song song", type="primary", use_container_width=True)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.subheader("Qwen3-8B Gốc (Baseline)")
        base_text_box = st.empty()
        base_metrics_box = st.empty()
    with col_right:
        st.subheader("Speculative Decoding tối ưu")
        opt_text_box = st.empty()
        opt_metrics_box = st.empty()

    if run_clicked:
        if not user_prompt.strip():
            st.warning("Vui lòng nhập nội dung prompt trước khi chạy.")
            return
        max_toks = max_tokens_override or int(
            prompt_cfg.get("recommended_max_tokens", cfg["default_max_tokens"])
        )
        base_payload = build_chat_payload(
            model_name=base_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_toks,
            enable_thinking=False,
        )
        opt_payload = build_chat_payload(
            model_name=opt_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_toks,
            enable_thinking=False,
        )
        asyncio.run(
            _run_comparison(
                base_url=base_url,
                opt_url=opt_url,
                base_payload=base_payload,
                opt_payload=opt_payload,
                base_text_box=base_text_box,
                opt_text_box=opt_text_box,
                base_metrics_box=base_metrics_box,
                opt_metrics_box=opt_metrics_box,
            )
        )
    else:
        base_text_box.info("Nhấn **Chạy so sánh song song** để xem tốc độ sinh chữ trực tiếp.")
        opt_text_box.info("Nhấn **Chạy so sánh song song** để xem hệ số tăng tốc Speculative Decoding.")


def _render_tab_dashboard() -> None:
    highlights = compute_step1_highlights()
    if highlights:
        st.subheader("Tóm tắt nhanh kết quả Bước 1 (BF16 trên A100-40GB)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tăng tốc Toán cao nhất (B=1)", highlights.get("best_math", "—"))
        k2.metric("Tăng tốc Tóm tắt cao nhất (B=1)", highlights.get("best_sum", "—"))
        k3.metric("Pass@1 Toán (BF16 Baseline)", highlights.get("math_pass1", "—"))
        k4.metric("Gemini Judge Tóm tắt (BF16)", highlights.get("sum_judge", "—"))
        st.divider()

    st.subheader("Biểu đồ thực nghiệm (`results/figures/` & `analysis/system_plots/`)")
    png_files = collect_plot_files()

    if png_files:
        for group_name, paths in group_plot_files(png_files).items():
            st.markdown(f"#### {group_name}")
            for idx in range(0, len(paths), 2):
                cols = st.columns(2, gap="medium")
                for col_idx, img_path in enumerate(paths[idx : idx + 2]):
                    with cols[col_idx]:
                        st.image(
                            str(img_path),
                            caption=plot_caption(img_path),
                            use_container_width=True,
                        )
    else:
        st.info(
            "Chưa có file ảnh `.png` trong `results/figures/` (đang chờ Sơn chạy "
            "`analysis/system_plots/plot_step1.py` đẩy hình Bước 1 lên repo). "
            "Khi có ảnh, giao diện sẽ tự động hiển thị theo từng bước:"
        )
        cols = st.columns(len(STEP1_EXPECTED_PLOTS))
        for col, (stem, desc) in zip(cols, STEP1_EXPECTED_PLOTS):
            col.markdown(f"**`{stem}.png`**\n\n{desc}")

    st.divider()
    st.subheader("Bảng số liệu thật trên repo (`results/`)")
    csv_files = collect_csv_files()

    if csv_files:
        grouped = group_csv_files(csv_files)
        sub_tabs = st.tabs(list(grouped.keys()))
        for sub_tab, (_, paths) in zip(sub_tabs, grouped.items()):
            with sub_tab:
                for csv_path in paths:
                    rel = csv_path.relative_to(REPO_ROOT).as_posix()
                    with st.expander(f"`{rel}`", expanded=(csv_path.name == "system_summary.csv")):
                        try:
                            df = pd.read_csv(csv_path)
                            st.dataframe(df, use_container_width=True)
                        except Exception as exc:
                            st.warning(f"Không đọc được `{rel}`: {exc}")
    else:
        st.caption(
            "Chưa có file CSV tổng hợp — bảng số liệu sẽ tự hiển thị khi nhóm cập nhật "
            "`results/system_summary.csv` hoặc `results/eval/*.csv`."
        )


def main() -> None:
    st.set_page_config(
        page_title="Speculative Decoding Tiếng Việt — Qwen3-8B & vLLM",
        layout="wide",
    )
    st.title("Speculative Decoding tiếng Việt trên Qwen3-8B & vLLM")
    st.caption(
        "So sánh trực tiếp tốc độ sinh chữ thời gian thực (tắt thinking mặc định cho Qwen3-8B) "
        "và tổng hợp kết quả thực nghiệm."
    )

    with st.sidebar:
        st.header("Cấu hình Endpoint")
        base_url = st.text_input("URL Baseline Server", value="http://127.0.0.1:8001")
        opt_url = st.text_input("URL Optimized Server", value="http://127.0.0.1:8002")
        base_model = st.text_input("Model ID Baseline", value="Qwen/Qwen3-8B")
        opt_model = st.text_input("Model ID Optimized", value="Qwen/Qwen3-8B")
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        use_custom_max = st.checkbox("Tùy chỉnh max_tokens", value=False)
        max_tokens_override = (
            int(st.number_input("Max tokens", min_value=64, max_value=2048, value=384, step=64))
            if use_custom_max
            else None
        )

        if st.button("Kiểm tra kết nối 2 server", use_container_width=True):
            ok_b, msg_b = _check_health(base_url)
            ok_o, msg_o = _check_health(opt_url)
            st.write(f"Baseline: {'OK' if ok_b else 'ERR'} — {msg_b}")
            st.write(f"Optimized: {'OK' if ok_o else 'ERR'} — {msg_o}")

        st.divider()
        st.caption("Mặc định truyền `enable_thinking: False` cho cả 2 server vLLM.")
        st.caption("Chạy local không cần GPU: `python demo_app/mock_server.py`")

    tab1, tab2 = st.tabs(["So sánh trực tiếp song song", "Bảng tổng hợp kết quả nghiên cứu"])
    with tab1:
        _render_tab_streaming(
            base_url=base_url,
            opt_url=opt_url,
            base_model=base_model,
            opt_model=opt_model,
            temperature=temperature,
            max_tokens_override=max_tokens_override,
        )
    with tab2:
        _render_tab_dashboard()


if __name__ == "__main__":
    main()
