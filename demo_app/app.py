"""Giao diện Web Demo (Streamlit) cho đề tài Speculative Decoding tiếng Việt.

Gồm 2 tab theo đúng đặc tả PROPOSAL.md:
- Tab 1: So sánh trực tiếp song song 2 cột streaming (Baseline vs. Speculative Decoding)
         kèm đồng hồ nhảy chỉ số thời gian thực (tokens/s, TPOT, TTFT, Speedup, tau).
- Tab 2: Dashboard tổng hợp biểu đồ (từ results/figures/) và bảng số liệu nghiên cứu.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = REPO_ROOT / "results" / "figures"
SYSTEM_SUMMARY_CSV = REPO_ROOT / "results" / "system_summary.csv"
EVAL_DIR = REPO_ROOT / "results" / "eval"

SAMPLE_INPUTS: dict[str, dict[str, str]] = {
    "Tóm tắt văn bản (XL-Sum)": {
        "Bản tin kinh tế - công nghệ": (
            "Hãy tóm tắt bài báo sau trong khoảng 3 đến 5 câu tiếng Việt súc tích:\n\n"
            "Trong năm qua, nhiều doanh nghiệp công nghệ tại Việt Nam đã đẩy mạnh ứng dụng "
            "mô hình ngôn ngữ lớn vào hệ thống chăm sóc khách hàng và tra cứu văn bản nội bộ. "
            "Tuy nhiên, chi phí vận hành GPU vẫn là rào cản lớn khi thời gian phản hồi cho các "
            "tác vụ sinh văn bản dài thường bị chậm do nút cổ chai băng thông bộ nhớ."
        ),
        "Bản tin giáo dục - nghiên cứu": (
            "Hãy tóm tắt bài báo sau trong khoảng 3 đến 5 câu tiếng Việt súc tích:\n\n"
            "Các nhóm nghiên cứu Xử lý Ngôn ngữ Tự nhiên đang tập trung tối ưu hóa tốc độ suy "
            "luận cho mô hình đa ngôn ngữ trên tiếng Việt. Do đặc thù dấu thanh và cách tách "
            "từ, câu tiếng Việt thường cần nhiều token hơn tiếng Anh có cùng ý nghĩa, khiến "
            "việc tăng tốc giải mã trở nên đặc biệt cần thiết."
        ),
    },
    "Giải toán suy luận (Global-MGSM)": {
        "Bài toán chuyển sách giữa hai ngăn": (
            "Hãy giải bài toán sau từng bước bằng tiếng Việt và ghi rõ đáp án số cuối cùng:\n\n"
            "Một tủ sách có hai ngăn. Ngăn thứ nhất có 48 quyển sách, ngăn thứ hai có 36 quyển "
            "sách. Nếu chuyển 12 quyển từ ngăn thứ nhất sang ngăn thứ hai thì ngăn thứ hai nhiều "
            "hơn ngăn thứ nhất bao nhiêu quyển sách?"
        ),
        "Bài toán tính quãng đường": (
            "Hãy giải bài toán sau từng bước bằng tiếng Việt và ghi rõ đáp án số cuối cùng:\n\n"
            "Một xe máy đi từ A đến B với vận tốc 40 km/giờ trong 2 giờ đầu, sau đó tăng vận "
            "tốc lên 50 km/giờ và đi thêm 1,5 giờ nữa thì tới B. Tính tổng quãng đường AB."
        ),
    },
}


@dataclass
class StreamStats:
    """Lưu trạng thái và chỉ số đo trực tiếp cho một luồng sinh chữ."""

    text: str = ""
    tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tok_per_s: float = 0.0
    elapsed_s: float = 0.0
    tau: float | None = None
    error: str | None = None


def _parse_prom_metric(metrics_text: str, metric_name: str) -> float | None:
    """Trích xuất giá trị số của một Prometheus counter từ text /metrics."""
    pattern = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)", re.M)
    matches = pattern.findall(metrics_text)
    if not matches:
        return None
    return sum(float(m) for m in matches)


async def _read_spec_counters(client: httpx.AsyncClient, base_url: str) -> tuple[float, float] | None:
    """Đọc tổng số lượt draft và token được chấp nhận từ endpoint /metrics."""
    try:
        resp = await client.get(f"{base_url.rstrip('/')}/metrics", timeout=2.0)
        if resp.status_code != 200:
            return None
        drafts = _parse_prom_metric(resp.text, "vllm:spec_decode_num_drafts_total")
        accepted = _parse_prom_metric(resp.text, "vllm:spec_decode_num_accepted_tokens_total")
        if drafts is None or accepted is None:
            return None
        return drafts, accepted
    except httpx.HTTPError:
        return None


async def _stream_one_endpoint(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    stats: StreamStats,
    text_box: Any,
    metrics_box: Any,
    render_fn: Any,
    is_optimized: bool = False,
) -> None:
    """Gọi OpenAI-compatible streaming API và cập nhật UI theo từng chunk."""
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    before_spec = await _read_spec_counters(client, base_url) if is_optimized else None
    t_start = time.perf_counter()
    first_token_time: float | None = None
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

                stats.text += piece
                stats.tokens += 1
                stats.elapsed_s = now - t_start

                decode_s = max(1e-6, now - first_token_time)
                if stats.tokens > 1:
                    stats.tpot_ms = (decode_s / (stats.tokens - 1)) * 1000.0
                    stats.tok_per_s = (stats.tokens - 1) / decode_s
                else:
                    stats.tok_per_s = stats.tokens / max(1e-3, stats.elapsed_s)

                # Giới hạn tần suất vẽ lại để tránh nghẽn UI Streamlit
                if now - last_render >= 0.04:
                    text_box.markdown(stats.text)
                    render_fn()
                    last_render = now

        if is_optimized and before_spec is not None:
            after_spec = await _read_spec_counters(client, base_url)
            if after_spec is not None:
                d_drafts = after_spec[0] - before_spec[0]
                d_acc = after_spec[1] - before_spec[1]
                if d_drafts > 0:
                    stats.tau = 1.0 + (d_acc / d_drafts)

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
    """Hiển thị hàng đồng hồ chỉ số thời gian thực ngay dưới cột kết quả."""
    with container.container():
        if stats.error:
            st.error(stats.error)
            return

        ttft_str = f"{stats.ttft_ms:.0f} ms" if stats.ttft_ms is not None else "—"
        tpot_str = f"{stats.tpot_ms:.1f} ms" if stats.tpot_ms is not None else "—"
        tps_str = f"{stats.tok_per_s:.1f} tok/s" if stats.tok_per_s > 0 else "—"

        if is_optimized:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Tốc độ sinh", tps_str)
            c2.metric("TPOT", tpot_str)
            c3.metric("TTFT", ttft_str)

            speedup_str = "—"
            if baseline_stats and baseline_stats.tok_per_s > 0 and stats.tok_per_s > 0:
                speedup = stats.tok_per_s / baseline_stats.tok_per_s
                speedup_str = f"{speedup:.2f}×"
            c4.metric("Hệ số tăng tốc", speedup_str)

            tau_str = f"{stats.tau:.2f}" if stats.tau is not None else "N/A"
            c5.metric("Độ dài chấp nhận (τ)", tau_str)
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tốc độ sinh", tps_str)
            c2.metric("TPOT", tpot_str)
            c3.metric("TTFT", ttft_str)
            c4.metric("Số mảnh/token", str(stats.tokens))


async def _run_comparison(
    base_url: str,
    opt_url: str,
    base_model: str,
    opt_model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    base_text_box: Any,
    opt_text_box: Any,
    base_metrics_box: Any,
    opt_metrics_box: Any,
) -> None:
    """Chạy song song 2 request streaming Baseline và Optimized."""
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
                model_name=base_model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stats=base_stats,
                text_box=base_text_box,
                metrics_box=base_metrics_box,
                render_fn=render_both,
                is_optimized=False,
            ),
            _stream_one_endpoint(
                client=client,
                base_url=opt_url,
                model_name=opt_model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stats=opt_stats,
                text_box=opt_text_box,
                metrics_box=opt_metrics_box,
                render_fn=render_both,
                is_optimized=True,
            ),
        )


def _check_health(url: str) -> tuple[bool, str]:
    """Kiểm tra nhanh trạng thái /health của server."""
    try:
        resp = httpx.get(f"{url.rstrip('/')}/health", timeout=2.0)
        if resp.status_code == 200:
            return True, f"Sẵn sàng ({resp.status_code})"
        return False, f"HTTP {resp.status_code}"
    except httpx.HTTPError as exc:
        return False, f"Không kết nối được ({exc.__class__.__name__})"


def _render_tab_streaming(
    base_url: str,
    opt_url: str,
    base_model: str,
    opt_model: str,
    temperature: float,
    max_tokens: int,
) -> None:
    """Dựng Tab 1: So sánh trực tiếp song song 2 cột."""
    task_name = st.selectbox("Chọn tác vụ tiếng Việt", list(SAMPLE_INPUTS.keys()))
    sample_dict = SAMPLE_INPUTS[task_name]
    sample_label = st.selectbox("Chọn mẫu câu có sẵn", list(sample_dict.keys()))
    prompt = st.text_area("Prompt đầu vào (có thể chỉnh sửa)", value=sample_dict[sample_label], height=140)

    run_clicked = st.button("Chạy so sánh song song", type="primary", use_container_width=True)

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.subheader("Cột trái: Qwen3-8B Gốc (Baseline)")
        base_text_box = st.empty()
        base_metrics_box = st.empty()
    with col_right:
        st.subheader("Cột phải: Speculative Decoding tối ưu")
        opt_text_box = st.empty()
        opt_metrics_box = st.empty()

    if run_clicked:
        if not prompt.strip():
            st.warning("Vui lòng nhập nội dung prompt trước khi chạy.")
            return
        asyncio.run(
            _run_comparison(
                base_url=base_url,
                opt_url=opt_url,
                base_model=base_model,
                opt_model=opt_model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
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
    """Dựng Tab 2: Bảng tổng hợp biểu đồ và số liệu nghiên cứu."""
    st.subheader("Biểu đồ tổng hợp từ kết quả thực nghiệm (`results/figures/`)")
    png_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []

    if png_files:
        for idx in range(0, len(png_files), 2):
            cols = st.columns(2, gap="medium")
            for col_idx, img_path in enumerate(png_files[idx : idx + 2]):
                with cols[col_idx]:
                    st.image(str(img_path), caption=img_path.stem, use_container_width=True)
    else:
        st.info(
            "Chưa có file biểu đồ `.png` trong `results/figures/` (đang chờ Sơn xuất từ kết quả "
            "chạy A100 ở Tuần 2–4). Dưới đây là 3 nhóm biểu đồ sẽ tự động hiển thị tại tab này:"
        )
        c1, c2, c3 = st.columns(3)
        c1.markdown(
            "**1. So sánh 4 thế hệ Drafter**\n\n"
            "Tốc độ (`tokens/s`), TPOT và độ dài chấp nhận trung bình `τ` trên XL-Sum & Global-MGSM."
        )
        c2.markdown(
            "**2. Phân tích nút cổ chai GPU (`nsys`)**\n\n"
            "Phân rã thời gian Draft / Verify / CPU overhead, điểm gãy Batch Size và Context 1K–16K."
        )
        c3.markdown(
            "**3. Đường biên Pareto Tốc độ – Chất lượng**\n\n"
            "Đối chiếu BF16, W4A16 và W8A8 giữa hệ số tăng tốc với Pass@1 / ROUGE / Gemini Judge."
        )

    st.divider()
    st.subheader("Bảng số liệu tổng hợp (`results/system_summary.csv` & `results/eval/*.csv`)")

    csv_candidates: list[Path] = []
    if SYSTEM_SUMMARY_CSV.exists():
        csv_candidates.append(SYSTEM_SUMMARY_CSV)
    if EVAL_DIR.exists():
        csv_candidates.extend(sorted(EVAL_DIR.glob("*.csv")))

    if csv_candidates:
        for csv_path in csv_candidates:
            st.markdown(f"**{csv_path.name}**")
            df = pd.read_csv(csv_path)
            st.dataframe(df, use_container_width=True)
    else:
        st.caption(
            "Chưa có file CSV tổng hợp — bảng số liệu sẽ tự động xuất hiện ngay khi "
            "`results/system_summary.csv` hoặc `results/eval/*.csv` được cập nhật."
        )


def main() -> None:
    """Khởi tạo giao diện chính của ứng dụng Streamlit."""
    st.set_page_config(
        page_title="Speculative Decoding Tiếng Việt — Qwen3-8B & vLLM",
        layout="wide",
    )
    st.title("Speculative Decoding tiếng Việt trên Qwen3-8B & vLLM")
    st.caption(
        "So sánh trực tiếp tốc độ sinh văn bản thời gian thực và tổng hợp kết quả thực nghiệm "
        "(Small06B, EAGLE-3, DFlash, DSpark × BF16/W4A16/W8A8)."
    )

    with st.sidebar:
        st.header("Cấu hình Endpoint")
        base_url = st.text_input("URL Baseline Server", value="http://127.0.0.1:8001")
        opt_url = st.text_input("URL Optimized Server", value="http://127.0.0.1:8002")
        base_model = st.text_input("Model ID Baseline", value="Qwen/Qwen3-8B")
        opt_model = st.text_input("Model ID Optimized", value="Qwen/Qwen3-8B")
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        max_tokens = st.number_input("Max tokens", min_value=64, max_value=2048, value=384, step=64)

        if st.button("Kiểm tra kết nối 2 server", use_container_width=True):
            ok_b, msg_b = _check_health(base_url)
            ok_o, msg_o = _check_health(opt_url)
            st.write(f"Baseline: {'✅' if ok_b else '❌'} {msg_b}")
            st.write(f"Optimized: {'✅' if ok_o else '❌'} {msg_o}")

        st.divider()
        st.caption(
            "Mẹo test không cần GPU: chạy `python demo_app/mock_server.py` ở terminal riêng."
        )

    tab1, tab2 = st.tabs(["So sánh trực tiếp song song", "Bảng tổng hợp kết quả nghiên cứu"])
    with tab1:
        _render_tab_streaming(base_url, opt_url, base_model, opt_model, temperature, int(max_tokens))
    with tab2:
        _render_tab_dashboard()


if __name__ == "__main__":
    main()
