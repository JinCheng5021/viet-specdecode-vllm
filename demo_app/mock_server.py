"""Mock OpenAI-compatible server để chạy thử demo_app trên máy cá nhân (không cần GPU).

Mở 2 cổng song song:
- 8001: Baseline (Qwen3-8B BF16, ~30 tok/s, TTFT ~180ms)
- 8002: Optimized (Speculative Decoding, ~80 tok/s, TTFT ~110ms, tau ~4.2)
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any
import uuid

SAMPLE_SUM_TEXT = (
    "Bản tóm tắt (mock): Các mô hình ngôn ngữ lớn khi sinh văn bản tiếng Việt thường bị nghẽn "
    "băng thông bộ nhớ GPU do cơ chế sinh tuần tự và mức độ phân mảnh token cao. Áp dụng "
    "Speculative Decoding với các bộ đoán như EAGLE-3, DFlash và DSpark trên vLLM giúp mô hình "
    "đích kiểm tra song song nhiều token cùng lúc, tăng tốc độ sinh chữ hơn 2,5 lần mà vẫn giữ "
    "nguyên chất lượng đầu ra."
)

SAMPLE_MATH_TEXT = (
    "Bước 1: Đọc kỹ các dữ kiện và tách từng phép tính theo yêu cầu bài toán.\n"
    "Bước 2: Tính giá trị trung gian sau khi áp dụng các điều kiện thay đổi.\n"
    "Bước 3: Đối chiếu lại đơn vị và kiểm tra tính hợp lý của kết quả.\n"
    "Đáp án cuối cùng: 64"
)

MOCK_THINK_PREFIX = (
    "<think>\nKiểm tra nhanh dữ kiện đề bài và lập kế hoạch trình bày từng bước...\n</think>\n\n"
)


class ServerMetricsState:
    def __init__(self, mode: str, model_name: str, tok_per_s: float, ttft_s: float) -> None:
        self.mode = mode
        self.model_name = model_name
        self.tok_per_s = tok_per_s
        self.ttft_s = ttft_s
        self.lock = threading.Lock()
        self.generation_tokens_total = 0
        self.spec_drafts_total = 0
        self.spec_accepted_total = 0
        self.last_chat_template_kwargs: dict[str, Any] | None = None

    def record_tokens(self, n_tokens: int) -> None:
        with self.lock:
            self.generation_tokens_total += n_tokens
            if self.mode == "optimized":
                # Giả lập tau ~ 4.2 (1 + accepted / drafts)
                drafts = max(1, round(n_tokens / 4.2))
                accepted = max(0, n_tokens - drafts)
                self.spec_drafts_total += drafts
                self.spec_accepted_total += accepted

    def render_prometheus(self) -> str:
        with self.lock:
            lines = [
                "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
                "# TYPE vllm:generation_tokens_total counter",
                f'vllm:generation_tokens_total{{model="{self.model_name}"}} '
                f"{self.generation_tokens_total}",
            ]
            if self.mode == "optimized":
                lines.extend(
                    [
                        "# HELP vllm:spec_decode_num_drafts_total Number of spec drafts.",
                        "# TYPE vllm:spec_decode_num_drafts_total counter",
                        f'vllm:spec_decode_num_drafts_total{{model="{self.model_name}"}} '
                        f"{self.spec_drafts_total}",
                        "# HELP vllm:spec_decode_num_accepted_tokens_total Accepted spec tokens.",
                        "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
                        f'vllm:spec_decode_num_accepted_tokens_total{{model="{self.model_name}"}} '
                        f"{self.spec_accepted_total}",
                    ]
                )
            return "\n".join(lines) + "\n"


def _pick_mock_response(messages: list[dict[str, Any]], enable_thinking: bool) -> str:
    joined = " ".join(str(m.get("content", "")) for m in messages).lower()
    math_keywords = ("bài toán", "đáp án cuối cùng", "giáo viên toán", "mgsm", "phương trình")
    body = SAMPLE_MATH_TEXT if any(kw in joined for kw in math_keywords) else SAMPLE_SUM_TEXT
    # Mô phỏng đúng hành vi mặc định của Qwen3-8B: quên tắt thinking sẽ sinh khối <think>
    return f"{MOCK_THINK_PREFIX}{body}" if enable_thinking else body


def _tokenize_for_stream(text: str) -> list[str]:
    words = text.split(" ")
    return [w if i == 0 else f" {w}" for i, w in enumerate(words)]


def make_handler(state: ServerMetricsState) -> type[BaseHTTPRequestHandler]:
    class MockVLLMHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": state.mode,
                        "model": state.model_name,
                        "last_chat_template_kwargs": state.last_chat_template_kwargs,
                    },
                )
                return
            if self.path == "/metrics":
                body = state.render_prometheus().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": f"Not found: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": f"Unsupported path: {self.path}"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len).decode("utf-8")
            try:
                req_data = json.loads(raw_body) if raw_body else {}
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            messages = req_data.get("messages") or []
            stream = bool(req_data.get("stream", False))
            max_tokens = int(req_data.get("max_tokens", 384))
            chat_kwargs = req_data.get("chat_template_kwargs")
            state.last_chat_template_kwargs = chat_kwargs if isinstance(chat_kwargs, dict) else None

            # Qwen3-8B mặc định bật thinking nếu không truyền enable_thinking=False
            enable_thinking = True
            if isinstance(chat_kwargs, dict) and "enable_thinking" in chat_kwargs:
                enable_thinking = bool(chat_kwargs["enable_thinking"])

            reply_text = _pick_mock_response(messages, enable_thinking=enable_thinking)
            chunks = _tokenize_for_stream(reply_text)[: max(1, max_tokens)]
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created_ts = int(time.time())

            if not stream:
                time.sleep(state.ttft_s + len(chunks) / state.tok_per_s)
                state.record_tokens(len(chunks))
                self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created_ts,
                        "model": req_data.get("model", state.model_name),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(chunks)},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 64,
                            "completion_tokens": len(chunks),
                            "total_tokens": 64 + len(chunks),
                        },
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            time.sleep(state.ttft_s)
            step_delay = 1.0 / state.tok_per_s

            try:
                for idx, piece in enumerate(chunks):
                    if idx > 0:
                        time.sleep(step_delay)
                    event = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req_data.get("model", state.model_name),
                        "choices": [
                            {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                        ],
                    }
                    line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                done_event = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": req_data.get("model", state.model_name),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(
                    f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n".encode("utf-8")
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                state.record_tokens(len(chunks))
            except (BrokenPipeError, ConnectionResetError):
                return

    return MockVLLMHandler


def start_mock_servers(
    host: str = "127.0.0.1",
    baseline_port: int = 8001,
    optimized_port: int = 8002,
) -> tuple[ThreadingHTTPServer, ThreadingHTTPServer]:
    base_state = ServerMetricsState("baseline", "Qwen/Qwen3-8B", tok_per_s=30.0, ttft_s=0.18)
    opt_state = ServerMetricsState(
        "optimized", "Qwen/Qwen3-8B (SpecDecode)", tok_per_s=80.0, ttft_s=0.11
    )

    base_server = ThreadingHTTPServer((host, baseline_port), make_handler(base_state))
    opt_server = ThreadingHTTPServer((host, optimized_port), make_handler(opt_state))

    for srv in (base_server, opt_server):
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

    return base_server, opt_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy 2 mock server OpenAI API cho ứng dụng demo Streamlit."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host bind (mặc định: 127.0.0.1).")
    parser.add_argument("--baseline-port", type=int, default=8001, help="Cổng Baseline.")
    parser.add_argument("--optimized-port", type=int, default=8002, help="Cổng Optimized.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_srv, opt_srv = start_mock_servers(
        host=args.host,
        baseline_port=args.baseline_port,
        optimized_port=args.optimized_port,
    )
    print(f"Baseline mock server : http://{args.host}:{args.baseline_port}")
    print(f"Optimized mock server: http://{args.host}:{args.optimized_port}")
    print("Đang chạy... Nhấn Ctrl+C để dừng.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nĐang tắt mock servers...")
    finally:
        base_srv.shutdown()
        opt_srv.shutdown()
        base_srv.server_close()
        opt_srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
