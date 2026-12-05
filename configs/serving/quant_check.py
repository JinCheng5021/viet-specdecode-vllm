"""Script kiểm tra nhanh cấu hình quant và lớp lm_head trên HuggingFace.

Đáp ứng checklist trước khi mở PR của Quang (TV3) trong docs/SCHEMA_CONTRACT.md:
- Đảm bảo 2 bản Target đã nén (w4a16, w8a8) đều giữ `lm_head` ở BF16 (ignore list).
- Đảm bảo bản Target gốc và 4 Drafter vẫn nguyên bản BF16, chưa bị quant.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request


@dataclass(frozen=True)
class CheckpointSpec:
    """Thông tin một checkpoint trên HuggingFace cần kiểm tra."""

    role: str
    alias: str
    repo_id: str
    expect_quantized: bool


DEFAULT_TARGETS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec("target", "bf16", "Qwen/Qwen3-8B", False),
    CheckpointSpec("target", "w4a16", "RedHatAI/Qwen3-8B-quantized.w4a16", True),
    CheckpointSpec("target", "awq", "Qwen/Qwen3-8B-AWQ", True),
    CheckpointSpec("target", "w8a8", "nytopop/Qwen3-8B.w8a8", True),
    CheckpointSpec("target", "w8a8_alt", "ramblingpolymath/Qwen3-8B-W8A8", True),
)

DEFAULT_DRAFTERS: tuple[CheckpointSpec, ...] = (
    CheckpointSpec("drafter", "small06b", "Qwen/Qwen3-0.6B", False),
    CheckpointSpec("drafter", "eagle3", "deepseek-ai/eagle3_qwen3_8b_ttt7", False),
    CheckpointSpec("drafter", "dflash", "deepseek-ai/dflash_qwen3_8b_block7", False),
    CheckpointSpec("drafter", "dspark", "deepseek-ai/dspark_qwen3_8b_block7", False),
)


def _fetch_via_curl(url: str, timeout: float, retries: int = 4) -> dict[str, Any]:
    """Gọi curl dự phòng nếu urllib bị rớt kết nối TLS/socket."""
    curl_bin = shutil.which("curl")
    if not curl_bin:
        raise RuntimeError("curl executable not found for fallback")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            proc = subprocess.run(
                [curl_bin, "-fsSL", "--max-time", str(max(1, int(timeout))), url],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            data = json.loads(proc.stdout)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object from {url}")
            return data
        except (subprocess.SubprocessError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def fetch_hf_config(repo_id: str, timeout: float = 15.0, retries: int = 2) -> dict[str, Any]:
    """Lấy file config.json từ HuggingFace (tự fallback sang curl nếu mạng chập chờn)."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
    last_exc: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "viet-specdecode-vllm-quant-check/1.0",
                "Connection": "close",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object in config.json for {repo_id}")
            return data
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {401, 403, 404}:
                raise
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (attempt + 1))

    if shutil.which("curl"):
        try:
            return _fetch_via_curl(url, timeout=timeout)
        except (subprocess.SubprocessError, ValueError) as exc:
            last_exc = exc

    assert last_exc is not None
    raise last_exc


def _extract_bit_details(quant_cfg: dict[str, Any]) -> tuple[str, str]:
    """Đọc số bit (weight/activation) và group_size từ quantization_config."""
    if not quant_cfg:
        return "16-bit (native)", "-"

    config_groups = quant_cfg.get("config_groups")
    if isinstance(config_groups, dict) and config_groups:
        parts: list[str] = []
        group_sizes: list[str] = []
        for group in config_groups.values():
            if not isinstance(group, dict):
                continue
            weights = group.get("weights") or {}
            acts = group.get("input_activations") or {}
            w_bits = weights.get("num_bits")
            a_bits = acts.get("num_bits")
            g_size = weights.get("group_size")
            if w_bits is not None and a_bits is not None:
                parts.append(f"W{w_bits}A{a_bits}")
            elif w_bits is not None:
                parts.append(f"W{w_bits}A16")
            if g_size is not None:
                group_sizes.append(str(g_size))
        scheme = ", ".join(dict.fromkeys(parts)) if parts else "custom"
        gs_str = ", ".join(dict.fromkeys(group_sizes)) if group_sizes else "-"
        return scheme, gs_str

    bits = quant_cfg.get("bits")
    group_size = quant_cfg.get("group_size")
    scheme = f"W{bits}A16" if bits is not None else "unknown"
    gs_str = str(group_size) if group_size is not None else "-"
    return scheme, gs_str


def _infer_vllm_flags(quant_method: str, is_quantized: bool) -> str:
    """Suy ra bộ cờ khởi chạy vLLM serve tương ứng với kiểu quant."""
    if not is_quantized:
        return "--dtype bfloat16"
    method = quant_method.lower()
    mapping = {
        "compressed-tensors": "--quantization compressed-tensors",
        "awq": "--quantization awq_marlin",
        "gptq": "--quantization gptq_marlin",
        "fp8": "--quantization fp8",
    }
    return mapping.get(method, f"--quantization {quant_method}")


def inspect_checkpoint_config(
    role: str,
    alias: str,
    repo_id: str,
    config: dict[str, Any],
    expect_quantized: bool,
) -> dict[str, Any]:
    """Đọc config.json và kiểm tra xem lm_head cùng kiểu quant có đúng như kỳ vọng không."""
    torch_dtype = str(config.get("torch_dtype") or config.get("dtype") or "unspecified")
    quant_cfg = config.get("quantization_config")
    if not isinstance(quant_cfg, dict):
        quant_cfg = {}

    quant_method = str(quant_cfg.get("quant_method") or ("none" if not quant_cfg else "unknown"))
    raw_ignore = quant_cfg.get("ignore") or quant_cfg.get("modules_to_not_convert") or []
    if isinstance(raw_ignore, str):
        ignore_list = [raw_ignore]
    elif isinstance(raw_ignore, list):
        ignore_list = [str(item) for item in raw_ignore]
    else:
        ignore_list = []

    lm_head_ignored = "lm_head" in ignore_list
    scheme, group_size = _extract_bit_details(quant_cfg)

    is_quantized = bool(quant_cfg) and quant_method != "none"
    vllm_flags = _infer_vllm_flags(quant_method, is_quantized)
    notes: list[str] = []
    passed = True

    if expect_quantized:
        if not is_quantized:
            passed = False
            notes.append("Expected quantized config, found none")
        if not lm_head_ignored:
            passed = False
            notes.append("FAIL: lm_head missing from ignore/modules_to_not_convert")
        else:
            notes.append("lm_head in ignore (BF16)")
    else:
        if is_quantized:
            passed = False
            notes.append(f"Expected unquantized BF16, found {quant_method}")
        else:
            notes.append("Unquantized (lm_head native)")

    return {
        "role": role,
        "alias": alias,
        "repo_id": repo_id,
        "expect_quantized": expect_quantized,
        "is_quantized": is_quantized,
        "torch_dtype": torch_dtype,
        "quant_method": quant_method,
        "scheme": scheme,
        "group_size": group_size,
        "vllm_flags": vllm_flags,
        "ignore_list": ignore_list,
        "lm_head_ignored": lm_head_ignored,
        "passed": passed,
        "notes": "; ".join(notes),
    }


def _format_markdown_table(results: list[dict[str, Any]]) -> str:
    """In kết quả kiểm tra ra dạng bảng Markdown cho dễ nhìn."""
    header = (
        "| Role | Alias | Repo ID | Dtype | Quant Method | Scheme (Group) "
        "| vLLM Flag | lm_head Ignored | Status | Notes |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |"
    )
    rows: list[str] = [header]
    for item in results:
        scheme_col = (
            f"{item['scheme']} (g={item['group_size']})"
            if item["group_size"] != "-"
            else item["scheme"]
        )
        if item["lm_head_ignored"]:
            lm_col = "Yes"
        elif not item["is_quantized"]:
            lm_col = "N/A (native)"
        else:
            lm_col = "NO"
        status_col = "PASS" if item["passed"] else "FAIL"
        rows.append(
            f"| {item['role']} | `{item['alias']}` | `{item['repo_id']}` "
            f"| `{item['torch_dtype']}` | `{item['quant_method']}` | `{scheme_col}` "
            f"| `{item['vllm_flags']}` | {lm_col} | **{status_col}** | {item['notes']} |"
        )
    return "\n".join(rows)


def run_checks(
    specs: tuple[CheckpointSpec, ...],
    timeout: float,
) -> tuple[list[dict[str, Any]], bool]:
    """Chạy kiểm tra lần lượt các checkpoint và tổng hợp kết quả đạt/lỗi."""
    results: list[dict[str, Any]] = []
    all_passed = True

    for spec in specs:
        try:
            config = fetch_hf_config(spec.repo_id, timeout=timeout)
            entry = inspect_checkpoint_config(
                role=spec.role,
                alias=spec.alias,
                repo_id=spec.repo_id,
                config=config,
                expect_quantized=spec.expect_quantized,
            )
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            entry = {
                "role": spec.role,
                "alias": spec.alias,
                "repo_id": spec.repo_id,
                "expect_quantized": spec.expect_quantized,
                "is_quantized": False,
                "torch_dtype": "error",
                "quant_method": "error",
                "scheme": "-",
                "group_size": "-",
                "vllm_flags": "-",
                "ignore_list": [],
                "lm_head_ignored": False,
                "passed": False,
                "notes": f"Fetch/parse error: {exc}",
            }
        if not entry["passed"]:
            all_passed = False
        results.append(entry)

    return results, all_passed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Đọc tham số truyền từ dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Kiểm tra metadata quant và drafter từ config.json trên HuggingFace."
    )
    parser.add_argument(
        "--skip-drafters",
        action="store_true",
        help="Chỉ check 3 bản target (bf16, w4a16, w8a8), bỏ qua 4 drafter.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Lưu thêm kết quả chi tiết ra file JSON (tùy chọn).",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Lưu bảng tóm tắt Markdown ra file .md (tùy chọn).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Timeout mỗi request HTTP tính bằng giây (mặc định: 15.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Hàm chạy chính."""
    args = parse_args(argv)
    specs = DEFAULT_TARGETS if args.skip_drafters else DEFAULT_TARGETS + DEFAULT_DRAFTERS
    results, all_passed = run_checks(specs, timeout=args.timeout)

    markdown_table = _format_markdown_table(results)
    print(markdown_table)

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown_table + "\n", encoding="utf-8", newline="\n")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "all_passed": all_passed,
            "specs": [asdict(s) for s in specs],
            "results": results,
        }
        args.json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
