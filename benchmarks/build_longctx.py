"""Build frozen long-context Vietnamese summarization datasets (1K, 4K, 8K, 16K).

Implements Section 3.3 of docs/SCHEMA_CONTRACT.md:
- Loads `csebuetnlp/xlsum` ("vietnamese") and excludes all `orig_id`s present in
  `data/frozen/xlsum_vi_300.jsonl`.
- Concatenates normalized (Unicode NFC) articles to hit exact Qwen3-8B prompt token
  buckets:
    - 1k:  24 samples, [950, 1050] tokens
    - 4k:  24 samples, [3900, 4100] tokens
    - 8k:  24 samples, [7800, 8200] tokens
    - 16k: 16 samples, [15600, 16200] tokens
- Writes `data/frozen/longctx_xlsum_{1k,4k,8k,16k}.jsonl` with UTF-8 and LF.
"""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

XLSUM_REPO_ID = "csebuetnlp/xlsum"
XLSUM_PARQUET_FILENAME = "vietnamese/test/0000.parquet"
XLSUM_PARQUET_REVISION = "refs/convert/parquet"
XLSUM_PARQUET_TEST_URL = (
    "hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/vietnamese/test/0000.parquet"
)


XLSUM_REPO_ID = "csebuetnlp/xlsum"
XLSUM_PARQUET_FILENAME = "vietnamese/test/0000.parquet"
XLSUM_PARQUET_REVISION = "refs/convert/parquet"
XLSUM_PARQUET_TEST_URL = (
    "hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/vietnamese/test/0000.parquet"
)


@dataclass(frozen=True)
class BucketSpec:
    """Configuration for a long-context target bucket."""

    name: str
    n_samples: int
    min_tokens: int
    max_tokens: int


DEFAULT_BUCKETS: tuple[BucketSpec, ...] = (
    BucketSpec("1k", 24, 950, 1050),
    BucketSpec("4k", 24, 3900, 4100),
    BucketSpec("8k", 24, 7800, 8200),
    BucketSpec("16k", 16, 15600, 16200),
)


def normalize_nfc(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC and strip outer whitespace."""
    return unicodedata.normalize("NFC", text).strip()


def load_excluded_orig_ids(xlsum_300_path: Path) -> set[str]:
    """Read all `orig_id` values from `xlsum_vi_300.jsonl` to prevent leakage."""
    excluded: set[str] = set()
    if not xlsum_300_path.exists():
        return excluded
    with xlsum_300_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "orig_id" in row and row["orig_id"] is not None:
                excluded.add(str(row["orig_id"]))
    return excluded


def make_prompt_token_counter(tokenizer: Any, prompt_cfg: dict[str, Any]) -> Callable[[str], int]:
    """Create a function returning exact Qwen3-8B prompt token count for `source_text`."""
    system_msg = prompt_cfg["system"]
    user_tmpl = prompt_cfg["user_template"]

    def count_tokens(source_text: str) -> int:
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_tmpl.format(source_text=source_text)},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            if isinstance(ids, Mapping) or (hasattr(ids, "keys") and "input_ids" in ids):
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], (list, tuple)):
                ids = ids[0]
            return len(ids)
        combined = f"{system_msg}\n{user_tmpl.format(source_text=source_text)}"
        return len(tokenizer.encode(combined, add_special_tokens=True))

    return count_tokens


def _trim_text_to_target(
    text: str,
    min_tokens: int,
    max_tokens: int,
    count_fn: Callable[[str], int],
) -> str:
    """Binary-search word boundary trim so `count_fn(text)` lands in [min_tokens, max_tokens]."""
    words = text.split(" ")
    lo, hi = 1, len(words)
    best = text
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        tok_len = count_fn(candidate)
        if min_tokens <= tok_len <= max_tokens:
            return candidate
        if tok_len < min_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def pack_articles_to_bucket(
    articles: list[dict[str, str]],
    bucket: BucketSpec,
    count_fn: Callable[[str], int],
    start_idx: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Pack consecutive articles into `bucket.n_samples` rows within token bounds."""
    rows: list[dict[str, Any]] = []
    idx = start_idx
    n_articles = len(articles)
    if n_articles == 0:
        raise ValueError("No articles available to build longctx dataset.")

    for sample_num in range(1, bucket.n_samples + 1):
        parts: list[str] = []
        orig_ids: list[str] = []
        joined = ""
        tok_len = 0

        # Keep appending articles until we reach at least min_tokens
        attempts = 0
        while tok_len < bucket.min_tokens and attempts < n_articles:
            art = articles[idx % n_articles]
            idx += 1
            attempts += 1
            title = normalize_nfc(art.get("title", ""))
            body = normalize_nfc(art.get("text", ""))
            block = f"{title}\n{body}" if title else body
            parts.append(block)
            orig_ids.append(str(art["id"]))
            joined = "\n\n".join(parts)
            tok_len = count_fn(joined)

        if tok_len > bucket.max_tokens:
            joined = _trim_text_to_target(joined, bucket.min_tokens, bucket.max_tokens, count_fn)
            tok_len = count_fn(joined)

        if not (bucket.min_tokens <= tok_len <= bucket.max_tokens):
            raise RuntimeError(
                f"Failed to pack sample {sample_num} for bucket {bucket.name}: "
                f"got {tok_len} tokens (expected [{bucket.min_tokens}, {bucket.max_tokens}])."
            )

        rows.append(
            {
                "sample_id": f"longctx_{bucket.name}_{sample_num:04d}",
                "task": "longctx",
                "in_sweep64": False,
                "target_ctx_bucket": bucket.name,
                "source_text": joined,
                "prompt_token_len": tok_len,
                "source_orig_ids": orig_ids,
            }
        )
    return rows, idx


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to UTF-8 LF `.jsonl`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_xlsum_vietnamese_test() -> list[dict[str, Any]]:
    """Load `csebuetnlp/xlsum` Vietnamese test split via Parquet (datasets or pyarrow fallback)."""
    datasets_err: Exception | None = None
    try:
        import datasets  # type: ignore[import-untyped]

        ds = datasets.load_dataset(
            "parquet",
            data_files={"test": [XLSUM_PARQUET_TEST_URL]},
            split="test",
        )
        return [dict(row) for row in ds]
    except Exception as exc:  # noqa: BLE001 - fall back when datasets is missing or incompatible
        datasets_err = exc

    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Unable to load csebuetnlp/xlsum Parquet: neither `datasets` nor "
            "`huggingface_hub` + `pyarrow` is available. Install `pyarrow` or `datasets`."
        ) from (datasets_err or exc)

    local_parquet = hf_hub_download(
        repo_id=XLSUM_REPO_ID,
        filename=XLSUM_PARQUET_FILENAME,
        repo_type="dataset",
        revision=XLSUM_PARQUET_REVISION,
    )
    return pq.read_table(local_parquet).to_pylist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen longctx_xlsum_{1k..16k}.jsonl")
    parser.add_argument("--xlsum-300", type=Path, default=Path("data/frozen/xlsum_vi_300.jsonl"))
    parser.add_argument(
        "--prompt-config",
        type=Path,
        default=Path("configs/prompts/longctx_summarization.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/frozen"))
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    excluded = load_excluded_orig_ids(args.xlsum_300)
    prompt_cfg = yaml.safe_load(args.prompt_config.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    count_fn = make_prompt_token_counter(tokenizer, prompt_cfg)

    ds_rows = load_xlsum_vietnamese_test()
    articles = [
        {
            "id": str(row["id"]),
            "title": row.get("title") or "",
            "text": row.get("text") or "",
        }
        for row in ds_rows
        if str(row.get("id", "")) not in excluded and row.get("text")
    ]
    rng = random.Random(args.seed)
    rng.shuffle(articles)

    cursor = 0
    for bucket in DEFAULT_BUCKETS:
        rows, cursor = pack_articles_to_bucket(articles, bucket, count_fn, start_idx=cursor)
        out_path = args.output_dir / f"longctx_xlsum_{bucket.name}.jsonl"
        write_jsonl(out_path, rows)
        print(f"Wrote {len(rows)} samples to {out_path}")


if __name__ == "__main__":
    main()
