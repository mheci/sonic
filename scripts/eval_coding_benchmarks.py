#!/usr/bin/env python3
"""Production Coding & Multimodal Intelligence Benchmark Suite for Sonic.

Validates OpenAI-compatible inference servers (e.g., sonic-server.exe on
127.0.0.1:11435) against:
  - HumanEval (164 canonical Python problems, openai/human-eval)
  - MBPP Sanitized (427 canonical Python problems, google-research/mbpp)
  - Hard Algorithmic & Multi-Language Stress Suite (12 Python + 6 Rust + 6 C++20)
  - Multimodal Vision Intelligence Suite (4 verifiable PNG visual reasoning tasks)

Supports SSE streaming (live TTFT + decode tok/s + server timings/EAGLE tau)
with automatic non-streaming fallback, robust code extraction & HumanEval
stitching, isolated subprocess evaluation with strict timeouts, live Markdown +
JSON reporting, and a CPU-only `--self-test` mode using a local mock server.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASETS_DIR = REPO_ROOT / "bench_logs" / "datasets"
DEFAULT_REPORT_MD = REPO_ROOT / "bench_logs" / "coding_benchmarks_report.md"
DEFAULT_REPORT_JSON = REPO_ROOT / "bench_logs" / "coding_benchmarks_results.json"

HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
)
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"

VALID_SUITES = ("humaneval", "mbpp", "hard", "vision")

_MSVC_ENV_LOCK = threading.Lock()
_MSVC_ENV_CACHE: tuple[str, dict[str, str]] | None = None
_MSVC_CHECKED = False

CPP_NO_DIALOG_PREAMBLE = """#ifdef _WIN32
#include <cstdlib>
namespace {
struct _SonicDisableAbortDialog {
    _SonicDisableAbortDialog() {
        _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    }
} _sonic_disable_abort_dialog;
}
#endif
"""


@dataclass
class CompletionMetrics:
    text: str = ""
    raw_text: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    wall_ms: float = 0.0
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    vision_encode_ms: float = 0.0
    eagle_acceptance_rate: float = 0.0
    eagle_tau: float = 0.0
    used_streaming: bool = False
    truncated: bool = False
    loop_detected: bool = False
    unclosed_thinking: bool = False
    http_error: str = ""


@dataclass
class EvalOutcome:
    suite: str
    task_id: str
    language: str
    category: str
    passed: bool
    error_category: str
    detail: str
    eval_ms: float
    metrics: CompletionMetrics = field(default_factory=CompletionMetrics)
    extracted_code_preview: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_canonical_datasets(datasets_dir: Path, force: bool = False) -> None:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    he_gz = datasets_dir / "HumanEval.jsonl.gz"
    he_jsonl = datasets_dir / "humaneval.jsonl"
    if force or not he_jsonl.is_file():
        req = urllib.request.Request(
            HUMANEVAL_URL, headers={"User-Agent": "sonic-bench/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            gz_data = resp.read()
        he_gz.write_bytes(gz_data)
        he_jsonl.write_bytes(gzip.decompress(gz_data))

    mbpp_path = datasets_dir / "sanitized-mbpp.json"
    if force or not mbpp_path.is_file():
        req = urllib.request.Request(
            MBPP_URL, headers={"User-Agent": "sonic-bench/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            mbpp_data = resp.read()
        mbpp_path.write_bytes(mbpp_data)


def verify_dataset_manifest(datasets_dir: Path) -> dict[str, Any]:
    manifest_path = datasets_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"verified": False, "reason": f"Missing manifest: {manifest_path}"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    ds = manifest.get("datasets", {})
    for key, info in ds.items():
        fpath = datasets_dir / info["file"]
        if not fpath.is_file():
            errors.append(f"{key}: missing {fpath}")
            continue
        actual_sha = sha256_file(fpath)
        if actual_sha != info["sha256"]:
            errors.append(
                f"{key}: sha256 mismatch ({actual_sha[:12]} != {info['sha256'][:12]})"
            )
        if key == "vision_suite":
            for rel, expected_img_sha in info.get("images", {}).items():
                img_path = datasets_dir / rel
                if not img_path.is_file():
                    errors.append(f"vision image missing: {rel}")
                elif sha256_file(img_path) != expected_img_sha:
                    errors.append(f"vision image sha256 mismatch: {rel}")
    return {"verified": not errors, "errors": errors, "datasets": ds}


def load_humaneval(datasets_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = datasets_dir / "humaneval.jsonl"
    gz_path = datasets_dir / "HumanEval.jsonl.gz"
    if jsonl_path.is_file():
        raw = jsonl_path.read_text(encoding="utf-8")
    elif gz_path.is_file():
        raw = gzip.decompress(gz_path.read_bytes()).decode("utf-8")
    else:
        raise FileNotFoundError(
            f"HumanEval dataset not found in {datasets_dir}. Run with --fetch-datasets first."
        )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_mbpp(datasets_dir: Path) -> list[dict[str, Any]]:
    path = datasets_dir / "sanitized-mbpp.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"MBPP Sanitized dataset not found in {datasets_dir}. Run with --fetch-datasets first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_hard_suite(datasets_dir: Path, hard_lang: str = "all") -> list[dict[str, Any]]:
    path = datasets_dir / "hard_coding_suite.json"
    if not path.is_file():
        raise FileNotFoundError(f"Hard suite not found at {path}")
    rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    if hard_lang != "all":
        rows = [r for r in rows if r.get("language") == hard_lang]
    return rows


def load_vision_suite(datasets_dir: Path) -> list[dict[str, Any]]:
    path = datasets_dir / "vision_suite.json"
    if not path.is_file():
        raise FileNotFoundError(f"Vision suite not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def stratified_slice(
    items: list[dict[str, Any]], limit: int, mode: str = "stratified"
) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(items):
        return list(items)
    if mode == "head":
        return list(items[:limit])

    # If items span multiple languages/categories (e.g. Hard suite), allocate proportionally
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        key = str(item.get("language", "default"))
        groups.setdefault(key, []).append(item)

    if len(groups) > 1:
        selected: list[dict[str, Any]] = []
        group_keys = list(groups.keys())
        base_quota = limit // len(group_keys)
        rem = limit % len(group_keys)
        for idx, gkey in enumerate(group_keys):
            g_items = groups[gkey]
            q = min(len(g_items), base_quota + (1 if idx < rem else 0))
            if q > 0:
                selected.extend(_even_indices(g_items, q))
        # Fill any leftover slots if a group was smaller than its quota
        if len(selected) < limit:
            chosen_ids = {id(x) for x in selected}
            for item in items:
                if id(item) not in chosen_ids:
                    selected.append(item)
                    if len(selected) >= limit:
                        break
        return selected

    return _even_indices(items, limit)


def _even_indices(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    n = len(items)
    if count >= n:
        return list(items)
    if count == 1:
        return [items[0]]
    indices = [round(i * (n - 1) / (count - 1)) for i in range(count)]
    deduped: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            deduped.append(idx)
    for idx in range(n):
        if len(deduped) >= count:
            break
        if idx not in seen:
            seen.add(idx)
            deduped.append(idx)
    return [items[i] for i in sorted(deduped)]


# ---------------------------------------------------------------------------
# Thinking stripping, repetition/loop detection, and code extraction
# ---------------------------------------------------------------------------

THINK_CLOSED_RE = re.compile(
    r"<(?:think|thought|\|thought\|)>.*?</(?:think|thought|\|thought\|)>",
    re.DOTALL | re.IGNORECASE,
)
THINK_OPEN_RE = re.compile(r"<(?:think|thought|\|thought\|)>", re.IGNORECASE)
FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
UNCLOSED_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\r?\n(.*)\Z", re.DOTALL)


def strip_thinking(text: str) -> tuple[str, bool]:
    cleaned = THINK_CLOSED_RE.sub("", text)
    m = THINK_OPEN_RE.search(cleaned)
    if m is not None:
        # Unclosed thinking tag (typically max_tokens exhaustion inside reasoning)
        return cleaned[: m.start()].strip(), True
    return cleaned, False


def detect_repetition_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    # 1. Consecutive repeated non-empty lines (>= 12x)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1] and len(lines[i]) >= 4:
            run += 1
            if run >= 12:
                return True
        else:
            run = 1

    # 2. Repeated 20+ char substring >= 8 consecutive times
    tail = text[-1200:]
    if re.search(r"(.{20,80}?)\1{7,}", tail, re.DOTALL):
        return True

    # 3. Severe 4-gram collapse on long outputs (> 500 chars)
    if len(text) >= 500:
        sample = text[-400:]
        if len(sample) >= 300:
            grams = {sample[i : i + 4] for i in range(len(sample) - 3)}
            if len(grams) / (len(sample) - 3) < 0.08:
                return True
    return False


def _lang_aliases(language: str) -> set[str]:
    lang = language.lower()
    if lang == "python":
        return {"python", "py", "python3", ""}
    if lang == "rust":
        return {"rust", "rs", ""}
    if lang == "cpp":
        return {"cpp", "c++", "cc", "cxx", "c", ""}
    return {lang, ""}


def extract_code(text: str, language: str, entry_point: str = "") -> tuple[str, bool]:
    """Extract code block for `language`. Returns (code, unclosed_fence)."""
    aliases = _lang_aliases(language)
    blocks = FENCED_BLOCK_RE.findall(text)
    if blocks:
        candidates: list[tuple[int, str]] = []
        for tag, body in blocks:
            tag_l = tag.strip().lower()
            score = 0
            if tag_l in aliases and tag_l != "":
                score += 50
            elif tag_l == "":
                score += 20
            if entry_point and re.search(rf"\b{re.escape(entry_point)}\b", body):
                score += 100
            # Penalize tiny example-only blocks containing only asserts/calls
            if language == "python" and re.search(
                r"^\s*(def|class)\s+", body, re.MULTILINE
            ):
                score += 30
            if language == "rust" and re.search(r"\b(fn|struct|enum|impl)\b", body):
                score += 30
            if language == "cpp" and re.search(
                r"\b(struct|class|void|float|int|template|std::)\b", body
            ):
                score += 30
            score += min(len(body) // 40, 25)
            candidates.append((score, body))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1].rstrip() + "\n", False

    m_unclosed = UNCLOSED_FENCE_RE.search(text)
    if m_unclosed:
        return m_unclosed.group(2).rstrip() + "\n", True

    # Raw completion / unfenced fallback
    return text.rstrip() + "\n", False


def _strip_python_trailing_junk(body_lines: list[str]) -> list[str]:
    out: list[str] = []
    seen_indented = False
    for ln in body_lines:
        stripped = ln.strip()
        if ln.startswith((" ", "\t")) and stripped:
            seen_indented = True
            out.append(ln)
            continue
        if not stripped:
            out.append(ln)
            continue
        # Column-0 code after an indented function body
        if seen_indented and (
            stripped.startswith(
                ("if __name__", "assert ", "print(", "check(", "# Test", "# Example")
            )
        ):
            break
        out.append(ln)
    return out


def stitch_humaneval(prompt: str, entry_point: str, extracted_code: str) -> str:
    """Stitch either a full chat-style `def entry_point` or a raw body completion."""
    code = extracted_code.replace("\r\n", "\n")
    has_full_def = bool(
        re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE)
    )
    if has_full_def:
        # Preserve all imports & helper definitions from prompt (e.g. HumanEval/32 poly())
        # by giving the prompt's stub a syntactically valid `pass`, then overriding with
        # the candidate's full implementation.
        prompt_safe = prompt.replace("\r\n", "\n").rstrip() + "\n    pass\n\n"
        return prompt_safe + code

    # Body-only completion path
    lines = code.splitlines()
    # Drop leading blank lines
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return prompt.replace("\r\n", "\n").rstrip() + "\n    pass\n"

    # If the model omitted base indentation on the function body, disambiguate cleanly
    # between (a) whole body dedented by 4 spaces vs (b) only line 0 missing leading indent.
    first_indent = len(lines[0]) - len(lines[0].lstrip(" \t"))
    if first_indent == 0:
        prompt_head = prompt.replace("\r\n", "\n").rstrip("\n")
        cand_all = [("    " + ln if ln.strip() else "") for ln in lines]
        cand_first_only = ["    " + lines[0], *lines[1:]]

        def _parses(body_lines: list[str]) -> bool:
            cleaned = _strip_python_trailing_junk(body_lines)
            src = prompt_head + "\n" + "\n".join(cleaned) + "\n"
            try:
                ast.parse(src)
                return True
            except SyntaxError:
                return False

        later_indents = [
            len(ln) - len(ln.lstrip(" \t")) for ln in lines[1:] if ln.strip()
        ]
        if later_indents and min(later_indents) >= 4:
            if _parses(cand_all) and not _parses(cand_first_only):
                lines = cand_all
            elif _parses(cand_first_only) and not _parses(cand_all):
                lines = cand_first_only
            elif lines[0].rstrip().endswith(":") and later_indents[0] == 4:
                lines = cand_all
            else:
                lines = cand_first_only
        else:
            lines = cand_all

    lines = _strip_python_trailing_junk(lines)
    return prompt.replace("\r\n", "\n").rstrip("\n") + "\n" + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# OpenAI /v1/chat/completions Client (SSE Streaming + Non-Streaming Fallback)
# ---------------------------------------------------------------------------


class OpenAIChatClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        stream: bool = True,
        model: str = "",
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid server URL: {base_url}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self.stream = stream
        self.model = model

    def _connect(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=self.timeout
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def detect_model(self) -> str:
        if self.model:
            return self.model
        conn = self._connect()
        try:
            conn.request(
                "GET",
                f"{self.base_path}/v1/models",
                headers={"Accept": "application/json"},
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                data = json.loads(body)
                items = data.get("data", [])
                if items and isinstance(items[0], dict) and items[0].get("id"):
                    self.model = str(items[0]["id"])
                    return self.model
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            pass
        finally:
            conn.close()
        self.model = "sonic"
        return self.model

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int = 42,
        enable_thinking: bool | None = None,
        reset_kv: bool = True,
        stop: list[str] | None = None,
    ) -> CompletionMetrics:
        model_id = self.detect_model()
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "max_completion_tokens": max_tokens,
            "seed": seed,
            "stream": self.stream,
            "reset_kv": reset_kv,
        }
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
            if not enable_thinking:
                payload["reasoning_effort"] = "none"
        if stop:
            payload["stop"] = stop

        metrics = self._post_chat(payload)
        if (
            metrics.http_error
            and self.stream
            and ("HTTP 400" in metrics.http_error or "HTTP 501" in metrics.http_error)
        ):
            # Automatic non-streaming fallback if server rejects SSE streaming
            fallback_payload = dict(payload)
            fallback_payload["stream"] = False
            metrics = self._post_chat(fallback_payload)
        return metrics

    def _post_chat(self, payload: dict[str, Any]) -> CompletionMetrics:
        m = CompletionMetrics(used_streaming=bool(payload.get("stream", False)))
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if m.used_streaming else "application/json",
            "Connection": "close",
        }

        t_start = time.perf_counter()
        conn = self._connect()
        try:
            conn.request(
                "POST",
                f"{self.base_path}/v1/chat/completions",
                body=body_bytes,
                headers=headers,
            )
            resp = conn.getresponse()
            ctype = (resp.getheader("Content-Type") or "").lower()

            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")[:400]
                m.wall_ms = (time.perf_counter() - t_start) * 1000.0
                m.http_error = f"HTTP {resp.status}: {err_body}"
                return m

            if m.used_streaming and "text/event-stream" in ctype:
                self._consume_sse(resp, t_start, m)
            else:
                m.used_streaming = False
                raw_body = resp.read().decode("utf-8", errors="replace")
                t_end = time.perf_counter()
                m.wall_ms = (t_end - t_start) * 1000.0
                self._parse_json_response(raw_body, m)
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            m.wall_ms = (time.perf_counter() - t_start) * 1000.0
            m.http_error = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()

        # Post-process thinking & repetition flags
        m.raw_text = m.text
        stripped, unclosed_think = strip_thinking(m.text)
        m.text = stripped
        m.unclosed_thinking = unclosed_think
        m.loop_detected = detect_repetition_loop(m.raw_text)
        if m.finish_reason == "length":
            m.truncated = True
        return m

    def _apply_usage_and_timings(
        self, obj: dict[str, Any], m: CompletionMetrics
    ) -> None:
        usage = obj.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                m.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                m.completion_tokens = int(usage["completion_tokens"])
        timings = obj.get("timings")
        if isinstance(timings, dict):
            if timings.get("prompt_per_second"):
                m.prefill_tok_s = float(timings["prompt_per_second"])
            if timings.get("predicted_per_second"):
                m.decode_tok_s = float(timings["predicted_per_second"])
            if timings.get("vision_encode_ms") is not None:
                m.vision_encode_ms = float(timings["vision_encode_ms"])
            if timings.get("eagle_acceptance_rate") is not None:
                m.eagle_acceptance_rate = float(timings["eagle_acceptance_rate"])
            if timings.get("eagle_tau") is not None:
                m.eagle_tau = float(timings["eagle_tau"])
            if timings.get("prompt_ms") and m.ttft_ms == 0.0:
                m.ttft_ms = float(timings["prompt_ms"])

    def _consume_sse(
        self, resp: http.client.HTTPResponse, t_start: float, m: CompletionMetrics
    ) -> None:
        parts: list[str] = []
        t_first: float | None = None
        sse_chunks = 0

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "error" in chunk:
                err_obj = chunk["error"]
                m.http_error = str(
                    err_obj.get("message", err_obj)
                    if isinstance(err_obj, dict)
                    else err_obj
                )
                break

            self._apply_usage_and_timings(chunk, m)
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                c0 = choices[0]
                delta = c0.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(str(piece))
                    sse_chunks += 1
                elif delta.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    sse_chunks += 1
                fr = c0.get("finish_reason")
                if fr:
                    m.finish_reason = str(fr)

        t_end = time.perf_counter()
        m.wall_ms = (t_end - t_start) * 1000.0
        m.text = "".join(parts)
        if t_first is not None:
            m.ttft_ms = (t_first - t_start) * 1000.0
        else:
            m.ttft_ms = m.wall_ms

        if m.completion_tokens == 0:
            m.completion_tokens = sse_chunks

        # Client-side decode tok/s fallback if server did not supply `timings.predicted_per_second`
        if m.decode_tok_s <= 0.0 and m.completion_tokens > 0:
            if (
                t_first is not None
                and m.completion_tokens >= 2
                and (t_end - t_first) > 1e-6
            ):
                m.decode_tok_s = (m.completion_tokens - 1) / (t_end - t_first)
            elif m.wall_ms > 0:
                m.decode_tok_s = m.completion_tokens / (m.wall_ms / 1000.0)

    def _parse_json_response(self, raw_body: str, m: CompletionMetrics) -> None:
        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            m.http_error = f"Invalid JSON response: {exc}"
            return
        if "error" in data:
            err_obj = data["error"]
            m.http_error = str(
                err_obj.get("message", err_obj)
                if isinstance(err_obj, dict)
                else err_obj
            )
            return
        self._apply_usage_and_timings(data, m)
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            m.text = str(msg.get("content") or "")
            m.finish_reason = str(choices[0].get("finish_reason") or "")
        if m.ttft_ms == 0.0:
            m.ttft_ms = m.wall_ms
        if m.completion_tokens == 0 and m.text:
            m.completion_tokens = max(1, len(m.text) // 4)
        if m.decode_tok_s <= 0.0 and m.completion_tokens > 0 and m.wall_ms > 0:
            m.decode_tok_s = m.completion_tokens / (m.wall_ms / 1000.0)


# ---------------------------------------------------------------------------
# Subprocess Compilers & Isolated Test Runners (Python, Rust, C++20, Vision)
# ---------------------------------------------------------------------------


def _find_vcvars64() -> Path | None:
    candidates = [
        Path(
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    if vswhere.is_file():
        try:
            proc = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
                check=False,
            )
            install = proc.stdout.strip()
            if install:
                vcvars = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if vcvars.is_file():
                    return vcvars
        except OSError:
            pass
    return None


def _env_get_ci(env: dict[str, str], key: str) -> str:
    kl = key.lower()
    for k, v in env.items():
        if k.lower() == kl:
            return v
    return ""


def get_msvc_env() -> tuple[str, dict[str, str]] | None:
    global _MSVC_ENV_CACHE, _MSVC_CHECKED
    with _MSVC_ENV_LOCK:
        if _MSVC_CHECKED:
            return _MSVC_ENV_CACHE
        _MSVC_CHECKED = True
        if os.name != "nt":
            _MSVC_ENV_CACHE = None
            return None
        existing_cl = shutil.which("cl.exe")
        if (
            existing_cl
            and _env_get_ci(dict(os.environ), "INCLUDE")
            and _env_get_ci(dict(os.environ), "LIB")
        ):
            _MSVC_ENV_CACHE = (existing_cl, dict(os.environ))
            return _MSVC_ENV_CACHE
        vcvars = _find_vcvars64()
        if vcvars is None:
            _MSVC_ENV_CACHE = None
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="sonic_vcvars_") as tmp_str:
                bat_path = Path(tmp_str) / "capture_msvc.cmd"
                bat_path.write_text(
                    f'@call "{vcvars}" >nul\r\n@set\r\n', encoding="utf-8"
                )
                proc = subprocess.run(
                    ["cmd.exe", "/d", "/c", str(bat_path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    check=False,
                )
            if proc.returncode != 0:
                _MSVC_ENV_CACHE = None
                return None
            env: dict[str, str] = {}
            for line in proc.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    if k:
                        env[k] = v
            path_val = _env_get_ci(env, "PATH")
            cl_path = shutil.which("cl.exe", path=path_val)
            if cl_path and _env_get_ci(env, "INCLUDE") and _env_get_ci(env, "LIB"):
                _MSVC_ENV_CACHE = (cl_path, env)
                return _MSVC_ENV_CACHE
        except (OSError, subprocess.TimeoutExpired):
            pass
        _MSVC_ENV_CACHE = None
        return None


def _classify_python_error(
    stderr: str,
    truncated: bool,
    loop_detected: bool,
    unclosed_thinking: bool,
) -> str:
    if unclosed_thinking or loop_detected:
        return "truncation_or_loop"
    if any(tok in stderr for tok in ("SyntaxError:", "IndentationError:", "TabError:")):
        return "truncation_or_loop" if truncated else "syntax"
    if "AssertionError" in stderr:
        return "assertion"
    if truncated:
        return "truncation_or_loop"
    return "logic"


def _compact_error(text: str, max_chars: int = 360) -> str:
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    snippet = " | ".join(lines[-4:])
    if len(snippet) > max_chars:
        return snippet[-max_chars:]
    return snippet


def run_python_isolated(
    source_code: str,
    timeout_s: float,
    *,
    truncated: bool = False,
    loop_detected: bool = False,
    unclosed_thinking: bool = False,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sonic_eval_py_") as tmp_str:
        tmp_dir = Path(tmp_str)
        script_path = tmp_dir / "eval_task.py"
        script_path.write_text(source_code, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp_str,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                "timeout",
                f"Python subprocess exceeded {timeout_s:.1f}s timeout",
                (time.perf_counter() - t0) * 1000.0,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode == 0:
            return True, "pass", "ok", elapsed_ms
        err_text = proc.stderr or proc.stdout or f"exit code {proc.returncode}"
        cat = _classify_python_error(
            err_text, truncated, loop_detected, unclosed_thinking
        )
        return False, cat, _compact_error(err_text), elapsed_ms


def run_rust_isolated(
    candidate_code: str,
    test_code: str,
    compile_timeout_s: float,
    run_timeout_s: float,
    *,
    truncated: bool = False,
    loop_detected: bool = False,
    unclosed_thinking: bool = False,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    rustc = shutil.which("rustc")
    if not rustc:
        return False, "compile_error", "rustc not found on PATH", 0.0

    # Rename test module uniquely so candidate's own `mod tests` cannot collide
    patched_test = re.sub(
        r"\bmod\s+tests\b", "mod __sonic_eval_tests", test_code, count=1
    )
    combined = candidate_code.rstrip() + "\n\n" + patched_test + "\n"

    with tempfile.TemporaryDirectory(prefix="sonic_eval_rs_") as tmp_str:
        tmp_dir = Path(tmp_str)
        src_path = tmp_dir / "lib.rs"
        exe_path = tmp_dir / ("test_bin.exe" if os.name == "nt" else "test_bin")
        src_path.write_text(combined, encoding="utf-8")

        try:
            cproc = subprocess.run(
                [
                    rustc,
                    "--edition=2021",
                    "--test",
                    "-O",
                    str(src_path),
                    "-o",
                    str(exe_path),
                ],
                cwd=tmp_str,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=compile_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                "timeout",
                f"rustc exceeded {compile_timeout_s:.1f}s compile timeout",
                (time.perf_counter() - t0) * 1000.0,
            )

        if cproc.returncode != 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cat = (
                "truncation_or_loop"
                if (truncated or loop_detected or unclosed_thinking)
                else "compile_error"
            )
            return False, cat, _compact_error(cproc.stderr or cproc.stdout), elapsed_ms

        try:
            rproc = subprocess.run(
                [str(exe_path), "--nocapture"],
                cwd=tmp_str,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=run_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                "timeout",
                f"Rust test binary exceeded {run_timeout_s:.1f}s timeout",
                (time.perf_counter() - t0) * 1000.0,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rproc.returncode == 0:
            return True, "pass", "ok", elapsed_ms
        out_all = (rproc.stdout + "\n" + rproc.stderr).strip()
        cat = (
            "assertion"
            if (
                "assertion" in out_all.lower()
                or "panicked" in out_all.lower()
                or "FAILED" in out_all
            )
            else "logic"
        )
        return False, cat, _compact_error(out_all), elapsed_ms


def run_cpp_isolated(
    candidate_code: str,
    test_code: str,
    compile_timeout_s: float,
    run_timeout_s: float,
    *,
    truncated: bool = False,
    loop_detected: bool = False,
    unclosed_thinking: bool = False,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    msvc_info = get_msvc_env() if os.name == "nt" else None
    gxx = (
        None
        if msvc_info is not None
        else (shutil.which("g++") or shutil.which("clang++"))
    )
    if msvc_info is None and gxx is None:
        return False, "compile_error", "Neither MSVC cl.exe nor g++/clang++ found", 0.0

    combined = (
        CPP_NO_DIALOG_PREAMBLE
        + "\n"
        + candidate_code.rstrip()
        + "\n\n"
        + test_code
        + "\n"
    )

    with tempfile.TemporaryDirectory(prefix="sonic_eval_cpp_") as tmp_str:
        tmp_dir = Path(tmp_str)
        src_path = tmp_dir / "solution.cpp"
        exe_path = tmp_dir / ("test_cpp.exe" if os.name == "nt" else "test_cpp")
        src_path.write_text(combined, encoding="utf-8")

        if msvc_info is not None:
            cl_exe, compile_env = msvc_info
            compile_cmd = [
                cl_exe,
                "/nologo",
                "/std:c++20",
                "/EHsc",
                "/O2",
                "/W3",
                str(src_path),
                f"/Fe:{exe_path}",
                f"/Fo:{tmp_dir / 'solution.obj'}",
            ]
        else:
            assert gxx is not None
            compile_cmd = [
                gxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-pthread",
                str(src_path),
                "-o",
                str(exe_path),
            ]
            compile_env = dict(os.environ)

        try:
            cproc = subprocess.run(
                compile_cmd,
                cwd=tmp_str,
                env=compile_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=compile_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                "timeout",
                f"C++ compiler exceeded {compile_timeout_s:.1f}s timeout",
                (time.perf_counter() - t0) * 1000.0,
            )

        if cproc.returncode != 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cat = (
                "truncation_or_loop"
                if (truncated or loop_detected or unclosed_thinking)
                else "compile_error"
            )
            return (
                False,
                cat,
                _compact_error(cproc.stdout + "\n" + cproc.stderr),
                elapsed_ms,
            )

        try:
            rproc = subprocess.run(
                [str(exe_path)],
                cwd=tmp_str,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=run_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                False,
                "timeout",
                f"C++ test binary exceeded {run_timeout_s:.1f}s timeout",
                (time.perf_counter() - t0) * 1000.0,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rproc.returncode == 0:
            return True, "pass", "ok", elapsed_ms
        err_all = (rproc.stderr + "\n" + rproc.stdout).strip()
        if "assertion" in err_all.lower() or rproc.returncode == 3:
            cat = "assertion"
        else:
            cat = "logic"
        return (
            False,
            cat,
            _compact_error(err_all or f"exit code {rproc.returncode}"),
            elapsed_ms,
        )


def score_vision_rubric(
    response_text: str, rubric: dict[str, Any]
) -> tuple[bool, str, str]:
    normalized = " ".join(response_text.lower().split())
    missing: list[str] = []
    for grp in rubric.get("required_regex_groups", []):
        name = str(grp.get("name", "check"))
        patterns = grp.get("patterns", [])
        if not any(re.search(pat, normalized, re.IGNORECASE) for pat in patterns):
            missing.append(name)
    forbidden_hits: list[str] = []
    for fpat in rubric.get("forbidden_patterns", []):
        if re.search(fpat, normalized, re.IGNORECASE):
            forbidden_hits.append(fpat)

    if not missing and not forbidden_hits:
        return True, "pass", "all rubric checks passed"
    parts: list[str] = []
    if missing:
        parts.append("missing=" + ",".join(missing))
    if forbidden_hits:
        parts.append("forbidden=" + ",".join(forbidden_hits))
    return False, "rubric_fail", "; ".join(parts)


# ---------------------------------------------------------------------------
# Suite Evaluators
# ---------------------------------------------------------------------------


def build_humaneval_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": (
                "You are an expert Python programmer. Complete the given Python function cleanly and accurately. "
                "Output ONLY valid Python code inside a single ```python code block with no explanations or tests."
            ),
        },
        {
            "role": "user",
            "content": (
                "Complete the following Python function according to its docstring:\n\n"
                f"```python\n{task['prompt']}```"
            ),
        },
    ]


def build_mbpp_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    imports = task.get("test_imports") or []
    example_test = (task.get("test_list") or [""])[0]
    imp_block = ("\n".join(imports) + "\n") if imports else ""
    return [
        {
            "role": "system",
            "content": (
                "You are an expert Python programmer. Write a clean, self-contained Python solution. "
                "Output ONLY valid Python code inside a single ```python code block with no explanations or test asserts."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{task['prompt']}\n\n"
                "Your implementation must use the exact function name and signature shown in this test:\n"
                f"```python\n{imp_block}{example_test}\n```"
            ),
        },
    ]


def build_hard_messages(task: dict[str, Any]) -> list[dict[str, Any]]:
    lang = task["language"]
    if lang == "python":
        sys_msg = (
            "You are an expert competitive programmer and Python systems engineer. "
            "Output ONLY a single ```python code block implementing the exact requested function or class "
            "with all necessary standard-library imports. Do not include main() or tests."
        )
    elif lang == "rust":
        sys_msg = (
            "You are an expert Rust systems programmer. "
            "Output ONLY a single ```rust code block using only the Rust standard library (`std`). "
            "Do not include `fn main()` or `#[cfg(test)]` modules."
        )
    else:
        sys_msg = (
            "You are an expert C++20 and GPU systems engineer. "
            "Output ONLY a single ```cpp code block using only standard C++20 headers. "
            "Do not include `int main()`."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]


def build_vision_messages(
    task: dict[str, Any], datasets_dir: Path
) -> list[dict[str, Any]]:
    img_path = datasets_dir / task["image_relpath"]
    if not img_path.is_file():
        raise FileNotFoundError(f"Vision image not found: {img_path}")
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    ext = img_path.suffix.lower().lstrip(".")
    mime = (
        "image/png"
        if ext == "png"
        else ("image/jpeg" if ext in ("jpg", "jpeg") else "image/x-portable-pixmap")
    )
    return [
        {
            "role": "system",
            "content": "You are a precise visual analysis assistant. Answer directly, accurately, and concisely.",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                },
                {"type": "text", "text": task["prompt"]},
            ],
        },
    ]


def evaluate_humaneval_task(
    task: dict[str, Any],
    metrics: CompletionMetrics,
    py_timeout: float,
) -> EvalOutcome:
    tid = str(task["task_id"])
    if metrics.http_error:
        return EvalOutcome(
            "humaneval",
            tid,
            "python",
            "humaneval",
            False,
            "http_error",
            metrics.http_error,
            0.0,
            metrics,
        )

    code, unclosed_fence = extract_code(metrics.text, "python", task["entry_point"])
    if unclosed_fence:
        metrics.truncated = True
    stitched = stitch_humaneval(task["prompt"], task["entry_point"], code)
    full_src = stitched + "\n\n" + task["test"] + f"\n\ncheck({task['entry_point']})\n"
    passed, cat, detail, eval_ms = run_python_isolated(
        full_src,
        py_timeout,
        truncated=metrics.truncated,
        loop_detected=metrics.loop_detected,
        unclosed_thinking=metrics.unclosed_thinking,
    )
    return EvalOutcome(
        suite="humaneval",
        task_id=tid,
        language="python",
        category="humaneval",
        passed=passed,
        error_category=cat,
        detail=detail,
        eval_ms=eval_ms,
        metrics=metrics,
        extracted_code_preview=code[:240],
    )


def evaluate_mbpp_task(
    task: dict[str, Any],
    metrics: CompletionMetrics,
    py_timeout: float,
) -> EvalOutcome:
    tid = f"MBPP/{task['task_id']}"
    if metrics.http_error:
        return EvalOutcome(
            "mbpp",
            tid,
            "python",
            "mbpp",
            False,
            "http_error",
            metrics.http_error,
            0.0,
            metrics,
        )

    code, unclosed_fence = extract_code(metrics.text, "python")
    if unclosed_fence:
        metrics.truncated = True
    imports = "\n".join(task.get("test_imports") or [])
    tests = "\n".join(task.get("test_list") or [])
    full_src = (imports + "\n" if imports else "") + code + "\n\n" + tests + "\n"
    passed, cat, detail, eval_ms = run_python_isolated(
        full_src,
        py_timeout,
        truncated=metrics.truncated,
        loop_detected=metrics.loop_detected,
        unclosed_thinking=metrics.unclosed_thinking,
    )
    return EvalOutcome(
        suite="mbpp",
        task_id=tid,
        language="python",
        category="mbpp",
        passed=passed,
        error_category=cat,
        detail=detail,
        eval_ms=eval_ms,
        metrics=metrics,
        extracted_code_preview=code[:240],
    )


def evaluate_hard_task(
    task: dict[str, Any],
    metrics: CompletionMetrics,
    py_timeout: float,
    compile_timeout: float,
    native_timeout: float,
) -> EvalOutcome:
    tid = str(task["task_id"])
    lang = str(task["language"])
    cat_name = str(task.get("category", lang))
    if metrics.http_error:
        return EvalOutcome(
            "hard",
            tid,
            lang,
            cat_name,
            False,
            "http_error",
            metrics.http_error,
            0.0,
            metrics,
        )

    code, unclosed_fence = extract_code(
        metrics.text, lang, str(task.get("entry_point", ""))
    )
    if unclosed_fence:
        metrics.truncated = True

    if lang == "python":
        full_src = code + "\n\n" + task["test"] + "\n"
        passed, cat, detail, eval_ms = run_python_isolated(
            full_src,
            py_timeout,
            truncated=metrics.truncated,
            loop_detected=metrics.loop_detected,
            unclosed_thinking=metrics.unclosed_thinking,
        )
    elif lang == "rust":
        passed, cat, detail, eval_ms = run_rust_isolated(
            code,
            task["test"],
            compile_timeout,
            native_timeout,
            truncated=metrics.truncated,
            loop_detected=metrics.loop_detected,
            unclosed_thinking=metrics.unclosed_thinking,
        )
    elif lang == "cpp":
        passed, cat, detail, eval_ms = run_cpp_isolated(
            code,
            task["test"],
            compile_timeout,
            native_timeout,
            truncated=metrics.truncated,
            loop_detected=metrics.loop_detected,
            unclosed_thinking=metrics.unclosed_thinking,
        )
    else:
        passed, cat, detail, eval_ms = (
            False,
            "logic",
            f"Unsupported language: {lang}",
            0.0,
        )

    return EvalOutcome(
        suite="hard",
        task_id=tid,
        language=lang,
        category=cat_name,
        passed=passed,
        error_category=cat,
        detail=detail,
        eval_ms=eval_ms,
        metrics=metrics,
        extracted_code_preview=code[:240],
    )


def evaluate_vision_task(
    task: dict[str, Any],
    metrics: CompletionMetrics,
) -> EvalOutcome:
    tid = str(task["task_id"])
    cat_name = str(task.get("category", "vision"))
    if metrics.http_error:
        return EvalOutcome(
            "vision",
            tid,
            "vision",
            cat_name,
            False,
            "http_error",
            metrics.http_error,
            0.0,
            metrics,
        )
    t0 = time.perf_counter()
    if metrics.unclosed_thinking or metrics.loop_detected:
        passed, err_cat, detail = (
            False,
            "truncation_or_loop",
            "unclosed thinking or repetition loop",
        )
    else:
        passed, err_cat, detail = score_vision_rubric(metrics.text, task["rubric"])
    eval_ms = (time.perf_counter() - t0) * 1000.0
    return EvalOutcome(
        suite="vision",
        task_id=tid,
        language="vision",
        category=cat_name,
        passed=passed,
        error_category=err_cat,
        detail=detail,
        eval_ms=eval_ms,
        metrics=metrics,
        extracted_code_preview=metrics.text[:240],
    )


# ---------------------------------------------------------------------------
# Aggregation & Live Markdown / JSON Reporting
# ---------------------------------------------------------------------------


def aggregate_outcomes(outcomes: list[EvalOutcome]) -> dict[str, Any]:
    total = len(outcomes)
    passed = sum(1 for o in outcomes if o.passed)
    ttfts = [o.metrics.ttft_ms for o in outcomes if o.metrics.ttft_ms > 0]
    tps_list = [o.metrics.decode_tok_s for o in outcomes if o.metrics.decode_tok_s > 0]
    tau_list = [o.metrics.eagle_tau for o in outcomes if o.metrics.eagle_tau > 0]
    vis_list = [
        o.metrics.vision_encode_ms for o in outcomes if o.metrics.vision_encode_ms > 0
    ]
    total_gen_toks = sum(o.metrics.completion_tokens for o in outcomes)
    err_counts: dict[str, int] = {}
    for o in outcomes:
        if not o.passed:
            err_counts[o.error_category] = err_counts.get(o.error_category, 0) + 1
    return {
        "total": total,
        "passed": passed,
        "pass_rate_pct": round((100.0 * passed / total), 2) if total else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "avg_decode_tok_s": round(sum(tps_list) / len(tps_list), 2)
        if tps_list
        else 0.0,
        "avg_eagle_tau": round(sum(tau_list) / len(tau_list), 3) if tau_list else 0.0,
        "avg_vision_encode_ms": round(sum(vis_list) / len(vis_list), 2)
        if vis_list
        else 0.0,
        "total_completion_tokens": total_gen_toks,
        "error_breakdown": err_counts,
    }


def write_reports(
    report_md: Path,
    report_json: Path,
    meta: dict[str, Any],
    outcomes: list[EvalOutcome],
) -> dict[str, Any]:
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    suites_present: list[str] = []
    for s in VALID_SUITES:
        if any(o.suite == s for o in outcomes):
            suites_present.append(s)

    per_suite = {
        s: aggregate_outcomes([o for o in outcomes if o.suite == s])
        for s in suites_present
    }
    overall = aggregate_outcomes(outcomes)

    hard_outcomes = [o for o in outcomes if o.suite == "hard"]
    hard_by_lang = {
        lang: aggregate_outcomes([o for o in hard_outcomes if o.language == lang])
        for lang in ("python", "rust", "cpp")
        if any(o.language == lang for o in hard_outcomes)
    }

    payload = {
        "metadata": meta,
        "overall": overall,
        "suites": per_suite,
        "hard_by_language": hard_by_lang,
        "results": [asdict(o) for o in outcomes],
    }
    report_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Render live Markdown report
    lines: list[str] = [
        "# Sonic Coding & Multimodal Intelligence Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        f"- **Endpoint**: `{meta['url']}` (`model={meta['model']}`, `stream={meta['stream']}`)",
        f"- **Sampling**: `temp={meta['temperature']}`, `top_p={meta['top_p']}`, `max_tokens={meta['max_tokens']}`, `thinking={meta['thinking_mode']}`",
        f"- **Selection**: `suites={','.join(meta['suites'])}`, `limit={meta['limit']}` (`{meta['slice_mode']}`)",
        "",
        "## Scoreboard Summary",
        "",
        "| Suite | Passed / Total | Pass@1 (%) | Avg TTFT (ms) | Avg Decode (tok/s) | Avg EAGLE tau | Error Breakdown |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in suites_present:
        st = per_suite[s]
        errs = (
            ", ".join(f"{k}:{v}" for k, v in sorted(st["error_breakdown"].items()))
            or "none"
        )
        tau_s = f"{st['avg_eagle_tau']:.2f}" if st["avg_eagle_tau"] > 0 else "-"
        lines.append(
            f"| **{s}** | {st['passed']} / {st['total']} | {st['pass_rate_pct']:.2f}% | "
            f"{st['avg_ttft_ms']:.1f} | {st['avg_decode_tok_s']:.2f} | {tau_s} | {errs} |"
        )
    overall_errs = (
        ", ".join(f"{k}:{v}" for k, v in sorted(overall["error_breakdown"].items()))
        or "none"
    )
    overall_tau = (
        f"{overall['avg_eagle_tau']:.2f}" if overall["avg_eagle_tau"] > 0 else "-"
    )
    lines.append(
        f"| **OVERALL** | **{overall['passed']} / {overall['total']}** | **{overall['pass_rate_pct']:.2f}%** | "
        f"**{overall['avg_ttft_ms']:.1f}** | **{overall['avg_decode_tok_s']:.2f}** | **{overall_tau}** | {overall_errs} |"
    )

    if hard_by_lang:
        lines.extend(
            [
                "",
                "## Hard Suite Breakdown by Language",
                "",
                "| Language | Passed / Total | Pass@1 (%) | Avg Decode (tok/s) | Error Breakdown |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for lang, st in hard_by_lang.items():
            errs = (
                ", ".join(f"{k}:{v}" for k, v in sorted(st["error_breakdown"].items()))
                or "none"
            )
            lines.append(
                f"| `{lang}` | {st['passed']} / {st['total']} | {st['pass_rate_pct']:.2f}% | "
                f"{st['avg_decode_tok_s']:.2f} | {errs} |"
            )

    vision_outcomes = [o for o in outcomes if o.suite == "vision"]
    if vision_outcomes:
        lines.extend(
            [
                "",
                "## Vision Intelligence Tasks",
                "",
                "| Task ID | Status | Vision Enc (ms) | TTFT (ms) | Decode (tok/s) | Detail |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for o in vision_outcomes:
            status = "PASS" if o.passed else f"FAIL ({o.error_category})"
            v_ms = (
                f"{o.metrics.vision_encode_ms:.1f}"
                if o.metrics.vision_encode_ms > 0
                else "-"
            )
            lines.append(
                f"| `{o.task_id}` | {status} | {v_ms} | {o.metrics.ttft_ms:.1f} | "
                f"{o.metrics.decode_tok_s:.2f} | {o.detail.replace('|', '/')} |"
            )

    failures = [o for o in outcomes if not o.passed]
    if failures:
        lines.extend(
            [
                "",
                f"## Failure Diagnostics ({len(failures)} failed)",
                "",
                "| Task ID | Suite | Lang | Category | Tok | Decode (t/s) | Detail |",
                "|---|---|---|---|---:|---:|---|",
            ]
        )
        for o in failures[:100]:
            detail_clean = o.detail.replace("|", "/").replace("\n", " ")[:180]
            lines.append(
                f"| `{o.task_id}` | {o.suite} | {o.language} | `{o.error_category}` | "
                f"{o.metrics.completion_tokens} | {o.metrics.decode_tok_s:.1f} | {detail_clean} |"
            )

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Built-in CPU-Only Self-Test Suite (Mock OpenAI SSE + Non-Streaming Server)
# ---------------------------------------------------------------------------


def run_self_test(
    datasets_dir: Path, py_timeout: float, compile_timeout: float, native_timeout: float
) -> int:
    print("[self-test] 1. Verifying dataset manifest & checksums...")
    manifest_res = verify_dataset_manifest(datasets_dir)
    if not manifest_res["verified"]:
        print(f"[self-test] FAIL manifest verification: {manifest_res}")
        return 1
    he_all = load_humaneval(datasets_dir)
    mbpp_all = load_mbpp(datasets_dir)
    hard_all = load_hard_suite(datasets_dir, "all")
    vision_all = load_vision_suite(datasets_dir)
    assert len(he_all) == 164, f"Expected 164 HumanEval, got {len(he_all)}"
    assert len(mbpp_all) == 427, f"Expected 427 MBPP, got {len(mbpp_all)}"
    assert len(hard_all) == 24, f"Expected 24 Hard tasks, got {len(hard_all)}"
    assert len(vision_all) == 4, f"Expected 4 Vision tasks, got {len(vision_all)}"
    print(
        f"[self-test] OK datasets verified: HumanEval={len(he_all)}, "
        f"MBPP={len(mbpp_all)}, Hard={len(hard_all)} (12 Py / 6 Rust / 6 C++20), Vision={len(vision_all)}"
    )

    # Map prompt fingerprint -> deterministic mock reply
    response_map: dict[str, dict[str, Any]] = {}
    vision_png_verified: list[bool] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps(
                    {"object": "list", "data": [{"id": "mock-muse-glimmer-30b"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen)
            req = json.loads(raw.decode("utf-8"))
            user_msg = req["messages"][-1]["content"]
            if isinstance(user_msg, list):
                text_part = ""
                for part in user_msg:
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        if url.startswith("data:image/png;base64,"):
                            decoded = base64.b64decode(url.split(",", 1)[1])
                            vision_png_verified.append(
                                decoded.startswith(b"\x89PNG\r\n\x1a\n")
                            )
                    elif part.get("type") == "text":
                        text_part += part.get("text", "")
                key = text_part
            else:
                key = str(user_msg)

            spec = response_map.get(key)
            if spec is None:
                self.send_response(400)
                err = json.dumps({"error": "unmapped mock prompt"}).encode("utf-8")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            reply_text = str(spec["text"])
            finish_reason = str(spec.get("finish_reason", "stop"))
            is_vision = isinstance(user_msg, list)
            timings = {
                "prompt_ms": 12.5,
                "prompt_per_second": 280.0,
                "predicted_ms": 45.0,
                "predicted_per_second": 88.4,
                "vision_encode_ms": 620.0 if is_vision else 0.0,
                "eagle_acceptance_rate": 0.72,
                "eagle_tau": 3.45,
            }
            usage = {
                "prompt_tokens": 64,
                "completion_tokens": max(4, len(reply_text) // 4),
                "total_tokens": 64 + max(4, len(reply_text) // 4),
            }

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                step = max(8, len(reply_text) // 8)
                for idx in range(0, len(reply_text), step):
                    piece = reply_text[idx : idx + step]
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": "mock-muse-glimmer-30b",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": None,
                            }
                        ],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                final_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": "mock-muse-glimmer-30b",
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": finish_reason}
                    ],
                    "usage": usage,
                    "timings": timings,
                }
                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": "mock-muse-glimmer-30b",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply_text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": usage,
                        "timings": timings,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        stream_client = OpenAIChatClient(base_url, timeout=30.0, stream=True)
        nonstream_client = OpenAIChatClient(base_url, timeout=30.0, stream=False)

        # ---- PASS 1: Canonical Solutions (must pass 100%!) ----
        print(
            "[self-test] 2. Testing CANONICAL solutions across HumanEval, MBPP, Hard (Py/Rust/C++20), Vision..."
        )
        he_sample_indices = [0, 1, 10, 32, 50, 100, 130, 163]
        he_sample = [he_all[i] for i in he_sample_indices]
        mbpp_sample = stratified_slice(mbpp_all, 8, "stratified")

        canonical_outcomes: list[EvalOutcome] = []

        # HumanEval canonical: test full-def chat style, body-only completion style, and <think> stripping!
        for idx, task in enumerate(he_sample):
            msgs = build_humaneval_messages(task)
            key = msgs[-1]["content"]
            if idx % 3 == 0:
                # Chat-style full function in fenced block
                reply = f"```python\n{task['prompt']}{task['canonical_solution']}\n```"
            elif idx % 3 == 1:
                # Raw completion-style function body only (no def header!)
                reply = task["canonical_solution"]
            else:
                # Thinking block + fenced full function (tests HumanEval/32 helper poly() too!)
                reply = (
                    "<think>Let me solve this carefully step by step.</think>\n"
                    f"```python\n{task['prompt']}{task['canonical_solution']}\n```"
                )
            response_map[key] = {"text": reply, "finish_reason": "stop"}
            cli = stream_client if idx % 2 == 0 else nonstream_client
            m = cli.chat_completion(
                msgs, temperature=0.0, max_tokens=1024, enable_thinking=False
            )
            out = evaluate_humaneval_task(task, m, py_timeout)
            canonical_outcomes.append(out)
            if not out.passed:
                print(
                    f"[self-test] FAIL HumanEval canonical {out.task_id}: {out.error_category} | {out.detail}"
                )
                return 1
        print(
            f"[self-test]   HumanEval canonical: {len(he_sample)}/{len(he_sample)} PASS (SSE + non-SSE + body/full stitching)"
        )

        # MBPP canonical
        for idx, task in enumerate(mbpp_sample):
            msgs = build_mbpp_messages(task)
            key = msgs[-1]["content"]
            response_map[key] = {
                "text": f"```python\n{task['code']}\n```",
                "finish_reason": "stop",
            }
            cli = stream_client if idx % 2 == 0 else nonstream_client
            m = cli.chat_completion(
                msgs, temperature=0.0, max_tokens=1024, enable_thinking=False
            )
            out = evaluate_mbpp_task(task, m, py_timeout)
            canonical_outcomes.append(out)
            if not out.passed:
                print(
                    f"[self-test] FAIL MBPP canonical {out.task_id}: {out.error_category} | {out.detail}"
                )
                return 1
        print(
            f"[self-test]   MBPP canonical: {len(mbpp_sample)}/{len(mbpp_sample)} PASS"
        )

        # ALL 24 Hard canonical solutions (12 Python + 6 Rust via rustc --test + 6 C++20 via MSVC cl.exe)
        for task in hard_all:
            msgs = build_hard_messages(task)
            key = msgs[-1]["content"]
            lang_tag = task["language"]
            response_map[key] = {
                "text": f"```{lang_tag}\n{task['canonical_solution']}\n```",
                "finish_reason": "stop",
            }
            m = stream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=2048, enable_thinking=False
            )
            out = evaluate_hard_task(
                task, m, py_timeout, compile_timeout, native_timeout
            )
            canonical_outcomes.append(out)
            if not out.passed:
                print(
                    f"[self-test] FAIL Hard canonical {out.task_id} ({out.language}): {out.error_category} | {out.detail}"
                )
                return 1
        print(
            f"[self-test]   Hard canonical: {len(hard_all)}/{len(hard_all)} PASS (12 Py + 6 Rust rustc + 6 C++20 cl.exe)"
        )

        # ALL 4 Vision canonical responses (verifying real PNG data URI transmission)
        for task in vision_all:
            msgs = build_vision_messages(task, datasets_dir)
            key = msgs[-1]["content"][1]["text"]
            response_map[key] = {
                "text": task["canonical_response"],
                "finish_reason": "stop",
            }
            m = stream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=512, enable_thinking=False
            )
            out = evaluate_vision_task(task, m)
            canonical_outcomes.append(out)
            if not out.passed:
                print(
                    f"[self-test] FAIL Vision canonical {out.task_id}: {out.error_category} | {out.detail}"
                )
                return 1
        if len(vision_png_verified) != len(vision_all) or not all(vision_png_verified):
            print(f"[self-test] FAIL Vision PNG base64 check: {vision_png_verified}")
            return 1
        print(
            f"[self-test]   Vision canonical: {len(vision_all)}/{len(vision_all)} PASS (PNG base64 payloads verified)"
        )

        # Verify report writer generates valid Markdown + JSON cleanly in a temp dir
        with tempfile.TemporaryDirectory(prefix="sonic_eval_rep_") as rep_tmp:
            rep_md = Path(rep_tmp) / "report.md"
            rep_js = Path(rep_tmp) / "results.json"
            meta = {
                "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "url": base_url,
                "model": "mock-muse-glimmer-30b",
                "stream": True,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 1024,
                "thinking_mode": "off",
                "suites": list(VALID_SUITES),
                "limit": 0,
                "slice_mode": "stratified",
            }
            written = write_reports(rep_md, rep_js, meta, canonical_outcomes)
            assert written["overall"]["passed"] == len(canonical_outcomes)
            assert written["overall"]["pass_rate_pct"] == 100.0
            assert rep_md.is_file() and "## Scoreboard Summary" in rep_md.read_text(
                encoding="utf-8"
            )
            assert rep_js.is_file() and json.loads(rep_js.read_text(encoding="utf-8"))[
                "overall"
            ]["passed"] == len(canonical_outcomes)

        # ---- PASS 2: Deliberate Bugs (must catch 100% cleanly with exact categories!) ----
        print(
            "[self-test] 3. Testing DELIBERATE BUG catching & error categorization..."
        )

        # 3a. HumanEval error categories: assertion, syntax, timeout, truncation_or_loop
        he_bug_cases = [
            (he_all[0], "    return False\n", "stop", "assertion"),
            (he_all[1], "    def broken(:\n        pass\n", "stop", "syntax"),
            (he_all[2], "    while True:\n        pass\n", "stop", "timeout"),
            (
                he_all[3],
                "```python\n" + ("    x = 1 + 1 + 1 + 1 + 1 + 1\n" * 20),
                "length",
                "truncation_or_loop",
            ),
        ]
        for task, bad_reply, fr, expected_cat in he_bug_cases:
            msgs = build_humaneval_messages(task)
            response_map[msgs[-1]["content"]] = {"text": bad_reply, "finish_reason": fr}
            m = stream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=256, enable_thinking=False
            )
            out = evaluate_humaneval_task(
                task, m, py_timeout=0.8 if expected_cat == "timeout" else py_timeout
            )
            if out.passed or out.error_category != expected_cat:
                print(
                    f"[self-test] FAIL HumanEval bug test {task['task_id']}: "
                    f"expected fail/{expected_cat}, got passed={out.passed} cat={out.error_category} ({out.detail})"
                )
                return 1
        print(
            "[self-test]   HumanEval bug catching: 4/4 PASS (assertion, syntax, timeout, truncation_or_loop)"
        )

        # 3b. MBPP deliberate bugs (assertion + runtime logic error)
        mbpp_bug_cases = [
            (
                mbpp_all[0],
                "```python\ndef similar_elements(a, b):\n    return ()\n```",
                "assertion",
            ),
            (
                mbpp_all[1],
                "```python\ndef is_not_prime(n):\n    return 1 // 0\n```",
                "logic",
            ),
        ]
        for task, bad_reply, expected_cat in mbpp_bug_cases:
            msgs = build_mbpp_messages(task)
            response_map[msgs[-1]["content"]] = {
                "text": bad_reply,
                "finish_reason": "stop",
            }
            m = nonstream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=256, enable_thinking=False
            )
            out = evaluate_mbpp_task(task, m, py_timeout)
            if out.passed or out.error_category != expected_cat:
                print(
                    f"[self-test] FAIL MBPP bug test {task['task_id']}: "
                    f"expected fail/{expected_cat}, got passed={out.passed} cat={out.error_category}"
                )
                return 1
        print("[self-test]   MBPP bug catching: 2/2 PASS (assertion, logic)")

        # 3c. ALL 24 Hard buggy solutions must be caught!
        hard_bug_cats: dict[str, int] = {}
        for task in hard_all:
            msgs = build_hard_messages(task)
            lang_tag = task["language"]
            response_map[msgs[-1]["content"]] = {
                "text": f"```{lang_tag}\n{task['buggy_solution']}\n```",
                "finish_reason": "stop",
            }
            m = stream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=1024, enable_thinking=False
            )
            # Tight timeout (1.5s) on Python so O(n) / O(n^2) slow bugs fail fast
            out = evaluate_hard_task(
                task, m, min(py_timeout, 1.5), compile_timeout, native_timeout
            )
            if out.passed:
                print(
                    f"[self-test] FAIL Hard buggy solution unexpectedly PASSED: {task['task_id']}"
                )
                return 1
            hard_bug_cats[out.error_category] = (
                hard_bug_cats.get(out.error_category, 0) + 1
            )
        print(
            f"[self-test]   Hard bug catching: {len(hard_all)}/{len(hard_all)} CAUGHT ({hard_bug_cats})"
        )

        # 3d. ALL 4 Vision buggy responses must fail rubric!
        for task in vision_all:
            msgs = build_vision_messages(task, datasets_dir)
            key = msgs[-1]["content"][1]["text"]
            response_map[key] = {
                "text": task["buggy_response"],
                "finish_reason": "stop",
            }
            m = stream_client.chat_completion(
                msgs, temperature=0.0, max_tokens=256, enable_thinking=False
            )
            out = evaluate_vision_task(task, m)
            if out.passed or out.error_category != "rubric_fail":
                print(
                    f"[self-test] FAIL Vision buggy test {task['task_id']}: passed={out.passed} cat={out.error_category}"
                )
                return 1
        print(
            f"[self-test]   Vision bug catching: {len(vision_all)}/{len(vision_all)} CAUGHT (rubric_fail)"
        )

        print("[self-test] ALL CHECKS PASSED 100%!")
        return 0
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Live Benchmark Runner & CLI
# ---------------------------------------------------------------------------


def parse_suites(raw: str) -> list[str]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts or "all" in parts:
        return list(VALID_SUITES)
    out: list[str] = []
    for p in parts:
        if p not in VALID_SUITES:
            raise ValueError(
                f"Unknown suite {p!r}; valid options: {', '.join(VALID_SUITES)}, all"
            )
        if p not in out:
            out.append(p)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sonic Production Coding & Multimodal Intelligence Benchmark Suite",
    )
    p.add_argument(
        "--url",
        default="http://127.0.0.1:11435",
        help="OpenAI-compatible server base URL",
    )
    p.add_argument(
        "--suite",
        default="all",
        help="Benchmark suite(s): humaneval|mbpp|hard|vision|all (or comma-separated)",
    )
    p.add_argument(
        "--hard-lang",
        default="all",
        choices=("all", "python", "rust", "cpp"),
        help="Optional language filter for the Hard suite",
    )
    p.add_argument(
        "--limit", type=int, default=0, help="Max tasks per suite (0 = full suite)"
    )
    p.add_argument(
        "--slice-mode",
        default="stratified",
        choices=("stratified", "head"),
        help="How --limit selects tasks (default: stratified)",
    )
    p.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 greedy)",
    )
    p.add_argument(
        "--top-p", type=float, default=1.0, help="Nucleus top-p (default: 1.0)"
    )
    p.add_argument(
        "--max-tokens", type=int, default=1024, help="Max completion tokens per task"
    )
    p.add_argument("--seed", type=int, default=42, help="Sampling seed")
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="Explicitly disable model thinking mode per request",
    )
    p.add_argument(
        "--thinking",
        action="store_true",
        help="Explicitly enable model thinking mode per request",
    )
    p.add_argument(
        "--timeout", type=float, default=120.0, help="HTTP request timeout in seconds"
    )
    p.add_argument(
        "--py-timeout",
        type=float,
        default=5.0,
        help="Python test subprocess timeout (seconds)",
    )
    p.add_argument(
        "--compile-timeout",
        type=float,
        default=15.0,
        help="rustc/cl.exe compile timeout (seconds)",
    )
    p.add_argument(
        "--native-timeout",
        type=float,
        default=5.0,
        help="Compiled Rust/C++ binary timeout (seconds)",
    )
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable SSE streaming and use non-streaming JSON",
    )
    p.add_argument(
        "--no-reset-kv",
        action="store_true",
        help="Do not pass reset_kv=true between tasks",
    )
    p.add_argument(
        "--model",
        default="",
        help="Override model ID (auto-detected from /v1/models by default)",
    )
    p.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help="Dataset cache directory",
    )
    p.add_argument(
        "--report-md",
        type=Path,
        default=DEFAULT_REPORT_MD,
        help="Live Markdown report path",
    )
    p.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT_JSON,
        help="Structured JSON results path",
    )
    p.add_argument(
        "--fetch-datasets",
        action="store_true",
        help="Fetch/refresh HumanEval and MBPP from GitHub",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only end-to-end self-test with mock server",
    )
    p.add_argument(
        "--quiet", action="store_true", help="Suppress per-task progress lines"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.fetch_datasets:
        fetch_canonical_datasets(args.datasets_dir, force=True)
        print(f"Fetched canonical datasets into {args.datasets_dir}")
        if not args.self_test and argv and "--suite" not in argv:
            return 0

    if args.self_test:
        return run_self_test(
            args.datasets_dir,
            args.py_timeout,
            args.compile_timeout,
            args.native_timeout,
        )

    if args.no_thinking and args.thinking:
        parser.error("Cannot specify both --no-thinking and --thinking")
    enable_thinking: bool | None = (
        False if args.no_thinking else (True if args.thinking else None)
    )
    thinking_label = (
        "off"
        if enable_thinking is False
        else ("on" if enable_thinking is True else "server_default")
    )

    suites = parse_suites(args.suite)
    client = OpenAIChatClient(
        args.url,
        timeout=args.timeout,
        stream=not args.no_stream,
        model=args.model,
    )
    model_id = client.detect_model()
    manifest_info = verify_dataset_manifest(args.datasets_dir)

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "url": args.url,
        "model": model_id,
        "stream": not args.no_stream,
        "temperature": args.temp,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "thinking_mode": thinking_label,
        "reset_kv": not args.no_reset_kv,
        "suites": suites,
        "hard_lang": args.hard_lang,
        "limit": args.limit,
        "slice_mode": args.slice_mode,
        "manifest_verified": bool(manifest_info.get("verified", False)),
    }

    outcomes: list[EvalOutcome] = []

    for suite in suites:
        if suite == "humaneval":
            tasks = stratified_slice(
                load_humaneval(args.datasets_dir), args.limit, args.slice_mode
            )
        elif suite == "mbpp":
            tasks = stratified_slice(
                load_mbpp(args.datasets_dir), args.limit, args.slice_mode
            )
        elif suite == "hard":
            tasks = stratified_slice(
                load_hard_suite(args.datasets_dir, args.hard_lang),
                args.limit,
                args.slice_mode,
            )
        elif suite == "vision":
            tasks = stratified_slice(
                load_vision_suite(args.datasets_dir), args.limit, args.slice_mode
            )
        else:
            continue

        if not args.quiet:
            print(f"\n=== Suite: {suite} ({len(tasks)} tasks) ===")

        suite_passed = 0
        for idx, task in enumerate(tasks, start=1):
            if suite == "humaneval":
                msgs = build_humaneval_messages(task)
            elif suite == "mbpp":
                msgs = build_mbpp_messages(task)
            elif suite == "hard":
                msgs = build_hard_messages(task)
            else:
                msgs = build_vision_messages(task, args.datasets_dir)

            metrics = client.chat_completion(
                msgs,
                temperature=args.temp,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seed,
                enable_thinking=enable_thinking,
                reset_kv=not args.no_reset_kv,
            )

            if suite == "humaneval":
                outcome = evaluate_humaneval_task(task, metrics, args.py_timeout)
            elif suite == "mbpp":
                outcome = evaluate_mbpp_task(task, metrics, args.py_timeout)
            elif suite == "hard":
                outcome = evaluate_hard_task(
                    task,
                    metrics,
                    args.py_timeout,
                    args.compile_timeout,
                    args.native_timeout,
                )
            else:
                outcome = evaluate_vision_task(task, metrics)

            outcomes.append(outcome)
            if outcome.passed:
                suite_passed += 1

            if not args.quiet:
                tag = "PASS" if outcome.passed else f"FAIL:{outcome.error_category}"
                tau_str = (
                    f" tau={metrics.eagle_tau:.2f}" if metrics.eagle_tau > 0 else ""
                )
                print(
                    f"  [{idx:3d}/{len(tasks):3d}] {outcome.task_id:<36s} {tag:<22s} "
                    f"ttft={metrics.ttft_ms:6.1f}ms tok={metrics.completion_tokens:4d} "
                    f"tps={metrics.decode_tok_s:6.2f}{tau_str}"
                )

            # Live incremental report flush every 10 tasks or at suite end
            if idx % 10 == 0 or idx == len(tasks):
                write_reports(args.report_md, args.report_json, meta, outcomes)

        if not args.quiet:
            pct = (100.0 * suite_passed / len(tasks)) if tasks else 0.0
            print(f"--- {suite} summary: {suite_passed}/{len(tasks)} ({pct:.2f}%) ---")

    summary = write_reports(args.report_md, args.report_json, meta, outcomes)
    ov = summary["overall"]
    print(
        f"\n[DONE] Overall: {ov['passed']}/{ov['total']} ({ov['pass_rate_pct']:.2f}%) | "
        f"avg_ttft={ov['avg_ttft_ms']:.1f}ms | avg_decode={ov['avg_decode_tok_s']:.2f} tok/s"
    )
    print(f"Reports written to:\n  - {args.report_md}\n  - {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
