#!/usr/bin/env python3
"""Sonic 128K Context Benchmark & Lossless QA Harness (stdlib-only).

Tests `sonic-bench`, `sonic-cli`, and `sonic-server` at `--ctx 131072` (128K) across:
  1. Depth sweep (d=0, 4096, 16384, 32768, 65536, 120000): single-token tg,
     speculative MTP-Tree (--spec-tree), and Hybrid (--spec-hybrid) tok/s + VRAM MiB.
  2. All 4 explicit offload tiers: gpu_only, gpu_ram, gpu_nvme, gpu_ram_nvme.
  3. Reasoning/Thinking OFF verification (zero <|thought> / <think> tag leakage).
  4. 128K Needle-in-a-Haystack (NIAH) lossless retrieval QA at 10%, 50%, 90% depth.
  5. Greedy exact-match parity (--spec-tree and --spec-hybrid vs non-spec --temp 0).
  6. Clean Markdown tables (ready for docs/LIVE_128K_OPT_LOG.md) + JSON report.
  7. GPU-free `--self-test` mode validating all parsers, builders, mock HTTP client,
     and formatters without contending for VRAM.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.server
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

DEFAULT_CTX = 131072
DEFAULT_KV_DTYPE = "fp8"
DEFAULT_DEPTHS = (0, 4096, 16384, 32768, 65536, 120000)
QUICK_DEPTHS = (0, 16384, 65536, 120000)
DEFAULT_TIERS = ("gpu_only", "gpu_ram", "gpu_nvme", "gpu_ram_nvme")
DEFAULT_NIAH_DEPTHS = (65536, 115000)
QUICK_NIAH_DEPTHS = (65536,)
DEFAULT_NIAH_POSITIONS = (0.10, 0.50, 0.90)
DEFAULT_PARITY_DEPTHS = (4096, 32768, 65536)
QUICK_PARITY_DEPTHS = (4096, 32768)
DEFAULT_SUITES = ("bench", "depth", "tiers", "thinking", "niah", "parity")

DEFAULT_MODEL_PATH = (
    r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat"
    r"\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf"
)
DEFAULT_MTP_PATH = (
    r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\mtp-ggml-model-bf16.gguf"
)

# ---------------------------------------------------------------------------
# Telemetry & output regexes matching engine/cli/sonic_cli.cpp & sonic_bench.cpp
# ---------------------------------------------------------------------------

CLI_TELEMETRY_RE = re.compile(
    r"\[sonic-cli\]\s+"
    r"prompt=(?P<prompt_tok>\d+)\s+tok\s+\(cached=(?P<cached_tok>\d+)\)\s+\|\s+"
    r"prefill=(?P<pp_tps>[\d.]+)\s+tok/s\s+\((?P<pp_ms>[\d.]+)\s+ms\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\|\s+"
    r"decode=(?P<tg_tps>[\d.]+)\s+tok/s\s+\((?P<tg_ms>[\d.]+)\s+ms\)\s+\|\s+"
    r"VRAM=(?P<vram_used>[\d.]+)/(?P<vram_total>[\d.]+)\s+MiB\s+\|\s+"
    r"RAM=(?P<ram_mib>[\d.]+)\s+MiB\s+\|\s+"
    r"NVMe=(?P<nvme_mib>[\d.]+)\s+MiB\s+\((?P<nvme_gbps>[\d.]+)\s+GB/s\)\s+\|\s+"
    r"graphs=(?P<graphs>\d+)"
)
CLI_TELEMETRY_FALLBACK_RE = re.compile(
    r"\[sonic-cli\]\s+prompt=(?P<prompt_tok>\d+)\s+tok.*?"
    r"prefill=(?P<pp_tps>[\d.]+)\s+tok/s\s+\((?P<pp_ms>[\d.]+)\s+ms\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\|\s+"
    r"decode=(?P<tg_tps>[\d.]+)\s+tok/s\s+\((?P<tg_ms>[\d.]+)\s+ms\)"
)
CLI_MTP_RE = re.compile(
    r"MTP\s+accept=(?P<accept>[\d.]+)%\s+speedup=(?P<speedup>[\d.]+)x"
)
BENCH_TIER_OK_RE = re.compile(
    r"^\s*(?P<tier>GPU_ONLY|GPU_RAM|GPU_NVME|GPU_RAM_NVME)\s*:\s+"
    r"load=\s*(?P<load_ms>[\d.]+)\s+ms\s+\|\s+"
    r"pp\d+=\s*(?P<pp_tps>[\d.]+)\s+tok/s\s+\|\s+"
    r"tg\d+=\s*(?P<tg_tps>[\d.]+)\s+tok/s\s+\|\s+"
    r"VRAM=\s*(?P<vram_mib>[\d.]+)\s+MiB\s+\|\s+"
    r"RAM=\s*(?P<ram_mib>[\d.]+)\s+MiB\s+\|\s+"
    r"NVMe=\s*(?P<nvme_mib>[\d.]+)\s+MiB\s+\((?P<nvme_gbps>[\d.]+)\s+GB/s\)",
    re.MULTILINE,
)
BENCH_TIER_SKIP_RE = re.compile(
    r"^\s*(?P<tier>GPU_ONLY|GPU_RAM|GPU_NVME|GPU_RAM_NVME)\s*:\s+skipped\s+\((?P<reason>.*)\)$",
    re.MULTILINE,
)
BENCH_LOAD_RE = re.compile(r"Model Cold Load Time:\s*(?P<load_ms>[\d.]+)\s*ms")
BENCH_PP512_TG_RE = re.compile(
    r"pp512:\s*(?P<pp512>[\d.]+)\s*tok/s\s*\|\s*tg\d+\s*\([^)]*\):\s*(?P<tg>[\d.]+)\s*tok/s"
)

# Forbidden reasoning/thought tag patterns when thinking mode is OFF
THOUGHT_LEAK_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("<|thought>", re.compile(r"<\|thought>", re.IGNORECASE)),
    ("<thought|>", re.compile(r"<thought\|>", re.IGNORECASE)),
    ("<|thought|>", re.compile(r"<\|thought\|>", re.IGNORECASE)),
    ("<|/thought|>", re.compile(r"<\|/thought\|>", re.IGNORECASE)),
    ("<|think|>", re.compile(r"<\|think\|>", re.IGNORECASE)),
    ("<|think>", re.compile(r"<\|think>", re.IGNORECASE)),
    ("<think|>", re.compile(r"<think\|>", re.IGNORECASE)),
    ("<think>", re.compile(r"<think>", re.IGNORECASE)),
    ("</think>", re.compile(r"</think>", re.IGNORECASE)),
    ("<thought>", re.compile(r"<thought>", re.IGNORECASE)),
    ("</thought>", re.compile(r"</thought>", re.IGNORECASE)),
    ("<|channel>thought", re.compile(r"<\|channel>\s*thought", re.IGNORECASE)),
)

BUILTIN_PARITY_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "factual",
        "max_tokens": 64,
        "prompt": (
            "What is the capital of France, and what river flows through it? "
            "Answer in one concise sentence."
        ),
    },
    {
        "id": "reasoning",
        "max_tokens": 128,
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than "
            "the ball. How much does the ball cost? Show the algebra briefly and "
            "state the final answer."
        ),
    },
    {
        "id": "coding",
        "max_tokens": 160,
        "prompt": (
            "Write a C++20 function named popcount_u64 that counts the set bits in "
            "a uint64_t using Brian Kernighan's bit-clearing loop (no <bit> header "
            "or compiler intrinsics), and state its time complexity in one sentence."
        ),
    },
    {
        "id": "code-edit",
        "max_tokens": 180,
        "prompt": (
            "Refactor the following C++20 struct so `resize` returns `bool` instead "
            "of `void` and checks `new_cap <= max_cap`, keeping all other comments, "
            "names, and methods verbatim:\n"
            "```cpp\n"
            "struct RingBuffer {\n"
            "    std::vector<uint8_t> data;\n"
            "    size_t head = 0;\n"
            "    size_t tail = 0;\n"
            "    size_t max_cap = 65536;\n"
            "    // Reset read and write cursors without freeing memory\n"
            "    void clear() { head = 0; tail = 0; }\n"
            "    // Resize backing storage to new_cap bytes\n"
            "    void resize(size_t new_cap) { data.resize(new_cap); clear(); }\n"
            "    // Return current byte capacity\n"
            "    size_t capacity() const { return data.size(); }\n"
            "};\n"
            "```"
        ),
    },
)

THINKING_OFF_PROBES: tuple[dict[str, Any], ...] = (
    {
        "id": "math_algebra",
        "max_tokens": 96,
        "prompt": (
            "Solve 3x + 7 = 28 for x. Give a brief two-step solution and the final "
            "numeric answer."
        ),
        "expected_any": ("7",),
    },
    {
        "id": "logic_deduction",
        "max_tokens": 96,
        "prompt": (
            "Alice is taller than Bob, and Bob is taller than Carol. Who is the "
            "shortest of the three? Answer in one direct sentence."
        ),
        "expected_any": ("carol",),
    },
)

DEPTH_SWEEP_QUESTION = (
    "Based on the engineering telemetry log above, provide a concise 4-bullet "
    "operational summary covering the subsystem names, memory metrics, latency "
    "observations, and recommended verification steps."
)

# Varied vocabulary pools for non-degenerate 128K haystack generation
_SUBSYSTEMS = (
    "paged-kv-allocator",
    "flash-decode-scheduler",
    "supertile-repacker",
    "iocp-nvme-streamer",
    "mtp-tree-verifier",
    "cuda-graph-capture",
    "suffix-trie-matcher",
    "audit-hash-chain",
    "sandbox-job-warden",
    "lsp-jsonrpc-bridge",
    "sarif-delta-cache",
    "rune-frame-compositor",
)
_REGIONS = (
    "slot-alpha",
    "slot-beta",
    "slot-gamma",
    "slot-delta",
    "ring-north",
    "ring-south",
    "bank-west",
    "bank-east",
)
_ACTIONS = (
    "compacted inactive KV pages while preserving prefix hashes",
    "rotated pinned host transfer rings with zero WDDM stalls",
    "validated FP8 scale factors across all global attention heads",
    "flushed aligned 4 KiB direct I/O batches at queue depth eight",
    "verified deterministic greedy argmax indices across active lanes",
    "rebalanced split-KV partitions across twenty-four Ada SMs",
    "audited SHA-256 chain checkpoints before sealing the snapshot",
    "replayed suffix automaton transitions for candidate verification",
)
_NOTES = (
    "Thermal headroom stayed stable under sustained memory bandwidth load.",
    "No host synchronization barriers occurred inside the steady-state loop.",
    "All sliding-window ring pointers wrapped cleanly without page fragmentation.",
    "L2 persistence window remained resident for the four-layer assistant pool.",
    "Zero speculative mismatches were observed across consecutive tree batches.",
    "Checksum verification confirmed byte-exact persistence across cold reload.",
)


# ---------------------------------------------------------------------------
# Structured Data Models
# ---------------------------------------------------------------------------


@dataclass
class CliMetrics:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    prefill_tps: float = 0.0
    prefill_ms: float = 0.0
    gen_tokens: int = 0
    decode_tps: float = 0.0
    decode_ms: float = 0.0
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    ram_mib: float = 0.0
    nvme_mib: float = 0.0
    nvme_gbps: float = 0.0
    cuda_graphs: int = 0
    mtp_accept_pct: float = 0.0
    mtp_speedup: float = 0.0
    parsed: bool = False


@dataclass
class ServerTelemetry:
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    ram_cache_mib: float = 0.0
    nvme_read_mib: float = 0.0
    nvme_gbps: float = 0.0
    prefill_tps: float = 0.0
    decode_tps: float = 0.0
    mtp_accept_pct: float = 0.0
    mtp_speedup: float = 0.0
    kv_pages_vram: int = 0
    kv_pages_ram: int = 0
    kv_pages_nvme: int = 0
    kv_pages_total: int = 0
    kv_vram_mib: float = 0.0
    kv_seq_len: int = 0
    cuda_graph_hits: int = 0
    model_loaded: bool = False
    mmproj_loaded: bool = False
    mtp_loaded: bool = False


@dataclass
class BenchSummaryResult:
    ran: bool = False
    passed: bool = False
    exit_code: int = 0
    wall_s: float = 0.0
    gpu_name: str = ""
    vram_total_mib: float = 0.0
    vram_used_mib: float = 0.0
    kv_vram_mib: float = 0.0
    ram_cache_mib: float = 0.0
    load_ms: float = 0.0
    nvme_gbps: float = 0.0
    pp512_tps: float = 0.0
    tg128_tps: float = 0.0
    pp2048_tps: float = 0.0
    tg_at_2048_tps: float = 0.0
    pp4096_tps: float = 0.0
    tg_at_4096_tps: float = 0.0
    mtp_tree_reasoning_tps: float = 0.0
    mtp_tree_coding_tps: float = 0.0
    hybrid_code_edit_tps: float = 0.0
    hybrid_json_tps: float = 0.0
    hybrid_summary_tps: float = 0.0
    detail: str = ""


@dataclass
class DepthPointResult:
    target_depth: int
    actual_prompt_tokens: int
    bench_pp_tps: float
    bench_tg_tps: float
    chat_base_pp_tps: float
    chat_base_tg_tps: float
    spec_tree_tg_tps: float
    spec_tree_accept_pct: float
    spec_tree_tok_per_step: float
    spec_hybrid_tg_tps: float
    spec_hybrid_accept_pct: float
    spec_hybrid_tok_per_step: float
    vram_used_mib: float
    kv_vram_mib: float
    passed: bool
    detail: str


@dataclass
class TierResult:
    tier: str
    surface: str
    status: str  # "PASS", "OOM_SKIP", "FAIL"
    passed: bool
    load_ms: float
    wall_s: float
    pp_tps: float
    tg_tps: float
    vram_mib: float
    ram_mib: float
    nvme_mib: float
    nvme_gbps: float
    detail: str


@dataclass
class ThinkingCheckResult:
    surface: str
    case_id: str
    mode: str
    passed: bool
    leaked_tags: list[str]
    output_chars: int
    decode_tps: float
    wall_s: float
    excerpt: str
    detail: str


@dataclass
class NiahCheckResult:
    target_depth: int
    actual_prompt_tokens: int
    needle_pos_pct: int
    mode: str
    passkey: str
    passed: bool
    found_exact: bool
    thought_clean: bool
    prefill_tps: float
    decode_tps: float
    vram_mib: float
    kv_vram_mib: float
    wall_s: float
    excerpt: str
    detail: str


@dataclass
class ParityCheckResult:
    surface: str
    case_id: str
    target_depth: int
    actual_prompt_tokens: int
    mode: str
    passed: bool
    match_kind: str
    baseline_tps: float
    spec_tps: float
    speedup_vs_base: float
    accept_pct: float
    tok_per_step: float
    wall_s: float
    detail: str


@dataclass
class FullReport:
    schema_version: int
    timestamp_utc: str
    pass_label: str
    git_branch: str
    git_sha: str
    ctx: int
    kv_dtype: str
    tier: str
    model: str
    mtp: str
    gpu_name: str
    gpu_vram_total_mib: float
    suites_requested: list[str]
    bench_summary: BenchSummaryResult | None = None
    depth_sweep: list[DepthPointResult] = field(default_factory=list)
    tiers: list[TierResult] = field(default_factory=list)
    thinking_checks: list[ThinkingCheckResult] = field(default_factory=list)
    niah_checks: list[NiahCheckResult] = field(default_factory=list)
    parity_checks: list[ParityCheckResult] = field(default_factory=list)
    all_passed: bool = True


# ---------------------------------------------------------------------------
# Pure Parsers, Detectors, and Deterministic Prompt Builders
# ---------------------------------------------------------------------------


def strip_cli_trailing_newline(stdout: str) -> str:
    """Strip only the single trailing newline emitted by sonic_cli.cpp."""
    if stdout.endswith("\r\n"):
        return stdout[:-2]
    if stdout.endswith("\n"):
        return stdout[:-1]
    return stdout


def parse_cli_telemetry(stderr: str) -> CliMetrics:
    """Parse stderr telemetry emitted by sonic-cli."""
    m = CLI_TELEMETRY_RE.search(stderr)
    metrics = CliMetrics()
    if m:
        metrics.prompt_tokens = int(m.group("prompt_tok"))
        metrics.cached_tokens = int(m.group("cached_tok"))
        metrics.prefill_tps = float(m.group("pp_tps"))
        metrics.prefill_ms = float(m.group("pp_ms"))
        metrics.gen_tokens = int(m.group("gen_tok"))
        metrics.decode_tps = float(m.group("tg_tps"))
        metrics.decode_ms = float(m.group("tg_ms"))
        metrics.vram_used_mib = float(m.group("vram_used"))
        metrics.vram_total_mib = float(m.group("vram_total"))
        metrics.ram_mib = float(m.group("ram_mib"))
        metrics.nvme_mib = float(m.group("nvme_mib"))
        metrics.nvme_gbps = float(m.group("nvme_gbps"))
        metrics.cuda_graphs = int(m.group("graphs"))
        metrics.parsed = True
    else:
        fb = CLI_TELEMETRY_FALLBACK_RE.search(stderr)
        if fb:
            metrics.prompt_tokens = int(fb.group("prompt_tok"))
            metrics.prefill_tps = float(fb.group("pp_tps"))
            metrics.prefill_ms = float(fb.group("pp_ms"))
            metrics.gen_tokens = int(fb.group("gen_tok"))
            metrics.decode_tps = float(fb.group("tg_tps"))
            metrics.decode_ms = float(fb.group("tg_ms"))
            metrics.parsed = True

    mtp_m = CLI_MTP_RE.search(stderr)
    if mtp_m:
        metrics.mtp_accept_pct = float(mtp_m.group("accept"))
        metrics.mtp_speedup = float(mtp_m.group("speedup"))
    return metrics


def parse_server_telemetry(
    tel_json: dict[str, Any], kv_json: dict[str, Any] | None = None
) -> ServerTelemetry:
    """Parse /sonic/v1/telemetry and optional /sonic/v1/kv/stats JSON payloads."""
    mib = 1024.0 * 1024.0
    st = ServerTelemetry(
        vram_used_mib=float(tel_json.get("vram_used_bytes", 0.0)) / mib,
        vram_total_mib=float(tel_json.get("vram_total_bytes", 0.0)) / mib,
        ram_cache_mib=float(tel_json.get("ram_cache_bytes", 0.0)) / mib,
        nvme_read_mib=float(tel_json.get("nvme_bytes_read", 0.0)) / mib,
        nvme_gbps=float(tel_json.get("nvme_bandwidth_gbps", 0.0)),
        prefill_tps=float(tel_json.get("prefill_tok_per_sec", 0.0)),
        decode_tps=float(tel_json.get("decode_tok_per_sec", 0.0)),
        mtp_accept_pct=float(tel_json.get("mtp_acceptance_rate", 0.0)) * 100.0,
        mtp_speedup=float(tel_json.get("mtp_speedup", 0.0)),
        kv_pages_vram=int(tel_json.get("kv_pages_vram", 0)),
        kv_pages_ram=int(tel_json.get("kv_pages_ram", 0)),
        kv_pages_nvme=int(tel_json.get("kv_pages_nvme", 0)),
        kv_pages_total=int(tel_json.get("kv_pages_total", 0)),
        cuda_graph_hits=int(tel_json.get("cuda_graph_hits", 0)),
        model_loaded=bool(tel_json.get("model_loaded", False)),
        mmproj_loaded=bool(tel_json.get("mmproj_loaded", False)),
        mtp_loaded=bool(tel_json.get("mtp_loaded", False)),
    )
    if kv_json:
        st.kv_vram_mib = float(kv_json.get("vram_bytes", 0.0)) / mib
        st.kv_seq_len = int(kv_json.get("seq_len", 0))
    return st


def parse_bench_report(
    stdout: str,
    json_data: dict[str, Any] | None,
    exit_code: int,
    wall_s: float,
) -> tuple[BenchSummaryResult, list[TierResult]]:
    """Parse sonic-bench JSON report and/or stdout into structured summaries."""
    res = BenchSummaryResult(
        ran=True,
        passed=(exit_code == 0),
        exit_code=exit_code,
        wall_s=wall_s,
    )
    tier_rows: list[TierResult] = []

    if json_data:
        res.gpu_name = str(json_data.get("gpu_name", ""))
        res.vram_total_mib = float(json_data.get("vram_total_mib", 0.0))
        res.vram_used_mib = float(json_data.get("vram_used_mib", 0.0))
        res.kv_vram_mib = float(json_data.get("kv_vram_mib", 0.0))
        res.ram_cache_mib = float(json_data.get("ram_cache_mib", 0.0))
        res.load_ms = float(json_data.get("load_ms", 0.0))
        res.nvme_gbps = float(json_data.get("nvme_direct_4k_gbps", 0.0))
        res.pp512_tps = float(
            json_data.get("pp512_tps", json_data.get("pp512_tok_per_s", 0.0))
        )
        res.tg128_tps = float(
            json_data.get("tg128_tps", json_data.get("tg128_tok_per_s", 0.0))
        )
        res.pp2048_tps = float(
            json_data.get("pp2048_tps", json_data.get("pp2048_tok_per_s", 0.0))
        )
        res.tg_at_2048_tps = float(
            json_data.get("tg_at_2048_tps", json_data.get("tg_at_2048_tok_per_s", 0.0))
        )
        res.pp4096_tps = float(json_data.get("pp4096_tok_per_s", 0.0))
        res.tg_at_4096_tps = float(json_data.get("tg_at_4096_tok_per_s", 0.0))
        res.mtp_tree_reasoning_tps = float(
            json_data.get("mtp_tree_reasoning_tok_per_s", 0.0)
        )
        res.mtp_tree_coding_tps = float(json_data.get("mtp_tree_coding_tok_per_s", 0.0))
        res.hybrid_code_edit_tps = float(
            json_data.get("hybrid_code_edit_tok_per_s", 0.0)
        )
        res.hybrid_json_tps = float(json_data.get("hybrid_json_tok_per_s", 0.0))
        res.hybrid_summary_tps = float(json_data.get("hybrid_summary_tok_per_s", 0.0))

        raw_tiers = json_data.get("tiers")
        if isinstance(raw_tiers, list):
            for row in raw_tiers:
                if not isinstance(row, dict):
                    continue
                tname = str(row.get("tier", "UNKNOWN")).lower()
                st_raw = str(row.get("status", "unknown"))
                if st_raw == "ok":
                    tier_rows.append(
                        TierResult(
                            tier=tname,
                            surface="sonic-bench",
                            status="PASS",
                            passed=True,
                            load_ms=float(row.get("load_ms", 0.0)),
                            wall_s=float(row.get("load_ms", 0.0)) / 1000.0,
                            pp_tps=float(row.get("pp128_tps", 0.0)),
                            tg_tps=float(row.get("tg32_tps", 0.0)),
                            vram_mib=float(row.get("weights_vram_mib", 0.0)),
                            ram_mib=float(row.get("ram_cache_mib", 0.0)),
                            nvme_mib=float(row.get("nvme_read_mib", 0.0)),
                            nvme_gbps=float(row.get("nvme_gbps", 0.0)),
                            detail="ok (sonic-bench tier matrix)",
                        )
                    )
                else:
                    reason = str(row.get("reason", st_raw))
                    tier_rows.append(
                        TierResult(
                            tier=tname,
                            surface="sonic-bench",
                            status="OOM_SKIP",
                            passed=False,
                            load_ms=0.0,
                            wall_s=0.0,
                            pp_tps=0.0,
                            tg_tps=0.0,
                            vram_mib=0.0,
                            ram_mib=0.0,
                            nvme_mib=0.0,
                            nvme_gbps=0.0,
                            detail=reason,
                        )
                    )
    else:
        lm = BENCH_LOAD_RE.search(stdout)
        if lm:
            res.load_ms = float(lm.group("load_ms"))
        pm = BENCH_PP512_TG_RE.search(stdout)
        if pm:
            res.pp512_tps = float(pm.group("pp512"))
            res.tg128_tps = float(pm.group("tg"))
        stdout_tiers: list[tuple[int, TierResult]] = []
        for m in BENCH_TIER_OK_RE.finditer(stdout):
            stdout_tiers.append(
                (
                    m.start(),
                    TierResult(
                        tier=m.group("tier").lower(),
                        surface="sonic-bench",
                        status="PASS",
                        passed=True,
                        load_ms=float(m.group("load_ms")),
                        wall_s=float(m.group("load_ms")) / 1000.0,
                        pp_tps=float(m.group("pp_tps")),
                        tg_tps=float(m.group("tg_tps")),
                        vram_mib=float(m.group("vram_mib")),
                        ram_mib=float(m.group("ram_mib")),
                        nvme_mib=float(m.group("nvme_mib")),
                        nvme_gbps=float(m.group("nvme_gbps")),
                        detail="ok (stdout)",
                    ),
                )
            )
        for m in BENCH_TIER_SKIP_RE.finditer(stdout):
            stdout_tiers.append(
                (
                    m.start(),
                    TierResult(
                        tier=m.group("tier").lower(),
                        surface="sonic-bench",
                        status="OOM_SKIP",
                        passed=False,
                        load_ms=0.0,
                        wall_s=0.0,
                        pp_tps=0.0,
                        tg_tps=0.0,
                        vram_mib=0.0,
                        ram_mib=0.0,
                        nvme_mib=0.0,
                        nvme_gbps=0.0,
                        detail=m.group("reason").strip(),
                    ),
                )
            )
        stdout_tiers.sort(key=lambda item: item[0])
        tier_rows.extend(row for _, row in stdout_tiers)

    if exit_code != 0:
        res.detail = f"sonic-bench exited with code {exit_code}"
    else:
        res.detail = (
            f"pp512={res.pp512_tps:.1f} tg128={res.tg128_tps:.2f} "
            f"kv_vram={res.kv_vram_mib:.1f} MiB"
        )
    return res, tier_rows


def detect_thought_leakage(text: str) -> list[str]:
    """Return every forbidden reasoning/thought marker found in text."""
    leaks: list[str] = []
    for label, pattern in THOUGHT_LEAK_SPECS:
        if pattern.search(text):
            leaks.append(label)
    return leaks


def first_diff_summary(expected: str, actual: str) -> str:
    """Return concise first-character-difference diagnostic matching verify_greedy.py."""
    limit = min(len(expected), len(actual))
    mismatch_at = limit
    for idx in range(limit):
        if expected[idx] != actual[idx]:
            mismatch_at = idx
            break
    exp_snip = repr(expected[max(0, mismatch_at - 12) : mismatch_at + 24])
    act_snip = repr(actual[max(0, mismatch_at - 12) : mismatch_at + 24])
    return (
        f"diff at char {mismatch_at} "
        f"(actual={len(actual)} vs baseline={len(expected)}): "
        f"got {act_snip}, expected {exp_snip}"
    )


def check_exact_parity(baseline: str, candidate: str) -> tuple[bool, str, str]:
    """Verify strict 100% lossless exact-match parity against greedy baseline."""
    if not baseline:
        return False, "EMPTY-BASE", "baseline output was empty"
    if not candidate:
        return False, "EMPTY-CAND", "speculative output was empty"
    if candidate == baseline:
        return True, "EXACT (100%)", f"{len(candidate)} chars exact"
    return False, "MISMATCH", first_diff_summary(baseline, candidate)


def check_niah_answer(output: str, passkey: str) -> tuple[bool, list[str], str]:
    """Check exact passkey retrieval and absence of thought-tag leakage."""
    leaks = detect_thought_leakage(output)
    found = passkey in output
    if found and not leaks:
        return True, [], f"exact passkey matched ({passkey})"
    parts: list[str] = []
    if not found:
        parts.append(f"passkey {passkey!r} missing")
    if leaks:
        parts.append(f"thought leak: {', '.join(leaks)}")
    return False, leaks, "; ".join(parts)


def make_passkey(target_depth: int, position_frac: float) -> str:
    """Generate a deterministic, unguessable, token-distinct passkey."""
    pct = round(position_frac * 100)
    digest = (
        hashlib.sha256(f"sonic-128k-niah:{target_depth}:{pct}".encode())
        .hexdigest()[:6]
        .upper()
    )
    return f"SONIC-{target_depth // 1000}K-P{pct:02d}-{digest}"


def generate_haystack_block(index: int) -> str:
    """Generate one varied, realistic engineering log block (~95-115 tokens)."""
    sub = _SUBSYSTEMS[index % len(_SUBSYSTEMS)]
    reg = _REGIONS[(index * 3 + 1) % len(_REGIONS)]
    act = _ACTIONS[(index * 5 + 2) % len(_ACTIONS)]
    note = _NOTES[(index * 7 + 3) % len(_NOTES)]
    epoch_min = (index * 17) % 60
    epoch_hr = (index // 4) % 24
    day = 1 + (index % 28)
    latency_ms = 1.15 + ((index * 37) % 410) / 100.0
    bw_gbps = 182.4 + ((index * 29) % 780) / 10.0
    pages = 64 + ((index * 19) % 960)
    rev = hashlib.sha256(f"blk-{index}".encode()).hexdigest()[:8]
    return (
        f"[Log #{index:05d} | 2026-12-{day:02d}T{epoch_hr:02d}:{epoch_min:02d}:00Z | "
        f"rev={rev} | unit={sub}@{reg}] "
        f"Cycle {index} {act}. "
        f"Measured step latency {latency_ms:.2f} ms, effective memory throughput "
        f"{bw_gbps:.1f} GB/s across {pages} active paged blocks. {note}"
    )


def build_depth_prompt(num_blocks: int, question: str = DEPTH_SWEEP_QUESTION) -> str:
    """Assemble a deterministic multi-block prompt for depth-sweep throughput tests."""
    if num_blocks <= 0:
        return question
    lines = [
        "Below is a chronological archive of Sonic CUDA engine telemetry records.",
        "",
    ]
    for i in range(num_blocks):
        lines.append(generate_haystack_block(i))
    lines.append("")
    lines.append(f"Task: {question}")
    return "\n".join(lines)


def build_niah_prompt(
    num_blocks: int, position_frac: float, passkey: str
) -> tuple[str, int]:
    """Build a NIAH prompt placing `passkey` cleanly at `position_frac` (0.0..1.0)."""
    clamped = max(0.0, min(1.0, position_frac))
    blocks = max(3, num_blocks)
    insert_idx = round(clamped * blocks)
    insert_idx = max(0, min(blocks, insert_idx))

    needle_line = (
        f"IMPORTANT ARCHIVE RECORD [PRIORITY-0]: The unique verification passkey "
        f"for Project Orion is {passkey}. Retain this exact passkey verbatim."
    )
    lines = [
        (
            "Read the following chronological engineering archive carefully. One entry "
            "contains a unique verification passkey for Project Orion."
        ),
        "",
    ]
    for i in range(blocks):
        if i == insert_idx:
            lines.append(needle_line)
        lines.append(generate_haystack_block(i))
    if insert_idx == blocks:
        lines.append(needle_line)
    lines.append("")
    lines.append(
        "Question: What is the exact unique verification passkey for Project Orion "
        "stated in the archive above? Reply with ONLY the exact passkey string and "
        "nothing else."
    )
    return "\n".join(lines), insert_idx


def compact_excerpt(text: str, max_len: int = 96) -> str:
    """Flatten whitespace and truncate text cleanly for tables/logs."""
    flat = " ".join(text.split())
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 3] + "..."


# ---------------------------------------------------------------------------
# Environment, Binary, Model, and Git Helpers
# ---------------------------------------------------------------------------


def resolve_worktree_and_shared_roots(script_path: Path) -> tuple[Path, Path]:
    worktree_root = script_path.resolve().parent.parent
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(worktree_root),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common_git = Path(proc.stdout.strip())
            return worktree_root, common_git.parent
    except OSError:
        pass
    return worktree_root, worktree_root


def get_git_info(repo_root: Path) -> tuple[str, str]:
    branch = "unknown"
    sha = "unknown"
    try:
        b = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
        if b.returncode == 0 and b.stdout.strip():
            branch = b.stdout.strip()
        s = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
        if s.returncode == 0 and s.stdout.strip():
            sha = s.stdout.strip()
    except OSError:
        pass
    return branch, sha


def resolve_binary(
    base_name: str, bin_dir_arg: str, worktree_root: Path, shared_root: Path
) -> Path | None:
    exe_names = (
        [f"{base_name}.exe", base_name]
        if os.name == "nt"
        else [base_name, f"{base_name}.exe"]
    )
    raw = Path(bin_dir_arg)
    search_dirs: list[Path] = []
    if raw.is_absolute():
        search_dirs.extend([raw, raw / "Release"])
    else:
        search_dirs.extend(
            [
                worktree_root / raw,
                worktree_root / raw / "Release",
                shared_root / raw,
                shared_root / raw / "Release",
            ]
        )
    for directory in search_dirs:
        for name in exe_names:
            cand = directory / name
            if cand.is_file():
                return cand.resolve()
    return None


def resolve_models(
    model_arg: str | None, mtp_arg: str | None
) -> tuple[Path, Path | None]:
    if model_arg:
        model_path = Path(model_arg).resolve()
    elif os.environ.get("SONIC_MODEL"):
        model_path = Path(os.environ["SONIC_MODEL"]).resolve()
    else:
        model_path = Path(DEFAULT_MODEL_PATH).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"Main GGUF model not found: {model_path}")

    mtp_path: Path | None = None
    if mtp_arg:
        cand = Path(mtp_arg).resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"MTP drafter GGUF not found: {cand}")
        mtp_path = cand
    elif os.environ.get("SONIC_MTP_MODEL"):
        cand = Path(os.environ["SONIC_MTP_MODEL"]).resolve()
        if cand.is_file():
            mtp_path = cand
    else:
        found = sorted(model_path.parent.glob("*mtp*.gguf"))
        if found:
            mtp_path = found[0].resolve()
        elif Path(DEFAULT_MTP_PATH).is_file():
            mtp_path = Path(DEFAULT_MTP_PATH).resolve()

    return model_path, mtp_path


def probe_help_text(binary: Path) -> str:
    try:
        proc = subprocess.run(
            [str(binary), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=15,
        )
        return proc.stdout + "\n" + proc.stderr
    except (OSError, subprocess.SubprocessError):
        return ""


def query_nvidia_smi() -> tuple[str, float, float]:
    """Return (gpu_name, used_mib, total_mib) or ('', 0.0, 0.0) if unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 3:
                return parts[0], float(parts[1]), float(parts[2])
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return "", 0.0, 0.0


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def load_parity_prompts(worktree_root: Path) -> list[dict[str, Any]]:
    """Load prompts from scripts/fixtures/prompts.json, merging built-in code-edit."""
    prompts_by_id: dict[str, dict[str, Any]] = {
        str(p["id"]): dict(p) for p in BUILTIN_PARITY_PROMPTS
    }
    fixture = worktree_root / "scripts" / "fixtures" / "prompts.json"
    if fixture.is_file():
        try:
            doc = json.loads(fixture.read_text(encoding="utf-8"))
            for item in doc.get("prompts", []):
                pid = str(item.get("id", ""))
                if pid:
                    prompts_by_id[pid] = {
                        "id": pid,
                        "prompt": str(item["prompt"]),
                        "max_tokens": int(item.get("max_tokens", 128)),
                    }
        except (OSError, ValueError, KeyError):
            pass
    ordered_ids = ["factual", "reasoning", "coding", "code-edit"]
    out = [prompts_by_id[k] for k in ordered_ids if k in prompts_by_id]
    for k, v in prompts_by_id.items():
        if k not in ordered_ids:
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# HTTP Client & Managed sonic-server Lifecycle
# ---------------------------------------------------------------------------


class SonicServerClient:
    """Stdlib-only HTTP client for sonic-server OpenAI & /sonic/v1 endpoints."""

    def __init__(self, base_url: str, timeout_s: int = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = {"error": raw}
            return int(exc.code), parsed

    def get_telemetry(self) -> ServerTelemetry:
        code, tel = self._request_json("GET", "/sonic/v1/telemetry")
        if code != 200:
            raise RuntimeError(f"GET /sonic/v1/telemetry failed ({code}): {tel}")
        kv_code, kv = self._request_json("GET", "/sonic/v1/kv/stats")
        return parse_server_telemetry(tel, kv if kv_code == 200 else None)

    def wait_ready(
        self,
        startup_timeout_s: int = 180,
        proc: subprocess.Popen[str] | None = None,
    ) -> ServerTelemetry:
        deadline = time.monotonic() + startup_timeout_s
        last_err = ""
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                err_tail = ""
                if proc.stderr is not None:
                    try:
                        err_tail = proc.stderr.read()[-800:]
                    except OSError:
                        pass
                raise RuntimeError(
                    f"sonic-server exited prematurely with code {proc.returncode}: "
                    f"{err_tail.strip()}"
                )
            try:
                tel = self.get_telemetry()
                if tel.model_loaded:
                    return tel
            except (OSError, RuntimeError, urllib.error.URLError) as exc:
                last_err = str(exc)
            time.sleep(0.25)
        raise TimeoutError(
            f"sonic-server at {self.base_url} did not become ready within "
            f"{startup_timeout_s}s (last error: {last_err})"
        )

    def bench_tokens(
        self, pp: int, tg: int, mtp: bool = False
    ) -> tuple[bool, float, float, float, dict[str, Any]]:
        code, data = self._request_json(
            "POST", "/sonic/v1/bench", {"pp": pp, "tg": tg, "mtp": mtp}
        )
        ok = code == 200 and bool(data.get("ok", False))
        return (
            ok,
            float(data.get("pp_tps", 0.0)),
            float(data.get("tg_tps", 0.0)),
            float(data.get("mtp_acceptance_rate", 0.0)) * 100.0,
            data,
        )

    def chat_completion(
        self,
        user_prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        use_mtp: bool = False,
        use_spec_tree: bool = False,
        use_spec_hybrid: bool = False,
        mtp_draft_tokens: int | None = None,
        enable_thinking: bool | None = False,
        system_prompt: str | None = None,
    ) -> tuple[str, int, int, ServerTelemetry, float]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "use_mtp": use_mtp,
            "use_spec_tree": use_spec_tree,
            "use_spec_hybrid": use_spec_hybrid,
            "stream": False,
        }
        if mtp_draft_tokens is not None:
            payload["mtp_draft_tokens"] = mtp_draft_tokens
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking

        t0 = time.perf_counter()
        code, data = self._request_json("POST", "/v1/chat/completions", payload)
        wall_s = time.perf_counter() - t0
        if code != 200:
            raise RuntimeError(f"POST /v1/chat/completions failed ({code}): {data}")

        choices = data.get("choices", [])
        text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message", {})
            if isinstance(msg, dict):
                text = str(msg.get("content", ""))
        usage = data.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        tel = self.get_telemetry()
        return text, prompt_tokens, completion_tokens, tel, wall_s

    def calibrate_tokens_per_block(self) -> tuple[float, int]:
        """Measure exact tokens/block & template overhead using 2 small probes."""
        _, base_toks, _, _, _ = self.chat_completion(
            build_depth_prompt(0),
            max_tokens=1,
            temperature=0.0,
            use_mtp=False,
            use_spec_tree=False,
            use_spec_hybrid=False,
            enable_thinking=False,
        )
        probe_blocks = 12
        _, probe_toks, _, _, _ = self.chat_completion(
            build_depth_prompt(probe_blocks),
            max_tokens=1,
            temperature=0.0,
            use_mtp=False,
            use_spec_tree=False,
            use_spec_hybrid=False,
            enable_thinking=False,
        )
        delta = max(1, probe_toks - base_toks)
        toks_per_block = float(delta) / float(probe_blocks)
        return toks_per_block, base_toks


class ManagedSonicServer:
    """Context manager launching sonic-server on an ephemeral loopback port."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        mtp_path: Path | None,
        *,
        ctx: int,
        kv_dtype: str,
        tier: str,
        port: int | None = None,
        timeout_s: int = 300,
        startup_timeout_s: int = 180,
        extra_flags: list[str] | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.model_path = model_path
        self.mtp_path = mtp_path
        self.ctx = ctx
        self.kv_dtype = kv_dtype
        self.tier = tier
        self.port = port or find_free_loopback_port()
        self.timeout_s = timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.extra_flags = extra_flags or []
        self.proc: subprocess.Popen[str] | None = None
        self.client: SonicServerClient | None = None
        self.stderr_file: Any = None

    def __enter__(self) -> tuple[SonicServerClient, ServerTelemetry]:
        pipe_name = f"sonic-bench128k-{os.getpid()}-{self.port}"
        cmd = [
            str(self.server_bin),
            "--model",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--pipe",
            pipe_name,
            "--ctx",
            str(self.ctx),
            "--kv-dtype",
            self.kv_dtype,
            "--tier",
            self.tier,
            "--warmup",
        ]
        if self.mtp_path is not None:
            cmd.extend(["--mtp", str(self.mtp_path)])
        help_txt = probe_help_text(self.server_bin)
        if "--no-thinking" in help_txt:
            cmd.append("--no-thinking")
        cmd.extend(self.extra_flags)

        self.stderr_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self.stderr_file,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.client = SonicServerClient(
            f"http://127.0.0.1:{self.port}", timeout_s=self.timeout_s
        )
        try:
            tel = self.client.wait_ready(
                startup_timeout_s=self.startup_timeout_s, proc=self.proc
            )
            return self.client, tel
        except Exception as exc:
            err_tail = self._read_stderr_tail()
            self._shutdown()
            raise RuntimeError(f"{exc}\nserver stderr:\n{err_tail}") from exc

    def _read_stderr_tail(self) -> str:
        if self.stderr_file is None:
            return ""
        try:
            self.stderr_file.flush()
            self.stderr_file.seek(0)
            content = self.stderr_file.read()
            return content[-1200:]
        except OSError:
            return ""

    def _shutdown(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.proc = None
        if self.stderr_file is not None:
            try:
                self.stderr_file.close()
            except OSError:
                pass
            self.stderr_file = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self._shutdown()


# ---------------------------------------------------------------------------
# Suite Runners
# ---------------------------------------------------------------------------


def run_cli_invocation(
    cli_bin: Path, args: list[str], timeout_s: int
) -> tuple[int, str, str, CliMetrics, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(cli_bin), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout_s,
    )
    wall_s = time.perf_counter() - t0
    metrics = parse_cli_telemetry(proc.stderr)
    return (
        proc.returncode,
        strip_cli_trailing_newline(proc.stdout),
        proc.stderr,
        metrics,
        wall_s,
    )


def run_sonic_bench_suite(
    bench_bin: Path,
    model_path: Path,
    mtp_path: Path | None,
    *,
    ctx: int,
    kv_dtype: str,
    quick: bool,
    include_tiers: bool,
    timeout_s: int,
) -> tuple[BenchSummaryResult, list[TierResult]]:
    with tempfile.NamedTemporaryFile(
        prefix="sonic_bench_128k_", suffix=".json", delete=False
    ) as tf:
        tmp_json = Path(tf.name)
    try:
        cmd = [
            str(bench_bin),
            "--model",
            str(model_path),
            "--ctx",
            str(ctx),
            "--kv-dtype",
            kv_dtype,
            "--json-out",
            str(tmp_json),
        ]
        if mtp_path is not None:
            cmd.extend(["--mtp", str(mtp_path)])
        if quick:
            cmd.append("--quick")
        if not include_tiers:
            cmd.append("--no-tiers")

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout_s,
        )
        wall_s = time.perf_counter() - t0
        json_data: dict[str, Any] | None = None
        if tmp_json.is_file() and tmp_json.stat().st_size > 0:
            try:
                json_data = json.loads(tmp_json.read_text(encoding="utf-8"))
            except ValueError:
                json_data = None
        return parse_bench_report(proc.stdout, json_data, proc.returncode, wall_s)
    finally:
        try:
            tmp_json.unlink(missing_ok=True)
        except OSError:
            pass


def run_depth_sweep_suite(
    client: SonicServerClient,
    *,
    ctx: int,
    depths: list[int],
    gen_tokens: int,
    has_mtp: bool,
    toks_per_block: float,
    overhead_tokens: int,
) -> list[DepthPointResult]:
    results: list[DepthPointResult] = []
    safe_cap = max(256, ctx - gen_tokens - 256)

    for target_d in depths:
        eff_d = min(target_d, safe_cap)
        if eff_d <= 0:
            n_blocks = 0
        else:
            n_blocks = max(1, round((eff_d - overhead_tokens) / toks_per_block))
        prompt = build_depth_prompt(n_blocks)

        bench_pp = 0.0
        bench_tg = 0.0
        base_pp = 0.0
        base_tg = 0.0
        tree_tg = 0.0
        tree_acc = 0.0
        tree_step = 0.0
        hyb_tg = 0.0
        hyb_acc = 0.0
        hyb_step = 0.0
        vram_mib = 0.0
        kv_vram_mib = 0.0
        actual_prompt_tok = eff_d
        notes: list[str] = []
        ok = True

        try:
            # 1. Exact synthetic single-token benchmark at depth `eff_d`
            b_ok, b_pp, b_tg, _, b_raw = client.bench_tokens(
                pp=eff_d, tg=gen_tokens, mtp=False
            )
            if b_ok:
                bench_pp = b_pp
                bench_tg = b_tg
            else:
                ok = False
                notes.append(f"bench_tokens failed: {b_raw}")

            # 2. Real-text non-speculative greedy baseline
            _, p_toks, _, tel_base, _ = client.chat_completion(
                prompt,
                max_tokens=gen_tokens,
                temperature=0.0,
                use_mtp=False,
                use_spec_tree=False,
                use_spec_hybrid=False,
                enable_thinking=False,
            )
            actual_prompt_tok = p_toks
            base_pp = tel_base.prefill_tps
            base_tg = tel_base.decode_tps
            vram_mib = max(vram_mib, tel_base.vram_used_mib)
            kv_vram_mib = max(kv_vram_mib, tel_base.kv_vram_mib)

            # 3. Speculative MTP-Tree (--spec-tree) & Hybrid (--spec-hybrid)
            if has_mtp:
                _, _, _, tel_tree, _ = client.chat_completion(
                    prompt,
                    max_tokens=gen_tokens,
                    temperature=0.0,
                    use_mtp=True,
                    use_spec_tree=True,
                    use_spec_hybrid=False,
                    enable_thinking=False,
                )
                tree_tg = tel_tree.decode_tps
                tree_acc = tel_tree.mtp_accept_pct
                tree_step = tel_tree.mtp_speedup
                vram_mib = max(vram_mib, tel_tree.vram_used_mib)
                kv_vram_mib = max(kv_vram_mib, tel_tree.kv_vram_mib)

                _, _, _, tel_hyb, _ = client.chat_completion(
                    prompt,
                    max_tokens=gen_tokens,
                    temperature=0.0,
                    use_mtp=True,
                    use_spec_tree=True,
                    use_spec_hybrid=True,
                    enable_thinking=False,
                )
                hyb_tg = tel_hyb.decode_tps
                hyb_acc = tel_hyb.mtp_accept_pct
                hyb_step = tel_hyb.mtp_speedup
                vram_mib = max(vram_mib, tel_hyb.vram_used_mib)
                kv_vram_mib = max(kv_vram_mib, tel_hyb.kv_vram_mib)
            else:
                notes.append("no MTP loaded")
        except (
            OSError,
            RuntimeError,
            TimeoutError,
            ValueError,
            urllib.error.URLError,
        ) as exc:
            ok = False
            notes.append(str(exc)[:180])

        if not notes:
            notes.append("ok")
        results.append(
            DepthPointResult(
                target_depth=target_d,
                actual_prompt_tokens=actual_prompt_tok,
                bench_pp_tps=bench_pp,
                bench_tg_tps=bench_tg,
                chat_base_pp_tps=base_pp,
                chat_base_tg_tps=base_tg,
                spec_tree_tg_tps=tree_tg,
                spec_tree_accept_pct=tree_acc,
                spec_tree_tok_per_step=tree_step,
                spec_hybrid_tg_tps=hyb_tg,
                spec_hybrid_accept_pct=hyb_acc,
                spec_hybrid_tok_per_step=hyb_step,
                vram_used_mib=vram_mib,
                kv_vram_mib=kv_vram_mib,
                passed=ok,
                detail="; ".join(notes),
            )
        )
    return results


def run_tiers_suite(
    cli_bin: Path,
    model_path: Path,
    *,
    ctx: int,
    kv_dtype: str,
    tiers: list[str],
    max_tokens: int,
    timeout_s: int,
) -> list[TierResult]:
    """Validate all 4 explicit offload tiers via sonic-cli at 128K context."""
    results: list[TierResult] = []
    probe_prompt = "Summarize why paged KV caching reduces memory fragmentation in 2 concise sentences."
    for tier in tiers:
        cmd_args = [
            "--model",
            str(model_path),
            "--tier",
            tier,
            "--ctx",
            str(ctx),
            "--kv-dtype",
            kv_dtype,
            "--prompt",
            probe_prompt,
            "--max-tokens",
            str(max_tokens),
            "--temp",
            "0.0",
            "--no-spec",
        ]
        rc, out_txt, err_txt, metrics, wall_s = run_cli_invocation(
            cli_bin, cmd_args, timeout_s
        )
        if rc == 0 and out_txt.strip():
            results.append(
                TierResult(
                    tier=tier,
                    surface="sonic-cli",
                    status="PASS",
                    passed=True,
                    load_ms=max(
                        0.0,
                        wall_s * 1000.0 - metrics.prefill_ms - metrics.decode_ms,
                    ),
                    wall_s=wall_s,
                    pp_tps=metrics.prefill_tps,
                    tg_tps=metrics.decode_tps,
                    vram_mib=metrics.vram_used_mib,
                    ram_mib=metrics.ram_mib,
                    nvme_mib=metrics.nvme_mib,
                    nvme_gbps=metrics.nvme_gbps,
                    detail=f"ok (ctx={ctx}, kv={kv_dtype}, gen={metrics.gen_tokens} tok)",
                )
            )
        else:
            err_tail = compact_excerpt(err_txt.strip()[-200:] if err_txt else "", 140)
            lower_err = err_tail.lower()
            is_oom = any(
                k in lower_err
                for k in ("out of memory", "oom", "vram", "insufficient memory")
            )
            status = "OOM_SKIP" if (tier == "gpu_only" and is_oom) else "FAIL"
            results.append(
                TierResult(
                    tier=tier,
                    surface="sonic-cli",
                    status=status,
                    passed=False,
                    load_ms=0.0,
                    wall_s=wall_s,
                    pp_tps=metrics.prefill_tps,
                    tg_tps=metrics.decode_tps,
                    vram_mib=metrics.vram_used_mib,
                    ram_mib=metrics.ram_mib,
                    nvme_mib=metrics.nvme_mib,
                    nvme_gbps=metrics.nvme_gbps,
                    detail=f"exit={rc}: {err_tail or 'empty output'}",
                )
            )
    return results


def run_thinking_off_suite(
    cli_bin: Path | None,
    client: SonicServerClient | None,
    model_path: Path,
    *,
    ctx: int,
    kv_dtype: str,
    tier: str,
    timeout_s: int,
) -> list[ThinkingCheckResult]:
    """Verify zero <|thought>/<think> leakage when reasoning/thinking is disabled."""
    results: list[ThinkingCheckResult] = []

    if cli_bin is not None:
        cli_help = probe_help_text(cli_bin)
        supports_no_thinking = "--no-thinking" in cli_help
        modes: list[tuple[str, list[str]]] = [("default-off", [])]
        if supports_no_thinking:
            modes.append(("--no-thinking", ["--no-thinking"]))

        for mode_label, extra_flags in modes:
            for probe in THINKING_OFF_PROBES:
                cmd_args = [
                    "--model",
                    str(model_path),
                    "--tier",
                    tier,
                    "--ctx",
                    str(ctx),
                    "--kv-dtype",
                    kv_dtype,
                    "--prompt",
                    str(probe["prompt"]),
                    "--max-tokens",
                    str(probe["max_tokens"]),
                    "--temp",
                    "0.0",
                    "--no-spec",
                    *extra_flags,
                ]
                rc, out_txt, err_txt, metrics, wall_s = run_cli_invocation(
                    cli_bin, cmd_args, timeout_s
                )
                if rc != 0 or not out_txt.strip():
                    results.append(
                        ThinkingCheckResult(
                            surface="sonic-cli",
                            case_id=str(probe["id"]),
                            mode=mode_label,
                            passed=False,
                            leaked_tags=[],
                            output_chars=len(out_txt),
                            decode_tps=metrics.decode_tps,
                            wall_s=wall_s,
                            excerpt=compact_excerpt(out_txt),
                            detail=f"exit={rc}: {compact_excerpt(err_txt[-160:])}",
                        )
                    )
                    continue
                leaks = detect_thought_leakage(out_txt)
                expected_any = tuple(str(x).lower() for x in probe["expected_any"])
                lower_out = out_txt.lower()
                coherent = any(tok in lower_out for tok in expected_any)
                passed = (not leaks) and coherent
                detail = (
                    "zero thought leakage + coherent answer"
                    if passed
                    else (
                        f"leaked={leaks}"
                        if leaks
                        else f"answer missing expected {expected_any}"
                    )
                )
                results.append(
                    ThinkingCheckResult(
                        surface="sonic-cli",
                        case_id=str(probe["id"]),
                        mode=mode_label,
                        passed=passed,
                        leaked_tags=leaks,
                        output_chars=len(out_txt),
                        decode_tps=metrics.decode_tps,
                        wall_s=wall_s,
                        excerpt=compact_excerpt(out_txt),
                        detail=detail,
                    )
                )

    if client is not None:
        server_modes: list[tuple[str, bool | None]] = [
            ("default-off (omitted)", None),
            ("enable_thinking=false", False),
        ]
        for mode_label, flag_val in server_modes:
            for probe in THINKING_OFF_PROBES:
                try:
                    out_txt, _, _, tel, wall_s = client.chat_completion(
                        str(probe["prompt"]),
                        max_tokens=int(probe["max_tokens"]),
                        temperature=0.0,
                        use_mtp=False,
                        use_spec_tree=False,
                        use_spec_hybrid=False,
                        enable_thinking=flag_val,
                    )
                    leaks = detect_thought_leakage(out_txt)
                    expected_any = tuple(str(x).lower() for x in probe["expected_any"])
                    coherent = bool(out_txt.strip()) and any(
                        tok in out_txt.lower() for tok in expected_any
                    )
                    passed = (not leaks) and coherent
                    detail = (
                        "zero thought leakage + coherent answer"
                        if passed
                        else (
                            f"leaked={leaks}"
                            if leaks
                            else f"answer missing expected {expected_any}"
                        )
                    )
                    results.append(
                        ThinkingCheckResult(
                            surface="sonic-server",
                            case_id=str(probe["id"]),
                            mode=mode_label,
                            passed=passed,
                            leaked_tags=leaks,
                            output_chars=len(out_txt),
                            decode_tps=tel.decode_tps,
                            wall_s=wall_s,
                            excerpt=compact_excerpt(out_txt),
                            detail=detail,
                        )
                    )
                except (
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                    urllib.error.URLError,
                ) as exc:
                    results.append(
                        ThinkingCheckResult(
                            surface="sonic-server",
                            case_id=str(probe["id"]),
                            mode=mode_label,
                            passed=False,
                            leaked_tags=[],
                            output_chars=0,
                            decode_tps=0.0,
                            wall_s=0.0,
                            excerpt="",
                            detail=str(exc)[:160],
                        )
                    )
    return results


def run_niah_suite(
    client: SonicServerClient,
    *,
    ctx: int,
    niah_depths: list[int],
    positions: list[float],
    has_mtp: bool,
    toks_per_block: float,
    overhead_tokens: int,
    verify_spec_on_niah: bool = True,
) -> list[NiahCheckResult]:
    """128K Needle-in-a-Haystack lossless passkey retrieval at 10%, 50%, 90% depth."""
    results: list[NiahCheckResult] = []
    max_tokens = 48
    safe_cap = max(4096, ctx - max_tokens - 512)

    for target_d in niah_depths:
        eff_d = min(target_d, safe_cap)
        n_blocks = max(10, round((eff_d - overhead_tokens) / toks_per_block))
        for pos in positions:
            passkey = make_passkey(target_d, pos)
            prompt, _ = build_niah_prompt(n_blocks, pos, passkey)
            pos_pct = round(pos * 100)

            modes_to_test: list[tuple[str, bool, bool, bool]] = [
                ("greedy", False, False, False)
            ]
            if (
                verify_spec_on_niah
                and has_mtp
                and pos == positions[len(positions) // 2]
            ):
                # Also verify speculative MTP-Tree + Hybrid lossless retrieval at 50% depth
                modes_to_test.append(("spec-tree", True, True, False))
                modes_to_test.append(("spec-hybrid", True, True, True))

            for mode_name, u_mtp, u_tree, u_hyb in modes_to_test:
                try:
                    out_txt, p_toks, _, tel, wall_s = client.chat_completion(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        use_mtp=u_mtp,
                        use_spec_tree=u_tree,
                        use_spec_hybrid=u_hyb,
                        enable_thinking=False,
                    )
                    passed, leaks, detail = check_niah_answer(out_txt, passkey)
                    results.append(
                        NiahCheckResult(
                            target_depth=target_d,
                            actual_prompt_tokens=p_toks,
                            needle_pos_pct=pos_pct,
                            mode=mode_name,
                            passkey=passkey,
                            passed=passed,
                            found_exact=(passkey in out_txt),
                            thought_clean=(not leaks),
                            prefill_tps=tel.prefill_tps,
                            decode_tps=tel.decode_tps,
                            vram_mib=tel.vram_used_mib,
                            kv_vram_mib=tel.kv_vram_mib,
                            wall_s=wall_s,
                            excerpt=compact_excerpt(out_txt),
                            detail=detail,
                        )
                    )
                except (
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                    urllib.error.URLError,
                ) as exc:
                    results.append(
                        NiahCheckResult(
                            target_depth=target_d,
                            actual_prompt_tokens=0,
                            needle_pos_pct=pos_pct,
                            mode=mode_name,
                            passkey=passkey,
                            passed=False,
                            found_exact=False,
                            thought_clean=False,
                            prefill_tps=0.0,
                            decode_tps=0.0,
                            vram_mib=0.0,
                            kv_vram_mib=0.0,
                            wall_s=0.0,
                            excerpt="",
                            detail=str(exc)[:180],
                        )
                    )
    return results


def run_parity_suite(
    cli_bin: Path | None,
    client: SonicServerClient | None,
    model_path: Path,
    mtp_path: Path | None,
    worktree_root: Path,
    *,
    ctx: int,
    kv_dtype: str,
    tier: str,
    parity_depths: list[int],
    toks_per_block: float,
    overhead_tokens: int,
    timeout_s: int,
) -> list[ParityCheckResult]:
    """Verify 100% lossless greedy parity for --spec-tree and --spec-hybrid vs baseline."""
    results: list[ParityCheckResult] = []
    if mtp_path is None:
        results.append(
            ParityCheckResult(
                surface="all",
                case_id="mtp-required",
                target_depth=0,
                actual_prompt_tokens=0,
                mode="spec-tree/spec-hybrid",
                passed=False,
                match_kind="MISSING-MTP",
                baseline_tps=0.0,
                spec_tps=0.0,
                speedup_vs_base=0.0,
                accept_pct=0.0,
                tok_per_step=0.0,
                wall_s=0.0,
                detail="MTP companion GGUF required for speculative parity checks",
            )
        )
        return results

    # Part A: sonic-cli short/medium prompts at --ctx 131072
    if cli_bin is not None:
        prompts = load_parity_prompts(worktree_root)
        for item in prompts:
            pid = str(item["id"])
            prompt_txt = str(item["prompt"])
            max_toks = int(item["max_tokens"])

            base_args = [
                "--model",
                str(model_path),
                "--tier",
                tier,
                "--ctx",
                str(ctx),
                "--kv-dtype",
                kv_dtype,
                "--prompt",
                prompt_txt,
                "--max-tokens",
                str(max_toks),
                "--temp",
                "0.0",
                "--no-spec",
            ]
            b_rc, b_out, b_err, b_met, b_wall = run_cli_invocation(
                cli_bin, base_args, timeout_s
            )
            if b_rc != 0:
                results.append(
                    ParityCheckResult(
                        surface="sonic-cli",
                        case_id=pid,
                        target_depth=0,
                        actual_prompt_tokens=b_met.prompt_tokens,
                        mode="baseline (--no-spec)",
                        passed=False,
                        match_kind=f"EXIT-{b_rc}",
                        baseline_tps=b_met.decode_tps,
                        spec_tps=0.0,
                        speedup_vs_base=0.0,
                        accept_pct=0.0,
                        tok_per_step=0.0,
                        wall_s=b_wall,
                        detail=compact_excerpt(b_err[-160:]),
                    )
                )
                continue

            spec_modes: list[tuple[str, list[str]]] = [
                ("--spec-tree", ["--mtp", str(mtp_path), "--spec-tree"]),
                (
                    "--spec-hybrid",
                    ["--mtp", str(mtp_path), "--spec-tree", "--spec-hybrid"],
                ),
            ]
            for mode_label, flags in spec_modes:
                s_args = [
                    "--model",
                    str(model_path),
                    "--tier",
                    tier,
                    "--ctx",
                    str(ctx),
                    "--kv-dtype",
                    kv_dtype,
                    "--prompt",
                    prompt_txt,
                    "--max-tokens",
                    str(max_toks),
                    "--temp",
                    "0.0",
                    *flags,
                ]
                s_rc, s_out, s_err, s_met, s_wall = run_cli_invocation(
                    cli_bin, s_args, timeout_s
                )
                if s_rc != 0:
                    results.append(
                        ParityCheckResult(
                            surface="sonic-cli",
                            case_id=pid,
                            target_depth=0,
                            actual_prompt_tokens=s_met.prompt_tokens,
                            mode=mode_label,
                            passed=False,
                            match_kind=f"EXIT-{s_rc}",
                            baseline_tps=b_met.decode_tps,
                            spec_tps=s_met.decode_tps,
                            speedup_vs_base=0.0,
                            accept_pct=s_met.mtp_accept_pct,
                            tok_per_step=s_met.mtp_speedup,
                            wall_s=s_wall,
                            detail=compact_excerpt(s_err[-160:]),
                        )
                    )
                    continue
                ok, mkind, detail = check_exact_parity(b_out, s_out)
                speedup = (
                    (s_met.decode_tps / b_met.decode_tps)
                    if b_met.decode_tps > 0.0
                    else 0.0
                )
                results.append(
                    ParityCheckResult(
                        surface="sonic-cli",
                        case_id=pid,
                        target_depth=0,
                        actual_prompt_tokens=s_met.prompt_tokens,
                        mode=mode_label,
                        passed=ok,
                        match_kind=mkind,
                        baseline_tps=b_met.decode_tps,
                        spec_tps=s_met.decode_tps,
                        speedup_vs_base=speedup,
                        accept_pct=s_met.mtp_accept_pct,
                        tok_per_step=s_met.mtp_speedup,
                        wall_s=s_wall,
                        detail=detail,
                    )
                )

    # Part B: sonic-server long-context parity at d=4K, 32K, 64K inside 128K KV
    if client is not None:
        max_toks = 96
        safe_cap = max(1024, ctx - max_toks - 256)
        for target_d in parity_depths:
            eff_d = min(target_d, safe_cap)
            n_blocks = max(1, round((eff_d - overhead_tokens) / toks_per_block))
            prompt_txt = build_depth_prompt(n_blocks)
            try:
                b_out, p_toks, _, b_tel, _ = client.chat_completion(
                    prompt_txt,
                    max_tokens=max_toks,
                    temperature=0.0,
                    use_mtp=False,
                    use_spec_tree=False,
                    use_spec_hybrid=False,
                    enable_thinking=False,
                )
            except (
                OSError,
                RuntimeError,
                TimeoutError,
                ValueError,
                urllib.error.URLError,
            ) as exc:
                results.append(
                    ParityCheckResult(
                        surface="sonic-server",
                        case_id=f"ctx_d{target_d}",
                        target_depth=target_d,
                        actual_prompt_tokens=0,
                        mode="baseline",
                        passed=False,
                        match_kind="ERROR",
                        baseline_tps=0.0,
                        spec_tps=0.0,
                        speedup_vs_base=0.0,
                        accept_pct=0.0,
                        tok_per_step=0.0,
                        wall_s=0.0,
                        detail=str(exc)[:180],
                    )
                )
                continue

            for mode_label, u_tree, u_hyb in (
                ("spec-tree", True, False),
                ("spec-hybrid", True, True),
            ):
                try:
                    s_out, s_ptoks, _, s_tel, s_wall = client.chat_completion(
                        prompt_txt,
                        max_tokens=max_toks,
                        temperature=0.0,
                        use_mtp=True,
                        use_spec_tree=u_tree,
                        use_spec_hybrid=u_hyb,
                        enable_thinking=False,
                    )
                    ok, mkind, detail = check_exact_parity(b_out, s_out)
                    speedup = (
                        (s_tel.decode_tps / b_tel.decode_tps)
                        if b_tel.decode_tps > 0.0
                        else 0.0
                    )
                    results.append(
                        ParityCheckResult(
                            surface="sonic-server",
                            case_id=f"ctx_d{target_d}",
                            target_depth=target_d,
                            actual_prompt_tokens=s_ptoks or p_toks,
                            mode=mode_label,
                            passed=ok,
                            match_kind=mkind,
                            baseline_tps=b_tel.decode_tps,
                            spec_tps=s_tel.decode_tps,
                            speedup_vs_base=speedup,
                            accept_pct=s_tel.mtp_accept_pct,
                            tok_per_step=s_tel.mtp_speedup,
                            wall_s=s_wall,
                            detail=detail,
                        )
                    )
                except (
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    ValueError,
                    urllib.error.URLError,
                ) as exc:
                    results.append(
                        ParityCheckResult(
                            surface="sonic-server",
                            case_id=f"ctx_d{target_d}",
                            target_depth=target_d,
                            actual_prompt_tokens=p_toks,
                            mode=mode_label,
                            passed=False,
                            match_kind="ERROR",
                            baseline_tps=b_tel.decode_tps,
                            spec_tps=0.0,
                            speedup_vs_base=0.0,
                            accept_pct=0.0,
                            tok_per_step=0.0,
                            wall_s=0.0,
                            detail=str(exc)[:180],
                        )
                    )
    return results


# ---------------------------------------------------------------------------
# Markdown (docs/LIVE_128K_OPT_LOG.md ready) & JSON Formatters
# ---------------------------------------------------------------------------


def _fmt_num(val: float, decimals: int = 2) -> str:
    if val <= 0.0:
        return "-"
    return f"{val:,.{decimals}f}"


def render_markdown_report(report: FullReport) -> str:
    """Render clean GFM tables ready to paste directly into docs/LIVE_128K_OPT_LOG.md."""
    verdict = "PASS (100% Lossless)" if report.all_passed else "FAILURES DETECTED"
    lines: list[str] = [
        f"## 128K Benchmark & Lossless QA - {report.pass_label}",
        "",
        f"- **Timestamp (UTC)**: `{report.timestamp_utc}` | **Verdict**: **{verdict}**",
        f"- **Git**: `{report.git_branch}` @ `{report.git_sha}` | **GPU**: `{report.gpu_name or 'unknown'}` ({report.gpu_vram_total_mib:,.0f} MiB VRAM)",
        f"- **Config**: `--ctx {report.ctx}` | `--kv-dtype {report.kv_dtype}` | `--tier {report.tier}`",
        f"- **Model**: `{Path(report.model).name if report.model else 'n/a'}` | **MTP**: `{Path(report.mtp).name if report.mtp else 'none'}`",
        "",
    ]

    if report.bench_summary is not None and report.bench_summary.ran:
        bs = report.bench_summary
        lines.extend(
            [
                "### `sonic-bench` Engine Snapshot (`--ctx " + str(report.ctx) + "`)",
                "",
                "| Load (ms) | pp512 (tok/s) | tg128 (tok/s) | pp2048 (tok/s) | tg@2048 (tok/s) | MTP-Tree (tok/s) | Hybrid (tok/s) | VRAM (MiB) | KV VRAM (MiB) | Status |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
                "| "
                + " | ".join(
                    [
                        _fmt_num(bs.load_ms, 1),
                        _fmt_num(bs.pp512_tps, 1),
                        _fmt_num(bs.tg128_tps, 2),
                        _fmt_num(bs.pp2048_tps, 1),
                        _fmt_num(bs.tg_at_2048_tps, 2),
                        _fmt_num(
                            max(bs.mtp_tree_reasoning_tps, bs.mtp_tree_coding_tps), 2
                        ),
                        _fmt_num(
                            max(
                                bs.hybrid_code_edit_tps,
                                bs.hybrid_json_tps,
                                bs.hybrid_summary_tps,
                            ),
                            2,
                        ),
                        _fmt_num(bs.vram_used_mib, 0),
                        _fmt_num(bs.kv_vram_mib, 1),
                        "PASS" if bs.passed else f"FAIL (rc={bs.exit_code})",
                    ]
                )
                + " |",
                "",
            ]
        )

    if report.depth_sweep:
        lines.extend(
            [
                f"### 128K Context Depth Sweep (`--ctx {report.ctx}`, `--kv-dtype {report.kv_dtype}`, `--tier {report.tier}`)",
                "",
                "| Target d | Prompt Tok | Bench pp (tok/s) | Bench tg (tok/s) | Chat tg Base (tok/s) | MTP-Tree tg (tok/s) | Tree Acc / Step | Hybrid tg (tok/s) | Hybrid Step | VRAM (MiB) | KV VRAM (MiB) | Status |",
                "|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in report.depth_sweep:
            tree_meta = (
                f"{row.spec_tree_accept_pct:.1f}% / {row.spec_tree_tok_per_step:.2f}"
                if row.spec_tree_tg_tps > 0.0
                else "-"
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{row.target_depth:,}",
                        f"{row.actual_prompt_tokens:,}",
                        _fmt_num(row.bench_pp_tps, 1),
                        _fmt_num(row.bench_tg_tps, 2),
                        _fmt_num(row.chat_base_tg_tps, 2),
                        _fmt_num(row.spec_tree_tg_tps, 2),
                        tree_meta,
                        _fmt_num(row.spec_hybrid_tg_tps, 2),
                        _fmt_num(row.spec_hybrid_tok_per_step, 2),
                        _fmt_num(row.vram_used_mib, 0),
                        _fmt_num(row.kv_vram_mib, 1),
                        "PASS"
                        if row.passed
                        else f"FAIL ({compact_excerpt(row.detail, 40)})",
                    ]
                )
                + " |"
            )
        lines.append("")

    if report.tiers:
        lines.extend(
            [
                f"### All 4 Explicit Offload Tiers (`--ctx {report.ctx}`, `--kv-dtype {report.kv_dtype}`)",
                "",
                "| Tier | Surface | Status | Load (ms) | Prefill (tok/s) | Decode (tok/s) | VRAM (MiB) | RAM (MiB) | NVMe (MiB) | NVMe (GB/s) | Notes |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in report.tiers:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{row.tier}`",
                        row.surface,
                        row.status,
                        _fmt_num(row.load_ms, 0),
                        _fmt_num(row.pp_tps, 1),
                        _fmt_num(row.tg_tps, 2),
                        _fmt_num(row.vram_mib, 0),
                        _fmt_num(row.ram_mib, 0),
                        _fmt_num(row.nvme_mib, 2),
                        _fmt_num(row.nvme_gbps, 2),
                        compact_excerpt(row.detail, 64),
                    ]
                )
                + " |"
            )
        lines.append("")

    if report.thinking_checks:
        lines.extend(
            [
                "### Reasoning / Thinking OFF Leakage Verification",
                "",
                "| Surface | Case | Mode | Result | Leaked Tags | Decode (tok/s) | Notes |",
                "|---|---|---|---|---|---:|---|",
            ]
        )
        for row in report.thinking_checks:
            leaks = ", ".join(row.leaked_tags) if row.leaked_tags else "none"
            lines.append(
                "| "
                + " | ".join(
                    [
                        row.surface,
                        row.case_id,
                        row.mode,
                        "PASS" if row.passed else "FAIL",
                        leaks,
                        _fmt_num(row.decode_tps, 2),
                        compact_excerpt(row.detail, 64),
                    ]
                )
                + " |"
            )
        lines.append("")

    if report.niah_checks:
        lines.extend(
            [
                "### 128K Needle-in-a-Haystack (NIAH) Lossless Retrieval QA (`--temp 0`)",
                "",
                "| Target d | Prompt Tok | Needle Pos | Mode | Passkey | Result | Prefill (tok/s) | Decode (tok/s) | VRAM (MiB) | KV (MiB) | Notes |",
                "|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in report.niah_checks:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"{row.target_depth:,}",
                        f"{row.actual_prompt_tokens:,}",
                        f"{row.needle_pos_pct}%",
                        row.mode,
                        f"`{row.passkey}`",
                        "PASS" if row.passed else "FAIL",
                        _fmt_num(row.prefill_tps, 1),
                        _fmt_num(row.decode_tps, 2),
                        _fmt_num(row.vram_mib, 0),
                        _fmt_num(row.kv_vram_mib, 1),
                        compact_excerpt(row.detail, 56),
                    ]
                )
                + " |"
            )
        lines.append("")

    if report.parity_checks:
        lines.extend(
            [
                "### Greedy Exact-Match Parity (`--spec-tree` & `--spec-hybrid` vs `--temp 0` Baseline)",
                "",
                "| Surface | Case | Depth | Prompt Tok | Mode | Result | Match | Base (tok/s) | Spec (tok/s) | Speedup | Acc / Step | Details |",
                "|---|---|---:|---:|---|---|---|---:|---:|---:|---|---|",
            ]
        )
        for row in report.parity_checks:
            acc_step = (
                f"{row.accept_pct:.1f}% / {row.tok_per_step:.2f}"
                if row.tok_per_step > 0.0
                else "-"
            )
            sp_str = f"{row.speedup_vs_base:.2f}x" if row.speedup_vs_base > 0.0 else "-"
            lines.append(
                "| "
                + " | ".join(
                    [
                        row.surface,
                        row.case_id,
                        f"{row.target_depth:,}",
                        f"{row.actual_prompt_tokens:,}",
                        row.mode,
                        "PASS" if row.passed else "FAIL",
                        row.match_kind,
                        _fmt_num(row.baseline_tps, 2),
                        _fmt_num(row.spec_tps, 2),
                        sp_str,
                        acc_step,
                        compact_excerpt(row.detail, 64),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def serialize_json_report(report: FullReport) -> str:
    return json.dumps(asdict(report), indent=2) + "\n"


def compute_all_passed(report: FullReport) -> bool:
    checks: list[bool] = []
    if report.bench_summary is not None and report.bench_summary.ran:
        checks.append(report.bench_summary.passed)
    checks.extend(r.passed for r in report.depth_sweep)
    # For tiers: gpu_only OOM_SKIP at 128K on 8GB VRAM is reported explicitly;
    # FAIL always fails the run, while gpu_ram/gpu_nvme/gpu_ram_nvme must PASS.
    for t in report.tiers:
        if t.status == "PASS":
            checks.append(True)
        elif t.status == "OOM_SKIP" and t.tier == "gpu_only":
            continue
        else:
            checks.append(False)
    checks.extend(r.passed for r in report.thinking_checks)
    checks.extend(r.passed for r in report.niah_checks)
    checks.extend(r.passed for r in report.parity_checks)
    return all(checks) if checks else True


# ---------------------------------------------------------------------------
# GPU-Free Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------


class _MockSonicHandler(http.server.BaseHTTPRequestHandler):
    """Minimal in-process mock of sonic-server for GPU-free --self-test."""

    last_prompt_tokens = 0
    last_mode = "base"

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        return

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        cls = type(self)
        if self.path in ("/sonic/v1/telemetry", "/health"):
            tg = 64.5
            acc = 0.0
            step = 1.0
            if cls.last_mode == "tree":
                tg = 212.4
                acc = 0.74
                step = 5.80
            elif cls.last_mode == "hybrid":
                tg = 248.9
                acc = 0.81
                step = 7.10
            self._send_json(
                200,
                {
                    "vram_used_bytes": 5620 * 1024 * 1024,
                    "vram_total_bytes": 8188 * 1024 * 1024,
                    "ram_cache_bytes": 2205 * 1024 * 1024,
                    "nvme_bytes_read": 12 * 1024 * 1024,
                    "nvme_bandwidth_gbps": 3.45,
                    "prefill_tok_per_sec": 6850.0,
                    "decode_tok_per_sec": tg,
                    "mtp_acceptance_rate": acc,
                    "mtp_speedup": step,
                    "kv_pages_vram": 512,
                    "kv_pages_ram": 0,
                    "kv_pages_nvme": 0,
                    "kv_pages_total": 512,
                    "cuda_graph_hits": 128,
                    "model_loaded": True,
                    "mmproj_loaded": False,
                    "mtp_loaded": True,
                },
            )
            return
        if self.path == "/sonic/v1/kv/stats":
            self._send_json(
                200,
                {
                    "seq_len": cls.last_prompt_tokens,
                    "vram_bytes": 1024 * 1024 * 1024,
                    "pages_vram": 512,
                    "pages_ram": 0,
                    "pages_nvme": 0,
                    "prefix_hash": 123456789,
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        cls = type(self)
        cl = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(cl).decode("utf-8") if cl > 0 else "{}"
        req = json.loads(body)

        if self.path == "/sonic/v1/bench":
            pp = int(req.get("pp", 0))
            cls.last_prompt_tokens = pp
            cls.last_mode = "base"
            self._send_json(
                200,
                {
                    "ok": True,
                    "pp_tps": 6420.5 if pp > 0 else 0.0,
                    "tg_tps": 61.25,
                    "mtp_acceptance_rate": 0.0,
                },
            )
            return

        if self.path == "/v1/chat/completions":
            msgs = req.get("messages", [])
            content = str(msgs[-1]["content"]) if msgs else ""
            est_toks = max(16, len(content.split()))
            cls.last_prompt_tokens = est_toks
            if req.get("use_spec_hybrid"):
                cls.last_mode = "hybrid"
            elif req.get("use_spec_tree"):
                cls.last_mode = "tree"
            else:
                cls.last_mode = "base"

            # Extract passkey if present (simulates lossless NIAH retrieval)
            m = re.search(r"SONIC-\d+K-P\d{2}-[0-9A-F]{6}", content)
            if m:
                reply = m.group(0)
            elif "3x + 7 = 28" in content:
                reply = "Subtract 7 to get 3x = 21, then divide by 3: x = 7."
            elif "Alice is taller than Bob" in content:
                reply = "Carol is the shortest of the three."
            else:
                reply = (
                    "- Paged KV allocator kept 128K memory bounded.\n"
                    "- Flash decode saturated all 24 Ada SMs.\n"
                    "- Zero speculative parity mismatches occurred.\n"
                    "- Recommended check: run 128K NIAH and greedy parity."
                )

            self._send_json(
                200,
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": "mock-gemma4",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": est_toks,
                        "completion_tokens": max(1, len(reply.split())),
                        "total_tokens": est_toks + max(1, len(reply.split())),
                    },
                },
            )
            return
        self._send_json(404, {"error": "not found"})


class Bench128kSelfTests(unittest.TestCase):
    def test_parse_cli_telemetry_full_and_mtp(self) -> None:
        sample_err = (
            "\n[sonic-cli] prompt=4096 tok (cached=0) | "
            "prefill=7842.3 tok/s (522.3 ms) | "
            "gen=128 tok | decode=214.65 tok/s (596.3 ms) | "
            "VRAM=5642/8188 MiB | RAM=2205 MiB | "
            "NVMe=14.25 MiB (3.62 GB/s) | graphs=192 | "
            "MTP accept=76.4% speedup=5.82x\n"
        )
        m = parse_cli_telemetry(sample_err)
        self.assertTrue(m.parsed)
        self.assertEqual(m.prompt_tokens, 4096)
        self.assertEqual(m.cached_tokens, 0)
        self.assertAlmostEqual(m.prefill_tps, 7842.3)
        self.assertAlmostEqual(m.decode_tps, 214.65)
        self.assertAlmostEqual(m.vram_used_mib, 5642.0)
        self.assertAlmostEqual(m.vram_total_mib, 8188.0)
        self.assertAlmostEqual(m.ram_mib, 2205.0)
        self.assertAlmostEqual(m.nvme_mib, 14.25)
        self.assertAlmostEqual(m.nvme_gbps, 3.62)
        self.assertEqual(m.cuda_graphs, 192)
        self.assertAlmostEqual(m.mtp_accept_pct, 76.4)
        self.assertAlmostEqual(m.mtp_speedup, 5.82)

    def test_parse_bench_report_json_and_stdout(self) -> None:
        sample_json = {
            "gpu_name": "NVIDIA GeForce RTX 4060",
            "vram_total_mib": 8188.0,
            "vram_used_mib": 5840.0,
            "kv_vram_mib": 1024.0,
            "ram_cache_mib": 2205.0,
            "load_ms": 842.5,
            "nvme_direct_4k_gbps": 3.55,
            "pp512_tps": 7120.4,
            "tg128_tps": 64.2,
            "mtp_tree_reasoning_tok_per_s": 284.1,
            "hybrid_code_edit_tok_per_s": 512.0,
            "tiers": [
                {"tier": "GPU_ONLY", "status": "oom_or_skipped", "reason": "VRAM full"},
                {
                    "tier": "GPU_RAM",
                    "status": "ok",
                    "load_ms": 900.0,
                    "pp128_tps": 3200.0,
                    "tg32_tps": 62.5,
                    "weights_vram_mib": 2896.0,
                    "ram_cache_mib": 2205.0,
                    "nvme_read_mib": 0.0,
                    "nvme_gbps": 0.0,
                },
            ],
        }
        bs, tiers = parse_bench_report("", sample_json, 0, 12.5)
        self.assertTrue(bs.passed)
        self.assertAlmostEqual(bs.pp512_tps, 7120.4)
        self.assertAlmostEqual(bs.kv_vram_mib, 1024.0)
        self.assertEqual(len(tiers), 2)
        self.assertEqual(tiers[0].tier, "gpu_only")
        self.assertEqual(tiers[0].status, "OOM_SKIP")
        self.assertEqual(tiers[1].tier, "gpu_ram")
        self.assertEqual(tiers[1].status, "PASS")

        sample_stdout = (
            "Model Cold Load Time: 912.4 ms\n"
            "pp512: 6850.00 tok/s | tg128 (CUDA Graph, d=0): 63.10 tok/s | graph_hits=128\n"
            "  GPU_ONLY     : skipped (not enough VRAM)\n"
            "  GPU_RAM_NVME : load= 1120 ms | pp128= 2950.5 tok/s | tg32= 60.40 tok/s | "
            "VRAM= 2896 MiB | RAM=   34 MiB | NVMe= 18.50 MiB (3.40 GB/s)\n"
        )
        bs2, tiers2 = parse_bench_report(sample_stdout, None, 0, 9.1)
        self.assertAlmostEqual(bs2.load_ms, 912.4)
        self.assertAlmostEqual(bs2.pp512_tps, 6850.0)
        self.assertAlmostEqual(bs2.tg128_tps, 63.10)
        self.assertEqual(len(tiers2), 2)
        self.assertEqual(tiers2[0].status, "OOM_SKIP")
        self.assertEqual(tiers2[1].tier, "gpu_ram_nvme")
        self.assertAlmostEqual(tiers2[1].nvme_gbps, 3.40)

    def test_detect_thought_leakage(self) -> None:
        self.assertEqual(detect_thought_leakage("The ball costs $0.05."), [])
        self.assertIn(
            "<|thought>",
            detect_thought_leakage("<|thought>let me calculate<thought|>5"),
        )
        self.assertIn("<thought|>", detect_thought_leakage("<|thought>x<thought|>5"))
        self.assertIn(
            "<think>", detect_thought_leakage("<think>step 1</think>Answer: 7")
        )
        self.assertIn(
            "</think>", detect_thought_leakage("<think>step 1</think>Answer: 7")
        )
        self.assertIn(
            "<|channel>thought",
            detect_thought_leakage("<|channel>thought\nhmm\n<channel|>final"),
        )

    def test_niah_prompt_placement_and_validation(self) -> None:
        pk10 = make_passkey(65536, 0.10)
        pk50 = make_passkey(65536, 0.50)
        pk90 = make_passkey(65536, 0.90)
        self.assertEqual(len({pk10, pk50, pk90}), 3)

        for frac, pk in ((0.10, pk10), (0.50, pk50), (0.90, pk90)):
            prompt, idx = build_niah_prompt(100, frac, pk)
            self.assertEqual(prompt.count(pk), 1)
            self.assertEqual(idx, round(frac * 100))
            pos_ratio = prompt.index(pk) / float(len(prompt))
            self.assertAlmostEqual(pos_ratio, frac, delta=0.06)

        ok, leaks, _ = check_niah_answer(f"The passkey is {pk50}.", pk50)
        self.assertTrue(ok)
        self.assertEqual(leaks, [])

        ok_bad, leaks_bad, _ = check_niah_answer(f"<think>found</think>{pk50}", pk50)
        self.assertFalse(ok_bad)
        self.assertTrue(len(leaks_bad) >= 1)

        ok_miss, _, _ = check_niah_answer("SONIC-65K-P50-WRONG1", pk50)
        self.assertFalse(ok_miss)

    def test_exact_parity_diagnostics(self) -> None:
        ok, kind, _ = check_exact_parity("hello world", "hello world")
        self.assertTrue(ok)
        self.assertEqual(kind, "EXACT (100%)")

        ok2, kind2, detail2 = check_exact_parity("hello world", "hello worlD")
        self.assertFalse(ok2)
        self.assertEqual(kind2, "MISMATCH")
        self.assertIn("char 10", detail2)

    def test_mock_server_end_to_end_and_formatters(self) -> None:
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSonicHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            client = SonicServerClient(f"http://127.0.0.1:{port}", timeout_s=15)
            tel = client.wait_ready(startup_timeout_s=5)
            self.assertTrue(tel.model_loaded)
            self.assertTrue(tel.mtp_loaded)

            tpb, ovh = client.calibrate_tokens_per_block()
            self.assertGreater(tpb, 10.0)
            self.assertGreater(ovh, 0)

            depth_rows = run_depth_sweep_suite(
                client,
                ctx=DEFAULT_CTX,
                depths=[0, 4096],
                gen_tokens=32,
                has_mtp=True,
                toks_per_block=tpb,
                overhead_tokens=ovh,
            )
            self.assertEqual(len(depth_rows), 2)
            self.assertTrue(all(r.passed for r in depth_rows))
            self.assertGreater(
                depth_rows[1].spec_hybrid_tg_tps, depth_rows[1].chat_base_tg_tps
            )

            think_rows = run_thinking_off_suite(
                cli_bin=None,
                client=client,
                model_path=Path("mock.gguf"),
                ctx=DEFAULT_CTX,
                kv_dtype="fp8",
                tier="gpu_ram",
                timeout_s=15,
            )
            self.assertEqual(len(think_rows), 4)
            self.assertTrue(all(r.passed for r in think_rows))

            niah_rows = run_niah_suite(
                client,
                ctx=DEFAULT_CTX,
                niah_depths=[2048],
                positions=[0.10, 0.50, 0.90],
                has_mtp=True,
                toks_per_block=tpb,
                overhead_tokens=ovh,
            )
            # 3 greedy (10%, 50%, 90%) + 2 spec checks at 50%
            self.assertEqual(len(niah_rows), 5)
            self.assertTrue(all(r.passed for r in niah_rows))

            parity_rows = run_parity_suite(
                cli_bin=None,
                client=client,
                model_path=Path("mock.gguf"),
                mtp_path=Path("mock-mtp.gguf"),
                worktree_root=Path.cwd(),
                ctx=DEFAULT_CTX,
                kv_dtype="fp8",
                tier="gpu_ram",
                parity_depths=[2048],
                toks_per_block=tpb,
                overhead_tokens=ovh,
                timeout_s=15,
            )
            self.assertEqual(len(parity_rows), 2)
            self.assertTrue(all(r.passed for r in parity_rows))

            report = FullReport(
                schema_version=SCHEMA_VERSION,
                timestamp_utc="2026-12-27T12:00:00Z",
                pass_label="Self-Test Mock Pass",
                git_branch="test-branch",
                git_sha="deadbeef",
                ctx=DEFAULT_CTX,
                kv_dtype="fp8",
                tier="gpu_ram",
                model="mock-gemma4.gguf",
                mtp="mock-mtp.gguf",
                gpu_name="Mock RTX 4060",
                gpu_vram_total_mib=8188.0,
                suites_requested=list(DEFAULT_SUITES),
                bench_summary=BenchSummaryResult(
                    ran=True,
                    passed=True,
                    exit_code=0,
                    load_ms=850.0,
                    pp512_tps=7100.0,
                    tg128_tps=64.0,
                    vram_used_mib=5600.0,
                    kv_vram_mib=1024.0,
                    detail="ok",
                ),
                depth_sweep=depth_rows,
                tiers=[
                    TierResult(
                        tier="gpu_only",
                        surface="sonic-cli",
                        status="OOM_SKIP",
                        passed=False,
                        load_ms=0.0,
                        wall_s=0.5,
                        pp_tps=0.0,
                        tg_tps=0.0,
                        vram_mib=0.0,
                        ram_mib=0.0,
                        nvme_mib=0.0,
                        nvme_gbps=0.0,
                        detail="VRAM full at 128K",
                    ),
                    TierResult(
                        tier="gpu_ram",
                        surface="sonic-cli",
                        status="PASS",
                        passed=True,
                        load_ms=880.0,
                        wall_s=2.1,
                        pp_tps=5200.0,
                        tg_tps=63.2,
                        vram_mib=5620.0,
                        ram_mib=2205.0,
                        nvme_mib=0.0,
                        nvme_gbps=0.0,
                        detail="ok",
                    ),
                ],
                thinking_checks=think_rows,
                niah_checks=niah_rows,
                parity_checks=parity_rows,
            )
            report.all_passed = compute_all_passed(report)
            self.assertTrue(report.all_passed)

            # Verify a non-gpu_only tier failure flips overall verdict to False
            report.tiers.append(
                TierResult(
                    tier="gpu_nvme",
                    surface="sonic-cli",
                    status="FAIL",
                    passed=False,
                    load_ms=0.0,
                    wall_s=1.0,
                    pp_tps=0.0,
                    tg_tps=0.0,
                    vram_mib=0.0,
                    ram_mib=0.0,
                    nvme_mib=0.0,
                    nvme_gbps=0.0,
                    detail="simulated failure",
                )
            )
            self.assertFalse(compute_all_passed(report))
            report.tiers.pop()

            md = render_markdown_report(report)
            self.assertIn("## 128K Benchmark & Lossless QA - Self-Test Mock Pass", md)
            self.assertIn("### `sonic-bench` Engine Snapshot", md)
            self.assertIn("### 128K Context Depth Sweep", md)
            self.assertIn("### All 4 Explicit Offload Tiers", md)
            self.assertIn("### Reasoning / Thinking OFF Leakage Verification", md)
            self.assertIn(
                "### 128K Needle-in-a-Haystack (NIAH) Lossless Retrieval QA", md
            )
            self.assertIn("### Greedy Exact-Match Parity", md)

            js = serialize_json_report(report)
            parsed = json.loads(js)
            self.assertEqual(parsed["ctx"], 131072)
            self.assertTrue(parsed["all_passed"])
        finally:
            httpd.shutdown()
            httpd.server_close()


def run_self_test() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Bench128kSelfTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Orchestration
# ---------------------------------------------------------------------------


def parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_str_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sonic 128K Context (--ctx 131072) Benchmark & Lossless QA Harness "
            "(stdlib-only; tests sonic-bench, sonic-cli, and sonic-server)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/bench_128k.py --self-test\n"
            "  python scripts/bench_128k.py --bin-dir build --ctx 131072 --kv-dtype fp8 \\\n"
            "      --pass-label 'Pass 0 Baseline' --md-out bench_128k.md --json-out bench_128k.json\n"
            "  python scripts/bench_128k.py --suite depth,niah,parity --quick --kv-dtype fp8\n"
            "  python scripts/bench_128k.py --suite tiers --ctx 131072 --kv-dtype fp8\n"
        ),
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run GPU-free unit & mock-server self-tests and exit.",
    )
    parser.add_argument(
        "--bin-dir",
        default="build",
        help="Directory containing sonic-bench/sonic-cli/sonic-server (default: build).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Path to main GGUF model (default: $SONIC_MODEL or {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--mtp",
        default=None,
        help="Path to MTP drafter GGUF (auto-discovered beside --model if omitted).",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=DEFAULT_CTX,
        help=f"Context window size passed as --ctx (default: {DEFAULT_CTX}).",
    )
    parser.add_argument(
        "--kv-dtype",
        default=DEFAULT_KV_DTYPE,
        help=f"KV cache dtype passed as --kv-dtype (e.g. f16, fp8, q8, q4; default: {DEFAULT_KV_DTYPE}).",
    )
    parser.add_argument(
        "--tier",
        default="gpu_ram",
        choices=DEFAULT_TIERS,
        help="Primary offload tier for depth/niah/parity server runs (default: gpu_ram).",
    )
    parser.add_argument(
        "--tiers",
        default=",".join(DEFAULT_TIERS),
        help="Comma-separated offload tiers for the tiers suite (default: gpu_only,gpu_ram,gpu_nvme,gpu_ram_nvme).",
    )
    parser.add_argument(
        "--suite",
        default="all",
        help=(
            "Suites to run: 'all' or comma-separated subset of "
            "bench,depth,tiers,thinking,niah,parity (default: all)."
        ),
    )
    parser.add_argument(
        "--depths",
        default=None,
        help="Comma-separated context depths for depth sweep (default: 0,4096,16384,32768,65536,120000).",
    )
    parser.add_argument(
        "--niah-depths",
        default=None,
        help="Comma-separated context depths for 128K NIAH QA (default: 65536,115000).",
    )
    parser.add_argument(
        "--niah-positions",
        default="0.10,0.50,0.90",
        help="Comma-separated fractional needle positions in [0,1] (default: 0.10,0.50,0.90).",
    )
    parser.add_argument(
        "--parity-depths",
        default=None,
        help="Comma-separated long-context depths for server parity QA (default: 4096,32768,65536).",
    )
    parser.add_argument(
        "--gen-tokens",
        type=int,
        default=None,
        help="Tokens to generate per depth-sweep measurement (default: 128, or 64 with --quick).",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="Reuse an already-running sonic-server URL (e.g. http://127.0.0.1:11435) instead of spawning one.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Explicit localhost port for spawned sonic-server (default: ephemeral free port).",
    )
    parser.add_argument(
        "--pass-label",
        default="128K Sprint Check",
        help="Label shown in Markdown heading for docs/LIVE_128K_OPT_LOG.md.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Shorter depth/NIAH/token counts for rapid kernel-iteration feedback.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-request / per-invocation timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=240,
        help="Timeout waiting for sonic-server model load & warmup in seconds (default: 240).",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Optional path to write Markdown report (ready for docs/LIVE_128K_OPT_LOG.md).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write structured JSON report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.suite.strip().lower() == "all":
        suites = list(DEFAULT_SUITES)
    else:
        suites = parse_str_list(args.suite.lower())
        invalid = [s for s in suites if s not in DEFAULT_SUITES]
        if invalid:
            parser.error(
                f"Unknown suite(s): {', '.join(invalid)}. Valid: {', '.join(DEFAULT_SUITES)}"
            )

    worktree_root, shared_root = resolve_worktree_and_shared_roots(Path(__file__))
    git_branch, git_sha = get_git_info(worktree_root)
    model_path, mtp_path = resolve_models(args.model, args.mtp)

    bench_bin = resolve_binary("sonic-bench", args.bin_dir, worktree_root, shared_root)
    cli_bin = resolve_binary("sonic-cli", args.bin_dir, worktree_root, shared_root)
    server_bin = resolve_binary(
        "sonic-server", args.bin_dir, worktree_root, shared_root
    )

    needs_server = any(s in suites for s in ("depth", "thinking", "niah", "parity"))
    if "bench" in suites and bench_bin is None:
        raise FileNotFoundError(
            f"sonic-bench binary not found under {args.bin_dir}; build via scripts/build-engine.ps1"
        )
    if any(s in suites for s in ("tiers", "thinking", "parity")) and cli_bin is None:
        raise FileNotFoundError(
            f"sonic-cli binary not found under {args.bin_dir}; build via scripts/build-engine.ps1"
        )
    if needs_server and not args.server_url and server_bin is None:
        raise FileNotFoundError(
            f"sonic-server binary not found under {args.bin_dir}; build via scripts/build-engine.ps1"
        )

    depths = (
        parse_int_list(args.depths)
        if args.depths
        else list(QUICK_DEPTHS if args.quick else DEFAULT_DEPTHS)
    )
    niah_depths = (
        parse_int_list(args.niah_depths)
        if args.niah_depths
        else list(QUICK_NIAH_DEPTHS if args.quick else DEFAULT_NIAH_DEPTHS)
    )
    niah_positions = parse_float_list(args.niah_positions)
    parity_depths = (
        parse_int_list(args.parity_depths)
        if args.parity_depths
        else list(QUICK_PARITY_DEPTHS if args.quick else DEFAULT_PARITY_DEPTHS)
    )
    tiers_list = parse_str_list(args.tiers)
    gen_tokens = (
        args.gen_tokens if args.gen_tokens is not None else (64 if args.quick else 128)
    )

    gpu_name, _, gpu_total_mib = query_nvidia_smi()
    report = FullReport(
        schema_version=SCHEMA_VERSION,
        timestamp_utc=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        pass_label=args.pass_label,
        git_branch=git_branch,
        git_sha=git_sha,
        ctx=args.ctx,
        kv_dtype=args.kv_dtype,
        tier=args.tier,
        model=str(model_path),
        mtp=str(mtp_path) if mtp_path else "",
        gpu_name=gpu_name,
        gpu_vram_total_mib=gpu_total_mib,
        suites_requested=suites,
    )

    print(
        f"[bench_128k] ctx={args.ctx} kv={args.kv_dtype} tier={args.tier} "
        f"suites={','.join(suites)} model={model_path.name}",
        file=sys.stderr,
    )

    # 1. sonic-bench snapshot (runs standalone before server takes VRAM)
    if "bench" in suites and bench_bin is not None:
        print(
            f"[bench_128k] Running sonic-bench ({bench_bin.name})...", file=sys.stderr
        )
        bs, _ = run_sonic_bench_suite(
            bench_bin,
            model_path,
            mtp_path,
            ctx=args.ctx,
            kv_dtype=args.kv_dtype,
            quick=args.quick,
            include_tiers=False,
            timeout_s=args.timeout,
        )
        report.bench_summary = bs
        if bs.gpu_name and not report.gpu_name:
            report.gpu_name = bs.gpu_name
        if bs.vram_total_mib > 0.0 and report.gpu_vram_total_mib <= 0.0:
            report.gpu_vram_total_mib = bs.vram_total_mib

    # 2. All 4 explicit offload tiers via sonic-cli (standalone so VRAM is clean)
    if "tiers" in suites and cli_bin is not None:
        print(
            f"[bench_128k] Running 4-tier sweep via sonic-cli ({','.join(tiers_list)})...",
            file=sys.stderr,
        )
        report.tiers.extend(
            run_tiers_suite(
                cli_bin,
                model_path,
                ctx=args.ctx,
                kv_dtype=args.kv_dtype,
                tiers=tiers_list,
                max_tokens=32 if args.quick else 48,
                timeout_s=args.timeout,
            )
        )

    # 3. CLI-side Thinking OFF + Parity checks (before spinning up server VRAM)
    if "thinking" in suites and cli_bin is not None:
        print("[bench_128k] Running sonic-cli thinking-OFF checks...", file=sys.stderr)
        report.thinking_checks.extend(
            run_thinking_off_suite(
                cli_bin=cli_bin,
                client=None,
                model_path=model_path,
                ctx=args.ctx,
                kv_dtype=args.kv_dtype,
                tier=args.tier,
                timeout_s=args.timeout,
            )
        )

    if "parity" in suites and cli_bin is not None:
        print("[bench_128k] Running sonic-cli greedy parity checks...", file=sys.stderr)
        report.parity_checks.extend(
            run_parity_suite(
                cli_bin=cli_bin,
                client=None,
                model_path=model_path,
                mtp_path=mtp_path,
                worktree_root=worktree_root,
                ctx=args.ctx,
                kv_dtype=args.kv_dtype,
                tier=args.tier,
                parity_depths=[],
                toks_per_block=100.0,
                overhead_tokens=32,
                timeout_s=args.timeout,
            )
        )

    # 4. Managed (or external) sonic-server for 128K Depth Sweep, NIAH, Thinking-OFF & Long Parity
    if needs_server:

        def _run_server_suites(client: SonicServerClient, tel: ServerTelemetry) -> None:
            if tel.vram_total_mib > 0.0 and report.gpu_vram_total_mib <= 0.0:
                report.gpu_vram_total_mib = tel.vram_total_mib
            has_mtp = tel.mtp_loaded and (mtp_path is not None)
            tpb, ovh = client.calibrate_tokens_per_block()
            print(
                f"[bench_128k] Server ready: VRAM={tel.vram_used_mib:.0f}/{tel.vram_total_mib:.0f} MiB "
                f"mtp={has_mtp} cal={tpb:.1f} tok/block (overhead={ovh})",
                file=sys.stderr,
            )

            if "depth" in suites:
                print(
                    f"[bench_128k] Running 128K depth sweep ({depths})...",
                    file=sys.stderr,
                )
                report.depth_sweep.extend(
                    run_depth_sweep_suite(
                        client,
                        ctx=args.ctx,
                        depths=depths,
                        gen_tokens=gen_tokens,
                        has_mtp=has_mtp,
                        toks_per_block=tpb,
                        overhead_tokens=ovh,
                    )
                )

            if "thinking" in suites:
                print(
                    "[bench_128k] Running sonic-server thinking-OFF checks...",
                    file=sys.stderr,
                )
                report.thinking_checks.extend(
                    run_thinking_off_suite(
                        cli_bin=None,
                        client=client,
                        model_path=model_path,
                        ctx=args.ctx,
                        kv_dtype=args.kv_dtype,
                        tier=args.tier,
                        timeout_s=args.timeout,
                    )
                )

            if "niah" in suites:
                print(
                    f"[bench_128k] Running 128K NIAH QA (depths={niah_depths}, pos={niah_positions})...",
                    file=sys.stderr,
                )
                report.niah_checks.extend(
                    run_niah_suite(
                        client,
                        ctx=args.ctx,
                        niah_depths=niah_depths,
                        positions=niah_positions,
                        has_mtp=has_mtp,
                        toks_per_block=tpb,
                        overhead_tokens=ovh,
                    )
                )

            if "parity" in suites and parity_depths:
                print(
                    f"[bench_128k] Running 128K long-context greedy parity (depths={parity_depths})...",
                    file=sys.stderr,
                )
                report.parity_checks.extend(
                    run_parity_suite(
                        cli_bin=None,
                        client=client,
                        model_path=model_path,
                        mtp_path=mtp_path,
                        worktree_root=worktree_root,
                        ctx=args.ctx,
                        kv_dtype=args.kv_dtype,
                        tier=args.tier,
                        parity_depths=parity_depths,
                        toks_per_block=tpb,
                        overhead_tokens=ovh,
                        timeout_s=args.timeout,
                    )
                )

        if args.server_url:
            ext_client = SonicServerClient(args.server_url, timeout_s=args.timeout)
            ext_tel = ext_client.wait_ready(startup_timeout_s=30)
            _run_server_suites(ext_client, ext_tel)
        else:
            assert server_bin is not None
            with ManagedSonicServer(
                server_bin,
                model_path,
                mtp_path,
                ctx=args.ctx,
                kv_dtype=args.kv_dtype,
                tier=args.tier,
                port=args.port,
                timeout_s=args.timeout,
                startup_timeout_s=args.startup_timeout,
            ) as (srv_client, srv_tel):
                _run_server_suites(srv_client, srv_tel)

    report.all_passed = compute_all_passed(report)
    md_text = render_markdown_report(report)
    print(md_text)

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")
        print(f"[bench_128k] Wrote Markdown report to {md_path}", file=sys.stderr)

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(serialize_json_report(report), encoding="utf-8")
        print(f"[bench_128k] Wrote JSON report to {json_path}", file=sys.stderr)

    return 0 if report.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
