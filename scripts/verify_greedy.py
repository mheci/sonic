#!/usr/bin/env python3
"""Lossless greedy parity and multimodal coherence verification harness for Sonic CUDA."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TELEMETRY_RE = re.compile(
    r"\[sonic-cli\]\s+prompt=(?P<prompt_tok>\d+)\s+tok.*?"
    r"prefill=(?P<pp_tps>[\d.]+)\s+tok/s\s+\((?P<pp_ms>[\d.]+)\s+ms\)\s+\|\s+"
    r"gen=(?P<gen_tok>\d+)\s+tok\s+\|\s+"
    r"decode=(?P<tg_tps>[\d.]+)\s+tok/s\s+\((?P<tg_ms>[\d.]+)\s+ms\)"
)
MTP_RE = re.compile(r"MTP\s+accept=(?P<accept>[\d.]+)%\s+speedup=(?P<speedup>[\d.]+)x")
VISION_RE = re.compile(r"vision=(?P<vis_ms>[\d.]+)\s+ms")
AUDIO_RE = re.compile(r"audio=(?P<aud_ms>[\d.]+)\s+ms")


@dataclass
class CheckOutcome:
    case_id: str
    mode: str
    passed: bool
    match_kind: str
    prefill_tps: float
    decode_tps: float
    wall_s: float
    detail: str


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


def resolve_reference_json(
    explicit: str | None, worktree_root: Path, shared_root: Path
) -> Path:
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Reference JSON not found at explicit path: {path}"
            )
        return path

    candidates = [
        worktree_root / "bench_tools" / "reference_outputs.json",
        shared_root / "bench_tools" / "reference_outputs.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate bench_tools/reference_outputs.json (checked: {searched})"
    )


def resolve_sonic_cli(bin_dir_arg: str, worktree_root: Path) -> Path:
    exe_names = (
        ["sonic-cli.exe", "sonic-cli"]
        if os.name == "nt"
        else ["sonic-cli", "sonic-cli.exe"]
    )
    raw_dir = Path(bin_dir_arg)
    base_dir = raw_dir if raw_dir.is_absolute() else (worktree_root / raw_dir)
    search_dirs = [base_dir, base_dir / "Release"]
    for directory in search_dirs:
        for name in exe_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    checked = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"sonic-cli binary not found in {checked}; build via scripts/build-engine.ps1 first"
    )


def resolve_model_paths(
    ref_doc: dict[str, Any],
    model_arg: str | None,
    mmproj_arg: str | None,
    mtp_arg: str | None,
) -> tuple[Path, Path | None, Path | None]:
    model_dir = Path(str(ref_doc.get("model_dir", "")))
    if model_arg:
        main_model = Path(model_arg).resolve()
    elif os.environ.get("SONIC_MODEL"):
        main_model = Path(os.environ["SONIC_MODEL"]).resolve()
    else:
        main_model = (model_dir / str(ref_doc["main_model"])).resolve()

    if not main_model.is_file():
        raise FileNotFoundError(f"Main GGUF model not found: {main_model}")

    companion_dir = main_model.parent

    if mmproj_arg:
        mmproj: Path | None = Path(mmproj_arg).resolve()
    else:
        ref_mm = str(ref_doc.get("mmproj_model", ""))
        cand_mm = companion_dir / ref_mm if ref_mm else Path()
        if ref_mm and cand_mm.is_file():
            mmproj = cand_mm.resolve()
        else:
            found_mm = sorted(companion_dir.glob("*mmproj*.gguf"))
            mmproj = found_mm[0].resolve() if found_mm else None

    if mtp_arg:
        mtp: Path | None = Path(mtp_arg).resolve()
    else:
        ref_mtp = str(ref_doc.get("mtp_model", ""))
        cand_mtp = companion_dir / ref_mtp if ref_mtp else Path()
        if ref_mtp and cand_mtp.is_file():
            mtp = cand_mtp.resolve()
        else:
            found_mtp = sorted(companion_dir.glob("*mtp*.gguf"))
            mtp = found_mtp[0].resolve() if found_mtp else None

    return main_model, mmproj, mtp


def strip_cli_trailing_newline(stdout: str) -> str:
    """Strip only the single trailing newline emitted by sonic_cli.cpp after streaming."""
    if stdout.endswith("\n"):
        return stdout[:-1]
    return stdout


def first_diff_summary(expected: str, actual: str) -> str:
    limit = min(len(expected), len(actual))
    mismatch_at = limit
    for idx in range(limit):
        if expected[idx] != actual[idx]:
            mismatch_at = idx
            break
    exp_snip = repr(expected[max(0, mismatch_at - 12) : mismatch_at + 24])
    act_snip = repr(actual[max(0, mismatch_at - 12) : mismatch_at + 24])
    return (
        f"diff at char {mismatch_at} (len actual={len(actual)} vs expected={len(expected)}): "
        f"got {act_snip}, expected {exp_snip}"
    )


def check_text_parity(
    expected_ref: str,
    actual: str,
    finish_reason: str,
    require_exact: bool,
    baseline_greedy: str | None = None,
) -> tuple[bool, str, str]:
    """Compare actual greedy output against reference_outputs.json (and Sonic standard greedy if speculative)."""
    if not actual:
        return False, "EMPTY", "stdout was empty"

    if baseline_greedy is not None and actual != baseline_greedy:
        return False, "MISMATCH-STD", first_diff_summary(baseline_greedy, actual)

    if actual == expected_ref:
        return True, "EXACT (100%)", f"{len(actual)} chars exact"

    if not require_exact and finish_reason == "length":
        # Allow strict character-for-character prefix match only within +/- 1 boundary token at max_tokens cutoff
        min_len = min(len(expected_ref), len(actual))
        max_len = max(len(expected_ref), len(actual))
        if (
            min_len > 0
            and (max_len - min_len) <= 16
            and expected_ref[:min_len] == actual[:min_len]
        ):
            return True, "PREFIX (100%)", f"{min_len}/{max_len} chars prefix-exact"

    return False, "MISMATCH", first_diff_summary(expected_ref, actual)


def check_vision_coherence(actual: str) -> tuple[bool, str, str]:
    cleaned = actual.strip()
    if len(cleaned) < 16:
        return (
            False,
            "TOO-SHORT",
            f"output too short ({len(cleaned)} chars): {cleaned!r}",
        )
    lower = cleaned.lower()
    required_pairs = [
        ("red", "circle"),
        ("blue", "square"),
        ("green", "triangle"),
    ]
    missing: list[str] = []
    for color, shape in required_pairs:
        if color not in lower:
            missing.append(color)
        if shape not in lower:
            missing.append(shape)
    if missing:
        return False, "MISSING-SHAPES", f"missing {missing} in {cleaned!r}"
    return True, "COHERENT", "Red/circle, Blue/square, Green/triangle verified"


def check_audio_coherence(actual: str) -> tuple[bool, str, str]:
    cleaned = actual.strip()
    if len(cleaned) < 20:
        return (
            False,
            "TOO-SHORT",
            f"output too short ({len(cleaned)} chars): {cleaned!r}",
        )
    words = [w for w in re.split(r"\W+", cleaned.lower()) if w]
    if len(words) < 5:
        return False, "INCOHERENT", f"too few words ({len(words)}): {cleaned!r}"
    unique_ratio = len(set(words)) / float(len(words))
    if unique_ratio < 0.30:
        return (
            False,
            "REPETITIVE",
            f"low lexical diversity ({unique_ratio:.2f}): {cleaned!r}",
        )

    lower = cleaned.lower()
    tone_terms = (
        "tone",
        "tones",
        "note",
        "pitch",
        "pitched",
        "frequency",
        "sine",
        "beep",
        "hum",
        "sustained",
        "resonant",
        "musical",
        "synthesizer",
        "electronic",
        "440",
        "hz",
    )
    matched = [term for term in tone_terms if term in lower]
    if not matched:
        return False, "NO-TONE-DESC", f"no tone descriptor found in {cleaned!r}"
    return True, "COHERENT", f"matched tone descriptors: {', '.join(matched[:4])}"


def run_cli_case(
    cli_bin: Path,
    args: list[str],
    timeout_s: int,
) -> tuple[int, str, str, float, float, float, str]:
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
    pp_tps = 0.0
    tg_tps = 0.0
    extra_notes: list[str] = []

    tel_match = TELEMETRY_RE.search(proc.stderr)
    if tel_match:
        pp_tps = float(tel_match.group("pp_tps"))
        tg_tps = float(tel_match.group("tg_tps"))
    mtp_match = MTP_RE.search(proc.stderr)
    if mtp_match:
        extra_notes.append(
            f"acc={mtp_match.group('accept')}% ({mtp_match.group('speedup')}x)"
        )
    vis_match = VISION_RE.search(proc.stderr)
    if vis_match:
        extra_notes.append(f"vis={vis_match.group('vis_ms')}ms")
    aud_match = AUDIO_RE.search(proc.stderr)
    if aud_match:
        extra_notes.append(f"aud={aud_match.group('aud_ms')}ms")

    return (
        proc.returncode,
        strip_cli_trailing_newline(proc.stdout),
        proc.stderr,
        wall_s,
        pp_tps,
        tg_tps,
        " ".join(extra_notes),
    )


def print_results_table(outcomes: list[CheckOutcome]) -> None:
    headers = (
        "Case",
        "Mode",
        "Result",
        "Match",
        "Prefill",
        "Decode",
        "Wall",
        "Details",
    )
    rows: list[tuple[str, ...]] = []
    for item in outcomes:
        rows.append(
            (
                item.case_id,
                item.mode,
                "PASS" if item.passed else "FAIL",
                item.match_kind,
                f"{item.prefill_tps:7.1f} t/s",
                f"{item.decode_tps:6.2f} t/s",
                f"{item.wall_s:5.2f}s",
                item.detail,
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for idx, col in enumerate(row):
            widths[idx] = max(widths[idx], len(col))

    def fmt_row(cols: tuple[str, ...]) -> str:
        return " | ".join(col.ljust(widths[idx]) for idx, col in enumerate(cols))

    sep = "-+-".join("-" * w for w in widths)
    print("\n=== Sonic Lossless Greedy & Multimodal Verification ===")
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)
    passed_count = sum(1 for o in outcomes if o.passed)
    status_word = "ALL PASSED" if passed_count == len(outcomes) else "FAILURES DETECTED"
    print(f"Summary: {passed_count}/{len(outcomes)} checks passed ({status_word})\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify 100% lossless greedy parity & multimodal coherence against reference_outputs.json."
    )
    parser.add_argument(
        "--bin-dir",
        default="build",
        help="Directory containing sonic-cli binary (default: build/)",
    )
    parser.add_argument("--model", default=None, help="Path to main GGUF model")
    parser.add_argument("--mmproj", default=None, help="Path to mmproj GGUF model")
    parser.add_argument("--mtp", default=None, help="Path to MTP drafter GGUF model")
    parser.add_argument(
        "--reference", default=None, help="Path to bench_tools/reference_outputs.json"
    )
    parser.add_argument(
        "--timeout", type=int, default=180, help="Per-invocation timeout in seconds"
    )
    parser.add_argument(
        "--json-out", default=None, help="Optional JSON summary output file"
    )
    args = parser.parse_args()

    worktree_root, shared_root = resolve_worktree_and_shared_roots(Path(__file__))
    ref_path = resolve_reference_json(args.reference, worktree_root, shared_root)
    cli_bin = resolve_sonic_cli(args.bin_dir, worktree_root)

    with ref_path.open("r", encoding="utf-8") as fh:
        ref_doc: dict[str, Any] = json.load(fh)

    main_model, mmproj_model, mtp_model = resolve_model_paths(
        ref_doc, args.model, args.mmproj, args.mtp
    )
    prompts_by_id: dict[str, dict[str, Any]] = {
        str(p["id"]): p for p in ref_doc["prompts"]
    }

    print(f"Binary   : {cli_bin}")
    print(f"Reference: {ref_path}")
    print(f"Model    : {main_model}")
    print(f"MTP      : {mtp_model if mtp_model else '<missing>'}")
    print(f"MMProj   : {mmproj_model if mmproj_model else '<missing>'}")

    outcomes: list[CheckOutcome] = []
    std_outputs: dict[str, str] = {}

    # 1. Standard greedy: factual, reasoning, coding
    for pid in ("factual", "reasoning", "coding"):
        pinfo = prompts_by_id[pid]
        cmd_args = [
            "--model",
            str(main_model),
            "--prompt",
            str(pinfo["prompt"]),
            "--max-tokens",
            str(pinfo["max_tokens"]),
            "--temp",
            "0.0",
        ]
        rc, out_text, err_text, wall_s, pp_tps, tg_tps, note = run_cli_case(
            cli_bin, cmd_args, args.timeout
        )
        if rc != 0:
            outcomes.append(
                CheckOutcome(
                    pid,
                    "greedy",
                    False,
                    f"EXIT-{rc}",
                    pp_tps,
                    tg_tps,
                    wall_s,
                    err_text.strip()[-160:],
                )
            )
            continue
        ok, mkind, detail = check_text_parity(
            str(pinfo["greedy_output"]),
            out_text,
            str(pinfo.get("finish_reason", "stop")),
            require_exact=False,
        )
        if ok:
            std_outputs[pid] = out_text
        full_detail = f"{detail} ({note})" if note else detail
        outcomes.append(
            CheckOutcome(pid, "greedy", ok, mkind, pp_tps, tg_tps, wall_s, full_detail)
        )

    # 2. Speculative modes: --mtp, --mtp --spec-tree, --mtp --spec-hybrid (+ tree+hybrid)
    if mtp_model is None or not mtp_model.is_file():
        outcomes.append(
            CheckOutcome(
                "mtp",
                "--mtp",
                False,
                "MISSING-MTP",
                0.0,
                0.0,
                0.0,
                "MTP companion GGUF not found",
            )
        )
    else:
        spec_matrix: list[tuple[str, tuple[str, ...], list[str]]] = [
            ("--mtp", ("factual", "reasoning", "coding"), ["--mtp", str(mtp_model)]),
            (
                "--mtp --spec-tree",
                ("reasoning", "coding"),
                ["--mtp", str(mtp_model), "--spec-tree"],
            ),
            (
                "--mtp --spec-hybrid",
                ("reasoning", "coding"),
                ["--mtp", str(mtp_model), "--spec-hybrid"],
            ),
            (
                "--mtp --spec-tree --spec-hybrid",
                ("reasoning", "coding"),
                ["--mtp", str(mtp_model), "--spec-tree", "--spec-hybrid"],
            ),
        ]
        for mode_label, pids, mode_flags in spec_matrix:
            for pid in pids:
                pinfo = prompts_by_id[pid]
                cmd_args = [
                    "--model",
                    str(main_model),
                    *mode_flags,
                    "--prompt",
                    str(pinfo["prompt"]),
                    "--max-tokens",
                    str(pinfo["max_tokens"]),
                    "--temp",
                    "0.0",
                ]
                rc, out_text, err_text, wall_s, pp_tps, tg_tps, note = run_cli_case(
                    cli_bin, cmd_args, args.timeout
                )
                if rc != 0:
                    outcomes.append(
                        CheckOutcome(
                            pid,
                            mode_label,
                            False,
                            f"EXIT-{rc}",
                            pp_tps,
                            tg_tps,
                            wall_s,
                            err_text.strip()[-160:],
                        )
                    )
                    continue
                ok, mkind, detail = check_text_parity(
                    str(pinfo["greedy_output"]),
                    out_text,
                    str(pinfo.get("finish_reason", "stop")),
                    require_exact=True,
                    baseline_greedy=std_outputs.get(pid),
                )
                full_detail = f"{detail} ({note})" if note else detail
                outcomes.append(
                    CheckOutcome(
                        pid, mode_label, ok, mkind, pp_tps, tg_tps, wall_s, full_detail
                    )
                )

    # 3. Multimodal Vision & Audio
    if mmproj_model is None or not mmproj_model.is_file():
        outcomes.append(
            CheckOutcome(
                "multimodal",
                "vision+audio",
                False,
                "MISSING-MMPROJ",
                0.0,
                0.0,
                0.0,
                "mmproj companion GGUF not found",
            )
        )
    else:
        vis_cfg = ref_doc["multimodal"]["vision"]
        vis_fixture = worktree_root / "scripts" / "fixtures" / "test_vision.png"
        if not vis_fixture.is_file():
            vis_fixture = shared_root / str(vis_cfg["fixture"])
        vis_args = [
            "--model",
            str(main_model),
            "--mmproj",
            str(mmproj_model),
            "--image",
            str(vis_fixture),
            "--prompt",
            str(vis_cfg["prompt"]),
            "--max-tokens",
            "96",
            "--temp",
            "0.0",
        ]
        rc, out_text, err_text, wall_s, pp_tps, tg_tps, note = run_cli_case(
            cli_bin, vis_args, args.timeout
        )
        if rc != 0:
            outcomes.append(
                CheckOutcome(
                    "vision",
                    "mmproj",
                    False,
                    f"EXIT-{rc}",
                    pp_tps,
                    tg_tps,
                    wall_s,
                    err_text.strip()[-160:],
                )
            )
        else:
            ok, mkind, detail = check_vision_coherence(out_text)
            full_detail = f"{detail} ({note})" if note else detail
            outcomes.append(
                CheckOutcome(
                    "vision", "mmproj", ok, mkind, pp_tps, tg_tps, wall_s, full_detail
                )
            )

        aud_cfg = ref_doc["multimodal"]["audio"]
        aud_fixture = worktree_root / "scripts" / "fixtures" / "test_audio.wav"
        if not aud_fixture.is_file():
            aud_fixture = shared_root / str(aud_cfg["fixture"])
        aud_args = [
            "--model",
            str(main_model),
            "--mmproj",
            str(mmproj_model),
            "--audio",
            str(aud_fixture),
            "--prompt",
            str(aud_cfg["prompt"]),
            "--max-tokens",
            "96",
            "--temp",
            "0.0",
        ]
        rc, out_text, err_text, wall_s, pp_tps, tg_tps, note = run_cli_case(
            cli_bin, aud_args, args.timeout
        )
        if rc != 0:
            outcomes.append(
                CheckOutcome(
                    "audio",
                    "mmproj",
                    False,
                    f"EXIT-{rc}",
                    pp_tps,
                    tg_tps,
                    wall_s,
                    err_text.strip()[-160:],
                )
            )
        else:
            ok, mkind, detail = check_audio_coherence(out_text)
            full_detail = f"{detail} ({note})" if note else detail
            outcomes.append(
                CheckOutcome(
                    "audio", "mmproj", ok, mkind, pp_tps, tg_tps, wall_s, full_detail
                )
            )

    print_results_table(outcomes)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "binary": str(cli_bin),
            "reference": str(ref_path),
            "model": str(main_model),
            "all_passed": all(o.passed for o in outcomes),
            "checks": [asdict(o) for o in outcomes],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all(o.passed for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
