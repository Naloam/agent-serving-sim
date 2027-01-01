"""Exercise real-arrival replay CLIs without downloading the Azure trace."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from ass.workload.schema import PromptBreakdown, TraceRequest, write_trace


def test_exp013_cli_with_synthetic_windows(tmp_path: Path) -> None:
    windows = tmp_path / "windows"
    windows.mkdir()
    (windows / "calm.txt").write_text("0\n1\n", encoding="utf-8")
    (windows / "burst.txt").write_text("0\n0.001\n0.002\n0.003\n", encoding="utf-8")
    (windows / "burst_tokens.csv").write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n1000.0,1200,64\n1000.001,1500,48\n",
        encoding="utf-8",
    )

    sessions = tmp_path / "coding.jsonl"
    write_trace(
        [
            TraceRequest("code", 1, 0.0, PromptBreakdown(100, 10, 0, 40), 64, 0.0, "coding", 1),
            TraceRequest("code", 2, 0.2, PromptBreakdown(100, 10, 104, 50), 64, 0.0, "coding", 1),
        ],
        sessions,
    )
    extra_sessions = tmp_path / "search.jsonl"
    write_trace(
        [TraceRequest("search", 1, 0.0, PromptBreakdown(50, 0, 0, 20), 32, 0.0, "search", 1)],
        extra_sessions,
    )

    script = Path(__file__).resolve().parents[1] / "experiments" / "exp013_prefix_aware_admission.py"
    out = tmp_path / "results"
    result = subprocess.run(
        [
            sys.executable, str(script),
            "--azure", str(tmp_path / "not-downloaded.csv"),
            "--session-trace", str(sessions),
            "--extra-session-trace", str(extra_sessions),
            "--window-dir", str(windows),
            "--out-dir", str(out),
            "--seed", "7",
            "--max-concurrent", "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    payload = json.loads((out / "exp013_summary.json").read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    rows = payload["rows"]
    request_counts = {
        ("calm", "sessions"): 2,
        ("burst", "sessions"): 4,
        ("burst", "tokens"): 2,
        ("burst", "mixed"): 4,
    }
    expected_arms = {
        (regime, mode, admission)
        for regime, mode in request_counts
        for admission in ("fifo", "sjf", "session-chain")
    }
    assert len(rows) == len(expected_arms)
    assert {(row["regime"], row["mode"], row["admission"]) for row in rows} == expected_arms
    for row in rows:
        assert row["requests"] == request_counts[row["regime"], row["mode"]]
        for metric in ("jct_mean", "jct_p95"):
            assert math.isfinite(row[metric]) and row[metric] > 0
        assert math.isfinite(row["queue_delay_mean"]) and row["queue_delay_mean"] >= 0
        assert 0 <= row["hit_rate"] <= 1

    with (out / "exp013_summary.csv").open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert csv_rows == [{key: str(value) for key, value in row.items()} for row in rows]


@pytest.mark.parametrize(
    "script_name",
    ["exp012_real_arrival_replay.py", "exp013_prefix_aware_admission.py"],
)
def test_session_replay_cli_rejects_empty_trace(tmp_path: Path, script_name: str) -> None:
    windows = tmp_path / "windows"
    windows.mkdir()
    (windows / "calm.txt").write_text("0\n1\n", encoding="utf-8")
    (windows / "burst.txt").write_text("0\n0.001\n", encoding="utf-8")
    empty_trace = tmp_path / "empty.jsonl"
    empty_trace.write_text("\n", encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "experiments" / script_name
    result = subprocess.run(
        [
            sys.executable, str(script),
            "--session-trace", str(empty_trace),
            "--window-dir", str(windows),
            "--out-dir", str(tmp_path / "results"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert f"no session requests in {empty_trace}" in result.stderr
    assert "Traceback" not in result.stderr
    assert not list((tmp_path / "results").glob("*.json"))
    assert not list((tmp_path / "results").glob("*.csv"))


@pytest.mark.parametrize("bad_cache", ["\n", "0\nnan\n", "0\n-1\n", "not-a-number\n"])
def test_replay_rejects_invalid_window_without_azure(tmp_path: Path, bad_cache: str) -> None:
    windows = tmp_path / "windows"
    windows.mkdir()
    (windows / "burst.txt").write_text("0\n0.05\n", encoding="utf-8")
    calm = windows / "calm.txt"
    calm.write_text(bad_cache, encoding="utf-8")
    result = run_with_cached_windows(tmp_path)
    assert result.returncode == 1
    assert str(calm) in result.stderr
    assert "missing or invalid" in result.stderr
    assert "Traceback" not in result.stderr


def test_replay_rebuilds_invalid_window_when_azure_exists(tmp_path: Path) -> None:
    windows = tmp_path / "windows"
    windows.mkdir()
    (windows / "burst.txt").write_text("0\n", encoding="utf-8")
    calm = windows / "calm.txt"
    calm.write_text("\n", encoding="utf-8")
    (tmp_path / "azure.csv").write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "120.01,1200,20\n120.10,1300,20\n",
        encoding="utf-8",
    )

    result = run_with_cached_windows(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calm.read_text(encoding="utf-8").split()) == 2
    summary = json.loads((tmp_path / "results" / "exp013_summary.json").read_text("utf-8"))
    assert {row["requests"] for row in summary["rows"]} == {2}


def test_replay_cache_tracks_the_requested_csv(tmp_path: Path) -> None:
    def source(path: Path, count: int) -> None:
        path.write_text(
            "TIMESTAMP,ContextTokens,GeneratedTokens\n"
            + "".join(f"{120 + i / 10:.2f},1200,20\n" for i in range(count)),
            encoding="utf-8",
        )

    def run(path: Path, count: int) -> str:
        result = run_with_cached_windows(tmp_path, path)
        assert result.returncode == 0, result.stdout + result.stderr
        summary = json.loads((tmp_path / "results" / "exp013_summary.json").read_text("utf-8"))
        assert {row["requests"] for row in summary["rows"]} == {count}
        with (tmp_path / "windows" / "burst_tokens.csv").open(encoding="utf-8", newline="") as cache:
            assert len(list(csv.DictReader(cache))) == count
        return result.stdout

    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    source(first, 2)
    source(second, 3)
    run(first, 2)
    run(second, 3)  # same cache directory, different source
    assert "re-deriving" not in run(second, 3)

    stamp = tmp_path / "windows" / ".source.json"
    old_stamp = json.loads(stamp.read_text(encoding="utf-8"))
    old_stamp.pop("parser_version", None)
    stamp.write_text(json.dumps(old_stamp), encoding="utf-8")
    assert "re-deriving" in run(second, 3)
    assert "re-deriving" not in run(second, 3)

    (tmp_path / "windows" / "burst_tokens.csv").unlink()
    assert "re-deriving" in run(second, 3)  # recover a partially deleted cache
    assert "re-deriving" not in run(second, 3)

    source(second, 4)
    run(second, 4)  # same path, modified source
    second.unlink()
    assert "re-deriving" not in run(second, 4)  # offline cache replay remains supported


def run_with_cached_windows(
    tmp_path: Path, azure: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[1] / "experiments" / "exp013_prefix_aware_admission.py"
    sessions = tmp_path / "coding.jsonl"
    write_trace(
        [TraceRequest("code", 1, 0.0, PromptBreakdown(100, 0, 0, 30), 20, 0.0, "coding", 1)],
        sessions,
    )
    return subprocess.run(
        [sys.executable, str(script),
         "--azure", str(azure or tmp_path / "azure.csv"),
         "--session-trace", str(sessions),
         "--window-dir", str(tmp_path / "windows"),
         "--out-dir", str(tmp_path / "results")],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )


@pytest.mark.parametrize("bad_time", ["invalid", "1e999"])
def test_real_window_extraction_preserves_valid_token_rows(tmp_path: Path, bad_time: str) -> None:
    from experiments.exp012_real_arrival_replay import derive_windows
    from ass.workload.loaders import real_tokens_trace_from_csv

    source = tmp_path / "source.csv"
    source.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "120.00,200,9\n"
        "120.00,100.0,8.0\n"
        "120.25,300,1.5\n"
        "120.50,-3,7\n"
        "120.75,400,6\n"
        f"{bad_time},500,5\n"
        "invalid,600,4\n",
        encoding="utf-8",
    )
    window_dir = tmp_path / "windows"
    windows = derive_windows(source, window_dir)
    assert windows == {"burst": [0, 0, .25, .5, .75], "calm": [0, 0, .25, .5, .75]}
    direct = real_tokens_trace_from_csv(source, preamble_tokens=0)
    for name in windows:
        cached = real_tokens_trace_from_csv(window_dir / f"{name}_tokens.csv", preamble_tokens=0)
        assert cached == direct
    assert [(r.arrival_time, r.prompt.total, r.output_tokens) for r in direct] == [
        (0, 200, 9), (0, 100, 8), (.75, 400, 6),
    ]


def test_real_window_cli_preserves_integral_float_tokens(tmp_path: Path) -> None:
    source = tmp_path / "azure.csv"
    source.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "120.00,200.0,9.0\n"
        "120.25,100,8\n"
        "120.50,300,1.5\n"
        "1e999,500,5\n",
        encoding="utf-8",
    )
    result = run_with_cached_windows(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "results" / "exp013_summary.json").read_text("utf-8"))
    assert {row["requests"] for row in summary["rows"] if row["mode"] == "tokens"} == {2}
    assert {row["requests"] for row in summary["rows"] if row["mode"] == "sessions"} == {3}
