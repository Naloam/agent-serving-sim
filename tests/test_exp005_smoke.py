"""Run the documented CPU-only replay against the bundled cleaned traces."""

import csv
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from ass.workload.schema import PromptBreakdown, TraceRequest, write_trace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "exp005_real_trace_replay.py"


def test_exp005_bundled_replay_cli(tmp_path: Path) -> None:
    out = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--out-dir", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    payload = json.loads((out / "exp005_summary.json").read_text(encoding="utf-8"))
    assert payload["capacity"] == 200_000
    calibration = json.loads((ROOT / "traces/real/calibration.json").read_text(encoding="utf-8"))
    assert payload["calibration"] == calibration["calibration"]
    assert math.isfinite(payload["median_think"]) and payload["median_think"] > 0

    rows = payload["results"]
    ttls = sorted({round(payload["median_think"] * factor, 2) for factor in (0.25, 0.5, 1, 2, 4)})
    assert set(rows) == {"lru", "wlru-w4", "quota-0.5", *(f"ttl-{ttl:g}" for ttl in ttls)}
    for policy, row in rows.items():
        assert row["policy"] == policy
        for column in ("hit_total", "hit_coding", "hit_search"):
            assert math.isfinite(row[column]) and 0 <= row[column] <= 1
        for column in ("jct_total", "jct_coding", "jct_search", "jct_p95"):
            assert math.isfinite(row[column]) and row[column] > 0

    with (out / "exp005_summary.csv").open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert csv_rows == [{key: str(value) for key, value in row.items()} for row in rows.values()]
    for name in ("hit_rate", "jct"):
        contents = (out / f"exp005_real_ttl_sweep_{name}.png").read_bytes()
        assert contents[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        width, height = struct.unpack(">II", contents[16:24])
        assert width > 0 and height > 0


def test_exp005_empty_trace_reports_error(tmp_path: Path) -> None:
    out = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--trace-dir", str(tmp_path), "--out-dir", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 2
    assert "no traces found" in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("agent, absent", [("coding", "search"), ("search", "coding")])
def test_exp005_single_class_reports_missing_metrics(tmp_path: Path, agent: str, absent: str) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    write_trace(
        [
            TraceRequest("session", 1, 0.0, PromptBreakdown(10, 0, 0, 20), 8, 0.0, agent, 1),
            TraceRequest("session", 2, 1.0, PromptBreakdown(10, 0, 20, 10), 8, 1.0, agent, 1),
        ],
        traces / "trace.jsonl",
    )
    out = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--trace-dir", str(traces), "--out-dir", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads((out / "exp005_summary.json").read_text(encoding="utf-8"))
    for row in payload["results"].values():
        assert row[f"hit_{absent}"] is None
        assert row[f"jct_{absent}"] is None
        assert 0 <= row[f"hit_{agent}"] <= 1
        assert row[f"jct_{agent}"] > 0
    with (out / "exp005_summary.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            assert row[f"hit_{absent}"] == ""
            assert row[f"jct_{absent}"] == ""
    assert (out / "exp005_real_ttl_sweep_hit_rate.png").stat().st_size > 0
