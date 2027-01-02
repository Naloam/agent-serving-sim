"""The copy-paste quickstart must work without optional packages or artifacts."""

import os
from pathlib import Path
import subprocess
import sys



ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_runs_without_site_packages_and_is_repeatable(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    args = [sys.executable, "-S", "-B", "-m", "ass.quickstart"]

    def run():
        return subprocess.run(args, cwd=tmp_path, env=env, text=True,
                              capture_output=True, check=True, timeout=20)

    first = run()
    second = run()
    assert first.stderr == second.stderr == ""
    assert first.stdout == second.stdout
    assert "96 requests" in first.stdout
    assert "not measured GPU latency" in first.stdout
    assert not list(tmp_path.iterdir())

    # The CLI should simulate the actual workload, not print example numbers.
    rows = [line.split() for line in first.stdout.splitlines()
            if line.startswith(("LRU ", "TTL "))]
    assert len(rows) == 3
    for row, label in zip(rows, [["LRU"], ["TTL", "5s"], ["TTL", "20s"]]):
        assert row[:len(label)] == label
        completed, hit, jct, p95, peak, expired = row[len(label):]
        assert int(completed) == 96
        assert 0 <= float(hit.removesuffix("%")) <= 100
        assert float(jct) > 0 and float(p95) > 0
        assert 0 < int(peak) <= 20_000
        assert int(expired) >= 0

    # Replay the same workload independently and compare the printed summary.
    from ass.cache.policies import LRUPolicy, TTLPolicy
    from ass.scheduler.serving import ServingConfig, ServingSim
    from ass.workload.synthetic import SyntheticConfig, generate_trace

    trace = generate_trace(SyntheticConfig(num_sessions=24, turns_per_session=4), seed=42)
    for row, policy, n in zip(rows, [LRUPolicy(), TTLPolicy(5), TTLPolicy(20)], [1, 2, 2]):
        sim = ServingSim(ServingConfig(cache_capacity_tokens=20_000, decode_chunks=4), policy=policy)
        sim.submit_all(trace)
        sim.run()
        summary = sim.collector.summary()
        assert row[n:] == [
            str(summary["completed"]), f"{summary['hit_rate']:.2%}",
            f"{summary['jct_mean']:.3f}", f"{summary['jct_p95']:.3f}",
            str(summary["cache_peak_tokens"]), str(summary["ttl_expired_tokens"]),
        ]
    # The example demonstrates a real expiry tradeoff.
    assert float(rows[0][2].removesuffix("%")) > float(rows[1][3].removesuffix("%"))


def test_quickstart_help_and_invalid_arg_do_not_run(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    args = [sys.executable, "-S", "-B", "-m", "ass.quickstart"]
    help_result = subprocess.run([*args, "--help"], cwd=tmp_path, env=env,
                                 capture_output=True, text=True, timeout=20)
    assert help_result.returncode == 0 and "usage:" in help_result.stdout
    assert "96 requests" not in help_result.stdout
    bad = subprocess.run([*args, "--unknown"], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=20)
    assert bad.returncode == 2 and not bad.stdout
    assert not list(tmp_path.iterdir())
