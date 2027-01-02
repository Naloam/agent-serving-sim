"""Run a small synthetic CPU-only policy comparison with no optional dependencies."""

from __future__ import annotations

import argparse

from ass.cache.policies import LRUPolicy, TTLPolicy
from ass.scheduler.serving import ServingConfig, ServingSim
from ass.workload.synthetic import SyntheticConfig, generate_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    # Each policy sees the exact same offline arrivals, prompt tokens, and
    # service configuration. Nothing is collected from a model or the host.
    workload = SyntheticConfig(num_sessions=24, turns_per_session=4)
    seed = 42
    trace = generate_trace(workload, seed=seed)
    config = ServingConfig(cache_capacity_tokens=20_000, decode_chunks=4)
    policies = [
        ("LRU", LRUPolicy()),
        ("TTL 5s", TTLPolicy(ttl=5)),
        ("TTL 20s", TTLPolicy(ttl=20)),
    ]

    print(
        f"Synthetic trace: seed={seed}, {workload.num_sessions} sessions x "
        f"{workload.turns_per_session} turns = {len(trace)} requests"
    )
    print(
        f"Cache: {config.cache_capacity_tokens} tokens; decode chunks: {config.decode_chunks}; "
        f"prefill/decode: {config.prefill_tps:g}/{config.decode_tps:g} tokens/s; "
        f"max concurrent: {config.max_concurrent}"
    )
    print("All policies replay the same trace. JCT is simulated time, not measured GPU latency.")
    print(
        f"{'Policy':<10} {'Done':>5} {'Hit rate':>9} {'Mean JCT(s)':>12} "
        f"{'P95 JCT(s)':>11} {'Peak tokens':>12} {'Expired tokens':>15}"
    )
    for label, policy in policies:
        sim = ServingSim(config, policy=policy)
        sim.submit_all(trace)
        sim.run()
        summary = sim.collector.summary()
        print(
            f"{label:<10} {summary['completed']:>5d} "
            f"{summary['hit_rate']:>9.2%} {summary['jct_mean']:>12.3f} "
            f"{summary['jct_p95']:>11.3f} {summary['cache_peak_tokens']:>12d} "
            f"{summary['ttl_expired_tokens']:>15d}"
        )
    print("Illustrative workload only; change the workload and policies for your own study.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
