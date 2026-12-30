"""exp005：真实 trace 重放实验（M3 收尾）。

把 M2 采集、清洗后的真实 trace（traces/real/<type>.jsonl）合并重放进
ServingSim，计时参数用 analyze_real_trace.py 的标定结果
（traces/real/calibration.json），对比 LRU / TTL 扫描 / 带权 LRU / 配额。

TTL 档位按真实 think_time 中位数的分档生成（1/4×、1/2×、1×、2×、4×）。

用法::

    python experiments/exp005_real_trace_replay.py --out-dir /tmp/exp005
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any

from ass.cache.policies import LRUPolicy, QuotaPolicy, TTLPolicy, WeightedLRUPolicy
from ass.scheduler.serving import ServingConfig, ServingSim
from ass.viz.plots import plot_sweep
from ass.workload.schema import read_trace

TABLE_COLUMNS = (
    "policy",
    "hit_total",
    "hit_coding",
    "hit_search",
    "jct_total",
    "jct_coding",
    "jct_search",
    "jct_p95",
)


DEFAULT_RATES: dict[str, float] = {"prefill_tps": 5000.0, "decode_tps": 200.0}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON literal {name!r} is not allowed")


def _finite_float(text: str) -> float:
    value = float(text)  # e.g. "1e999" -> inf
    if not math.isfinite(value):
        raise ValueError(f"JSON number {text!r} overflows to a non-finite float")
    return value


def _object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _validated_rate(field: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"calibration field {field!r} must be a finite positive JSON number, "
            f"got {type(value).__name__}"
        )
    try:
        rate = float(value)  # huge int -> OverflowError
    except OverflowError:
        raise ValueError(f"calibration field {field!r}: integer too large for float") from None
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"calibration field {field!r} must be finite and > 0, got {value!r}")
    if not math.isfinite(1.0 / rate):
        raise ValueError(f"calibration field {field!r} is too small for finite token timing")
    return rate


def load_calibration(path: Path) -> tuple[dict, dict[str, float], dict[str, str]]:
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"calibration path must be a Path or str, got {type(path).__name__}")
    path = Path(path)
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return {}, dict(DEFAULT_RATES), {k: "default" for k in DEFAULT_RATES}
    # Refuse directories, FIFOs, and special files before reading.
    # This does not provide a filesystem race guarantee.
    if not stat.S_ISREG(mode):
        raise ValueError(f"calibration file {path} must be a regular file")
    text = path.read_text(encoding="utf-8")
    try:
        doc = json.loads(
            text,
            parse_constant=_reject_constant,  # NaN / Infinity / -Infinity
            parse_float=_finite_float,  # e.g. 1e999 anywhere in document
            object_pairs_hook=_object_no_duplicates,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"calibration file {path} is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"calibration file {path} must contain a JSON object at the top level")
    if "calibration" not in doc or not isinstance(doc["calibration"], dict):
        raise ValueError(f'calibration file {path} must contain a JSON object under "calibration"')
    raw = doc["calibration"]
    rates: dict[str, float] = {}
    sources: dict[str, str] = {}
    for field, default in DEFAULT_RATES.items():
        value = raw.get(field)
        if value is None:  # absent key or explicit null only
            rates[field] = default
            sources[field] = "default"
        else:
            rates[field] = _validated_rate(field, value)
            sources[field] = "fitted"
    return raw, rates, sources


def positive_ttl(value: str) -> float:
    try:
        ttl = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("TTL must be a finite positive number of seconds") from exc
    if not math.isfinite(ttl) or ttl <= 0:
        raise argparse.ArgumentTypeError("TTL must be a finite positive number of seconds")
    return ttl


def ttl_label(ttl: float) -> str:
    # Keep historical labels when the short rendering preserves the value.
    # Explicit small or close TTLs must not overwrite distinct collectors.
    short = f"{ttl:g}"
    return f"ttl-{short if float(short) == ttl else repr(ttl)}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay real traces under M3 policies")
    parser.add_argument("--trace-dir", type=str, default="traces/real")
    parser.add_argument("--calibration", type=str, default="traces/real/calibration.json")
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--decode-chunks", type=int, default=1,
                        help=">1 时启用 decode 分块增长与抢占语义（FR-13）")
    parser.add_argument("--evict-tps", type=float, default=None,
                        help="驱逐吞吐（token/s）；缺省为免费驱逐")
    parser.add_argument("--ttl", type=positive_ttl, action="append",
                        help="explicit TTL in seconds (repeatable); overrides median-derived sweep")
    parser.add_argument("--out-dir", type=str, default="experiments/results")
    return parser.parse_args(argv)


def load_trace(trace_dir: Path) -> list:
    requests = []
    for path in sorted(trace_dir.glob("*.jsonl")):
        requests.extend(read_trace(path))
    requests.sort(key=lambda request: request.arrival_time)
    return requests


def class_stats(summary: dict, agent_type: str) -> tuple[float | None, float | None]:
    bucket = summary["by_agent_type"].get(agent_type)
    if not bucket:
        return None, None
    return bucket["hit_rate"], bucket["jct_mean"]


def round_metric(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def display_metric(value: str | float | None) -> str:
    return "N/A" if value is None else str(value)


def table_row(label: str, summary: dict) -> dict:
    hit_coding, jct_coding = class_stats(summary, "coding")
    hit_search, jct_search = class_stats(summary, "search")
    return {
        "policy": label,
        "hit_total": round(summary["hit_rate"], 4),
        "hit_coding": round_metric(hit_coding, 4),
        "hit_search": round_metric(hit_search, 4),
        "jct_total": round(summary["jct_mean"], 3),
        "jct_coding": round_metric(jct_coding, 3),
        "jct_search": round_metric(jct_search, 3),
        "jct_p95": round(summary["jct_p95"], 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trace = load_trace(Path(args.trace_dir))
    if not trace:
        print(f"no traces found under {args.trace_dir}", file=sys.stderr)
        return 2

    try:
        calibration, effective_calibration, calibration_sources = load_calibration(Path(args.calibration))
    except (ValueError, OSError) as exc:
        print(f"invalid calibration: {exc}", file=sys.stderr)
        return 2
    defaults = [field for field, source in calibration_sources.items() if source == "default"]
    if defaults:
        values = ", ".join(f"{field}={effective_calibration[field]}" for field in defaults)
        print(f"warning: default calibration rates in effect: {values}", file=sys.stderr)
    serving_config = ServingConfig(
        cache_capacity_tokens=args.capacity,
        prefill_tps=effective_calibration["prefill_tps"],
        decode_tps=effective_calibration["decode_tps"],
        max_concurrent=args.max_concurrent,
        decode_chunks=args.decode_chunks,
        evict_tps=args.evict_tps,
    )

    thinks = [request.think_time for request in trace if request.turn_id > 1]
    thinks.sort()
    median_think = thinks[len(thinks) // 2] if thinks else 10.0
    try:
        valid_median = math.isfinite(median_think) and median_think >= 0
    except OverflowError:
        valid_median = False
    if not valid_median:
        print("median think time must be finite and non-negative", file=sys.stderr)
        return 2
    ttl_grid = sorted(set(args.ttl)) if args.ttl is not None else sorted({
        round(median_think * factor, 2) for factor in (0.25, 0.5, 1.0, 2.0, 4.0)
    })
    if any(not math.isfinite(ttl) or ttl <= 0 for ttl in ttl_grid):
        print("median-derived TTL sweep contains a nonpositive or nonfinite value; "
              "supply explicit finite positive --ttl seconds (repeatable)", file=sys.stderr)
        return 2
    print(
        f"trace: {len(trace)} requests, capacity={args.capacity}, "
        f"prefill_tps={serving_config.prefill_tps}, decode_tps={serving_config.decode_tps}, "
        f"median think={median_think:.1f}s, ttls={ttl_grid}"
    )

    def _run(policy):
        sim = ServingSim(serving_config, policy=policy)
        sim.submit_all(trace)
        sim.run()
        return sim.collector

    collectors = {"lru": _run(LRUPolicy())}
    for ttl in ttl_grid:
        collectors[ttl_label(ttl)] = _run(TTLPolicy(ttl=ttl))
    collectors["wlru-w4"] = _run(
        WeightedLRUPolicy(agent_weights={"coding": 4.0, "search": 1.0})
    )
    collectors["quota-0.5"] = _run(
        QuotaPolicy(
            quotas={"coding": args.capacity // 2, "search": args.capacity // 2}
        )
    )

    rows = [table_row(label, collector.summary()) for label, collector in collectors.items()]
    widths = [
        max(len(display_metric(row[column])) for row in rows + [dict(zip(TABLE_COLUMNS, TABLE_COLUMNS))])
        for column in TABLE_COLUMNS
    ]
    header = "  ".join(column.ljust(width) for column, width in zip(TABLE_COLUMNS, widths))
    print(header)
    for row in rows:
        print("  ".join(display_metric(row[column]).ljust(width) for column, width in zip(TABLE_COLUMNS, widths)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "exp005_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "exp005_summary.json").write_text(
        json.dumps(
            {
                "capacity": args.capacity,
                "calibration": calibration,
                **({
                    "effective_calibration": effective_calibration,
                    "calibration_sources": calibration_sources,
                } if defaults else {}),
                "median_think": median_think,
                **({"ttl_grid": ttl_grid} if args.ttl is not None else {}),
                "results": {row["policy"]: row for row in rows},
            },
            indent=2, ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ttl_labels = [ttl_label(ttl) for ttl in ttl_grid]
    lru_row = rows[0]
    hit_series = {
        "hit_total": [collectors[label].summary()["hit_rate"] for label in ttl_labels],
    }
    for agent in ("coding", "search"):
        values = [class_stats(collectors[label].summary(), agent)[0] for label in ttl_labels]
        if any(value is not None for value in values):
            # Missing observations are gaps, not measured zeroes.
            hit_series[f"hit_{agent}"] = [math.nan if value is None else value for value in values]
    hit_series["lru total"] = [lru_row["hit_total"]] * len(ttl_labels)
    plot_sweep(
        "ttl (s)",
        ttl_grid,
        hit_series,
        out_dir / "exp005_real_ttl_sweep_hit_rate.png",
        title="real-trace replay: hit rate vs TTL",
        ylabel="hit rate",
    )
    plot_sweep(
        "ttl (s)",
        ttl_grid,
        {
            "jct_total": [collectors[label].summary()["jct_mean"] for label in ttl_labels],
            "lru total": [lru_row["jct_total"]] * len(ttl_labels),
        },
        out_dir / "exp005_real_ttl_sweep_jct.png",
        title="real-trace replay: mean JCT vs TTL",
        ylabel="JCT (s)",
    )
    print(f"outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
