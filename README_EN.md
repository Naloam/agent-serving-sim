# agent-serving-sim

[![CI](https://github.com/Naloam/agent-serving-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/Naloam/agent-serving-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

A discrete-event simulator for LLM agent serving workloads: feed in agent session traces (synthetic or real), simulate KV cache, scheduling and eviction policies on a CPU, and get JCT, prefix hit-rate, and cache-occupancy timelines out.

The starting point is how agent traffic differs from chat: long multi-turn sessions, long idle gaps between turns (the agent is "thinking" or running tools), highly repetitive system prompts and tool definitions, monotonically growing histories, and multi-agent co-tenancy competing for cache — assumptions that today's serving schedulers were not designed for. The simulator reproduces this structure in pure Python on a CPU (radix-tree prefix cache, pluggable eviction, vLLM-style preemption, eviction cost); 100k requests simulate end to end in about 19 seconds. 中文文档：[README.md](./README.md).

## Quick start

### Try it in one command (CPU only)

From a fresh checkout with **Python 3.13+**, no package installation, GPU,
model, API key, trace download, or plotting dependencies are needed:

```bash
git clone https://github.com/Naloam/agent-serving-sim.git
cd agent-serving-sim
python -B -m ass.quickstart
```

The demo generates 96 synthetic requests (24 sessions, 4 turns, seed 42)
and replays the **same** arrivals with LRU, TTL 5s and TTL 20s using
a 20,000-token cache and a four-chunk decode model. Example output:

```text
Policy      Done  Hit rate  Mean JCT(s)  P95 JCT(s)  Peak tokens  Expired tokens
LRU           96    78.25%        1.908       3.398        19982               0
TTL 5s        96    59.14%        2.011       3.398        19971          127047
TTL 20s       96    75.83%        1.921       3.398        19982           30682
```

Hit rate is the fraction of prompt tokens reused. JCT is simulated time
under the configured analytical model, not measured GPU latency. Expired
tokens count cumulative expiry, not peak occupancy. This small illustrative
workload is not a benchmark or evidence that one policy wins generally.

Explore the [notebook](examples/quickstart.ipynb) for plots, or [replay the bundled
real trace](#reproduce-the-bundled-trace-replay-on-cpu) next.

### Development setup

```bash
python -m venv .venv            # venv lives in the project root
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Unix
pip install -e ".[dev]"         # core package has zero third-party dependencies; dev = pytest
python -m pytest                # full test suite
```

## Running experiments

Figures and CSV/JSON summaries land in `experiments/results/`. Install `pip install -e ".[dev,viz]"` for plotting (numpy / pandas / matplotlib).

```bash
python experiments/exp001_lru_vs_ttl.py --seed 42                # LRU vs TTL baseline
python experiments/exp002_ttl_sweep_heterogeneous.py --seed 42   # TTL sweep on mixed fast/slow agents
python experiments/exp003_priority_eviction.py --seed 42         # weighted-LRU priority sweep (SLO tail trade-offs)
python experiments/exp004_multi_agent_quota.py --seed 42         # per-agent-type cache quotas
python experiments/exp005_real_trace_replay.py                   # replay the bundled real trace
python experiments/exp006_preemption_and_eviction_cost.py        # preemption + when eviction cost flips TTL vs LRU
python experiments/exp007_belady_upper_bound.py --seed 42        # Belady bound: how far LRU is from optimal
python experiments/exp008_predictive_policy.py --seed 42         # online predictive eviction closing that gap
python experiments/exp009_workflow_transition.py --seed 42       # workflow transition-aware eviction
python experiments/exp010_burstiness_flip.py --seed 42           # bursts migrate the bottleneck to queueing
python experiments/exp011_admission_x_eviction.py --seed 42      # admission x eviction factorial under bursts
python experiments/exp012_real_arrival_replay.py --seed 42       # replay under real Azure arrival processes
python experiments/exp013_prefix_aware_admission.py --seed 42    # prefix-aware (session-chain) admission
```

Library usage:

```python
from ass.cache.policies import TTLPolicy
from ass.scheduler.serving import ServingConfig, ServingSim
from ass.workload.synthetic import SyntheticConfig, generate_trace

trace = generate_trace(SyntheticConfig(num_sessions=300), seed=42)
sim = ServingSim(ServingConfig(cache_capacity_tokens=100_000), policy=TTLPolicy(ttl=20))
sim.submit_all(trace)
sim.run()
print(sim.collector.summary())
```

To add your own eviction policy: subclass `ass.cache.policies.EvictionPolicy`, decorate it with `register_policy`, and instantiate via `create_policy(name, **kwargs)` — no kernel changes needed.

## Real traces

The repo bundles 1,361 requests / 218 sessions of real agent traffic (coding + search agents, two collection rounds, collected against Ollama/qwen2.5-coder), with a workload characterization report and timing calibration under `traces/real/`. The collection pipeline is open and works against any OpenAI-compatible backend:

```bash
python experiments/collect_real_trace.py    # probe + two agent drivers -> raw JSONL
python experiments/analyze_real_trace.py    # clean into traces + characterize + calibrate
```

### Reproduce the bundled trace replay on CPU

From the repository root (Python 3.13+):

```bash
python -m pip install -e ".[dev,viz]"
python experiments/exp005_real_trace_replay.py --out-dir ./replay-results
```

This experiment reads the cleaned coding/search traces directly under `traces/real/` (currently 1,021 requests) and `calibration.json`, not the stream subdirectory. No new collection, API key, model, Azure data, or random seed is needed. It writes `exp005_summary.csv`, `exp005_summary.json`, and two TTL sweep PNGs. JCT is **simulated time** using calibrated parameters, not measured GPU latency. CI exercises this command end to end. For custom traces missing an agent class, its metrics are null in JSON, blank in CSV, and omitted from the plot when the whole series is missing. If the calibration file or a rate is absent, or a rate is null, the default rate is explicitly reported on stderr and in JSON (effective_calibration, calibration_sources). Other invalid calibration inputs fail before writing reports.

If the median think time of a custom trace is zero or too small for the historical two-decimal TTL grid, the script reports an actionable error instead of inventing a TTL. Supply repeatable explicit positive finite seconds, e.g. `--ttl 0.001 --ttl 0.01 --ttl 1`; the JSON records the explicit `ttl_grid`. The bundled trace default sweep remains unchanged.

For replaying **real arrival processes**, `exp012` consumes the public Azure LLM inference trace (one week of a production coding-copilot service, 16.8M requests). Download the two CSVs from the [AzurePublicDataset release](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024) into `traces/real/external/` (git-ignored), then run:

```bash
python experiments/exp012_real_arrival_replay.py --seed 42
```

It deterministically extracts a burst window and a calm window from the weekly per-minute rate profile, composes them with the bundled real session structure, and re-checks the burstiness findings (bottleneck migration, admission as the first lever) on real arrivals. `ass.workload.loaders` also ships generic loaders (`arrival_times_from_csv`, `arrivals_to_trace`, `real_tokens_trace_from_csv`) for BurstGPT-style datasets with the same three-column layout.

When the source CSV is available, replay checks the window cache against the source path, size, and timestamps. Use a separate `--window-dir` to keep windows from multiple datasets. Token replay rebuilds a missing `burst_tokens.csv` when the source CSV is available. The bundled windows still work without the source CSV.

## License

MIT
