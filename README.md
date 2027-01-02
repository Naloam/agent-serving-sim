# agent-serving-sim

[![CI](https://github.com/Naloam/agent-serving-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/Naloam/agent-serving-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Agent 负载推理服务模拟器：输入 LLM agent 会话 trace，模拟 KV cache、调度与淘汰策略，输出 JCT / 缓存命中率 / 显存占用，用于研究 agent 负载下的推理服务优化。

Agent 负载与传统 chat 负载的差异是本项目的出发点：多轮长会话、轮间长空闲（agent 在"思考"或执行工具）、system prompt 与工具定义高度重复、会话历史逐轮增长、多 agent 并发互相挤占 cache——现有推理服务的调度策略并非为此设计。模拟器在 CPU 上以纯 Python 复现这些结构（radix tree 前缀缓存、可插拔驱逐、vLLM 式抢占、驱逐成本），10 万请求端到端约 19 秒。English docs: [README_EN.md](./README_EN.md)。

## 快速开始

### 一条命令体验（纯 CPU）

克隆仓库后，使用 **Python 3.13+** 即可运行；无需安装第三方包、GPU、模型、API
密钥、额外 trace 数据或绘图依赖：

```bash
git clone https://github.com/Naloam/agent-serving-sim.git
cd agent-serving-sim
python -B -m ass.quickstart
```

对同一份 96 请求的合成 trace（24 会话 × 4 轮，seed=42），使用 20,000 token
缓存、4 段 decode，比较 LRU、TTL 5s、TTL 20s：

```text
Policy      Done  Hit rate  Mean JCT(s)  P95 JCT(s)  Peak tokens  Expired tokens
LRU           96    78.25%        1.908       3.398        19982               0
TTL 5s        96    59.14%        2.011       3.398        19971          127047
TTL 20s       96    75.83%        1.921       3.398        19982           30682
```

命中率为复用的 prompt token 占比；JCT 是解析模型给出的模拟时间，不是 GPU 实测延迟；
Expired tokens 为累计过期 token 数，并非峰值缓存占用。此小型示例不是通用性能基准，
不代表某策略总是更优。下一步可打开 [Notebook](examples/quickstart.ipynb) 绘制图表，
或运行后文的内置真实 trace 复现。

### 开发环境

```bash
python -m venv .venv            # venv 落在项目根
.venv\Scripts\activate          # Windows；Unix 用 source .venv/bin/activate
pip install -e ".[dev]"         # 主包零第三方依赖；dev = pytest
python -m pytest                # 全量单测
```

## 运行实验

需要可视化则安装 `pip install -e ".[dev,viz]"`（numpy / pandas / matplotlib）。产出（汇总表 CSV/JSON、CDF、扫描曲线、显存时间线）写入 `experiments/results/`。

```bash
python experiments/exp001_lru_vs_ttl.py --seed 42                # LRU vs TTL 基线
python experiments/exp002_ttl_sweep_heterogeneous.py --seed 42   # 异构负载 TTL 扫描
python experiments/exp003_priority_eviction.py --seed 42         # 带权 LRU 优先级扫描
python experiments/exp004_multi_agent_quota.py --seed 42         # 多 agent 配额
python experiments/exp005_real_trace_replay.py                   # 真实 trace 重放
python experiments/exp006_preemption_and_eviction_cost.py        # 抢占与驱逐成本
python experiments/exp007_belady_upper_bound.py --seed 42        # Belady 理论上限
python experiments/exp008_predictive_policy.py --seed 42         # 预测型在线驱逐
python experiments/exp009_workflow_transition.py --seed 42       # 工作流转移预测驱逐
python experiments/exp010_burstiness_flip.py --seed 42           # 突发负载下的瓶颈迁移
python experiments/exp011_admission_x_eviction.py --seed 42      # 准入 × 驱逐因子实验
python experiments/exp012_real_arrival_replay.py --seed 42       # 真实到达过程回放（Azure）
python experiments/exp013_prefix_aware_admission.py --seed 42    # 前缀感知准入（续链优先）
```

库方式使用：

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

自定义驱逐策略：继承 `ass.cache.policies.EvictionPolicy` 并用 `register_policy` 装饰，`create_policy(name, **kwargs)` 实例化，不需要改动内核。

## 真实 trace

仓库附带 1361 个请求 / 218 个会话的真实 agent trace（coding + search 两类、两轮采集，基于 Ollama/qwen2.5-coder 采集），含负载刻画报告与计时标定（`traces/real/`）。采集管线开放：任何 OpenAI 兼容后端都可复用。

```bash
python experiments/collect_real_trace.py    # 探针 + 两类 agent 驱动 → 原始 JSONL
python experiments/analyze_real_trace.py    # 清洗入库 + 负载刻画 + 计时标定
```

### 无需 GPU 的内置 trace 复现

从仓库根目录运行（Python 3.13+）：

```bash
python -m pip install -e ".[dev,viz]"
python experiments/exp005_real_trace_replay.py --out-dir ./replay-results
```

该实验直接读取 `traces/real/` 根目录中已清洗的 coding/search trace（当前共 1,021 个请求）及 `calibration.json`，不读取 stream 子目录，不需要重新采集、API 密钥、模型或 Azure 数据。没有随机种子参数。输出 `exp005_summary.csv`、`exp005_summary.json` 和两张 TTL 扫描 PNG；JCT 是按标定参数计算的**模拟时间**，而非 GPU 实测延迟。CI 覆盖此命令的端到端回归。若自定义 trace 未包含某个 agent 类别，该类指标在 JSON 中为 null、CSV 中为空，图中不绘制整条缺失类别曲线。若标定文件缺失、某项速率缺失或为 null，使用默认速率并在 stderr 和 JSON（effective_calibration、calibration_sources）注明；其他无效标定输入会报错，不覆盖已有报告。

当自定义 trace 的轮间等待中位数为 0 或太小导致原有两位小数 TTL 档位为 0 时，脚本会明确报错而不伪造 TTL；可重复传入 `--ttl 0.001 --ttl 0.01 --ttl 1` 指定正的有限秒数，显式扫描值保存在 JSON 的 `ttl_grid` 字段。默认内置 trace 的扫描及历史输出不变。

回放**真实到达过程**：`exp012` 消费 Azure 公开的 LLM 推理 trace（生产编码助手服务一周 1680 万请求），从 [AzurePublicDataset release](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024) 下载两个 CSV 放到 `traces/real/external/`（已 gitignore），然后：

```bash
python experiments/exp012_real_arrival_replay.py --seed 42
```

脚本从全周每分钟速率分布确定性抽取 burst / calm 两个连续窗口，与内置真实会话结构组合，在真实到达过程上复核突发负载三结论（瓶颈迁移、准入第一杠杆）。`ass.workload.loaders` 另有同三列格式的通用加载器（`arrival_times_from_csv` / `arrivals_to_trace` / `real_tokens_trace_from_csv`），可直接消费 BurstGPT 等数据集。

当原始 CSV 可用时，脚本会根据文件路径、大小和修改时间判断窗口缓存是否仍适用；换数据请用新的 `--window-dir` 保留旧窗口。需要 token 回放且原始 CSV 可用时，若 `burst_tokens.csv` 缺失会重新提取窗口。没有原始 CSV 时仍可使用随仓库附带的窗口。

## License

MIT
