# memory-bench

Open benchmarks for [LeapMemory](https://leapmemory.com). One harness family, reproducible runs, raw per-probe outputs published.

| Benchmark | What it measures | LM result | Status |
|---|---|---|---|
| [token-bench](token-bench/) | Token cost of recall vs pasted full history, accuracy-gated | 78-92% median token reduction, recall 30/30 | Published |
| [LoCoMo](locomo/) | Long-conversation QA accuracy: single-hop, multi-hop, temporal, adversarial | - | In progress |
| LongMemEval | Long-session memory QA | - | Planned |

Each benchmark folder documents its models, judge, run count, and exact reproduction steps. License: MIT.
