# Historical benchmark results — Acer Swift SF314-512

The CSV files contain individual request measurements, prompts, and model
answers. The JSON files contain aggregate metrics and run settings. These are
historical results from one machine and are included as examples, not as
performance guarantees or universal baselines.

## Machine specifications

| Component | Specification |
|---|---|
| Laptop | Acer Swift SF314-512 |
| Processor | 12th Gen Intel Core i5-1240P |
| Installed memory | 16 GB (Windows reports about 15.7 GiB usable) |
| Graphics | Intel Iris Xe Graphics |
| Operating system | Windows 11 Home |

These are system-reported specifications. They do not confirm whether the
benchmark's llama.cpp server used GPU acceleration; the historical benchmark
did not record that.

| Files | Run |
|---|---|
| `baseline.csv` | Earlier baseline using the original prompt suite and CSV schema. It predates the current benchmark summaries. |
| `short_c1.csv`, `short_c1.summary.json` | Short suite, concurrency 1, initial run. |
| `short_c2.csv`, `short_c2.summary.json` | Short suite, concurrency 2, initial run. |
| `short_c1_repeat.csv`, `short_c1_repeat.summary.json` | Short suite, concurrency 1, repeat run. |
| `short_c2_repeat.csv`, `short_c2_repeat.summary.json` | Short suite, concurrency 2, repeat run. |
| `long_c1.csv`, `long_c1.summary.json` | Long suite, concurrency 1. |
| `long_c2.csv`, `long_c2.summary.json` | Long suite, concurrency 2. |

## Recorded observations

| Suite | Concurrency 1 wall time | Concurrency 2 wall time | Median response latency, C1 -> C2 | Exact JSON checks, C1 -> C2 |
|---|---:|---:|---:|---:|
| Short, initial | 36.16 s | 30.12 s | 1.79 -> 2.94 s | 20/20 -> 20/20 |
| Short, repeat | 35.41 s | 30.46 s | 1.77 -> 3.09 s | 20/20 -> 20/20 |
| Long | 60.38 s | 51.27 s | 2.98 -> 5.11 s | 4/20 -> 5/20 |

Concurrency 2 completed more requests per second in these runs, while the
median latency for an individual response increased. Long-suite JSON failures
were mostly caused by Markdown code fences around otherwise usable JSON.
Structured-output enforcement was not enabled for these historical runs.

System memory, swap, and latency are machine- and workload-dependent. Process
IDs from the original machine are intentionally omitted from the checked-in
results.
