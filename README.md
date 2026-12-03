# llama-serve-bench

A small local LLM serving and benchmarking project. A FastAPI endpoint proxies
OpenAI-compatible chat requests to `llama.cpp`; a benchmark client measures
stream latency, throughput, strict JSON output checks, and optional memory use.

## What you need

- Windows 10/11 and Python 3.10 or later.
- A `llama-server` build from [llama.cpp](https://github.com/ggml-org/llama.cpp)
  that supports the GGUF model you intend to run.
- Enough memory for that model. Keep the model, quantization, server arguments,
  and machine power mode unchanged when comparing runs.

The default model is `ggml-org/Qwen3.5-0.8B-GGUF`. The recorded results are from
one machine and do not establish whether GPU acceleration was used. Your
hardware, backend, model, and llama.cpp version will affect the measurements.

## 1. Start llama.cpp

Open PowerShell and start the model server. This example uses the project's
default model and upstream port:

```powershell
llama-server -hf ggml-org/Qwen3.5-0.8B-GGUF --host 127.0.0.1 --port 9931
```

If you use a different model or server configuration, keep it the same for all
the runs you compare. Check the `llama-server --help` output for the options
supported by your build. In another PowerShell window, check that the server is
ready:

```powershell
curl.exe http://127.0.0.1:9931/health
```

The app defaults to `http://127.0.0.1:9931` and the model above. To override
either, set the environment variable in the PowerShell window where you will
start the app:

```powershell
$env:LLAMA_BASE_URL = "http://127.0.0.1:9931"
$env:LLAMA_MODEL = "ggml-org/Qwen3.5-0.8B-GGUF"
```

If your upstream server requires an API key, set `$env:LLAMA_API_KEY` in that
window. Do not put a real key in this repository or in benchmark output.

## 2. Install the project

Open PowerShell at the repository root. If needed, change to your local clone
directory first (replace the example path with your own):

```powershell
Set-Location 'C:\path\to\llama-serve-bench'
```

Create a virtual environment and install the dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If your Python launcher uses a different installed version, select that version
instead, provided it is Python 3.10 or later.

## 3. Start the API proxy

In the same window where you set any `LLAMA_*` variables, run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Leave this window running. The benchmark and sample client use
`http://127.0.0.1:8000/chat`. The interactive API documentation is available at
<http://127.0.0.1:8000/docs>.

## 4. Check the streaming client

In another PowerShell window, from the repository directory, send one sample
request:

```powershell
.\.venv\Scripts\python.exe client.py
```

Confirm that the assistant response streams to the console before starting the
benchmark.

## 5. Reproduce the short and long comparisons

Run each command from the repository directory after the API and model servers
are ready. Let each run finish before starting the next one. The commands use
the same settings as the recorded comparison: four measured repetitions,
one unmeasured warm-up pass, seed 42, prompt caching disabled, and a 128-token
generation limit.

```powershell
.\.venv\Scripts\python.exe benchmark.py --suite short --concurrency 1 --repetitions 4 --warmup-rounds 1 --seed 42 --no-cache-prompt --max-tokens 128 --output results/short_c1.csv
.\.venv\Scripts\python.exe benchmark.py --suite short --concurrency 2 --repetitions 4 --warmup-rounds 1 --seed 42 --no-cache-prompt --max-tokens 128 --output results/short_c2.csv

.\.venv\Scripts\python.exe benchmark.py --suite long --concurrency 1 --repetitions 4 --warmup-rounds 1 --seed 42 --no-cache-prompt --max-tokens 128 --output results/long_c1.csv
.\.venv\Scripts\python.exe benchmark.py --suite long --concurrency 2 --repetitions 4 --warmup-rounds 1 --seed 42 --no-cache-prompt --max-tokens 128 --output results/long_c2.csv
```

Each short or long suite has five extraction prompts. Four repetitions produce
20 measured requests per run; the warm-up adds five requests that are excluded
from the reported measurements. Concurrency 1 runs one client request at a
time; concurrency 2 allows up to two client requests in flight. Client-side
overlap does not prove that the model server generated both responses
simultaneously.

Each command writes a CSV with per-request data and a matching
`*.summary.json` file with aggregate measurements. To monitor the model
server's resident memory as well, pass its process ID with `--pid`. For example:

```powershell
$modelPid = (Get-Process -Name llama-server | Select-Object -First 1 -ExpandProperty Id)
.\.venv\Scripts\python.exe benchmark.py --suite short --concurrency 1 --repetitions 4 --warmup-rounds 1 --seed 42 --no-cache-prompt --max-tokens 128 --pid $modelPid --output results/short_c1.csv
```

The optional PID affects memory measurements only. If multiple
`llama-server` processes are running, select the PID for the server handling
these requests. System memory and swap are sampled even when `--pid` is omitted.
When `--pid` is used, that PID is written into the result files; clear it before
publishing those generated files if you do not want to include machine-specific
process information.

To check repeatability, run the short concurrency-1 and concurrency-2 cases
again with different output names, such as `short_c1_repeat.csv` and
`short_c2_repeat.csv`. Avoid running other heavy workloads during comparisons.
The benchmark timeout is per HTTP operation, not a total run deadline.

## 6. Understand the checked-in results

The included result files are historical observations, not performance
guarantees. In the recorded runs, concurrency 2 improved aggregate throughput
but increased median per-request latency. Longer prompts also exposed a strict
JSON formatting problem: most responses were wrapped in Markdown code fences
and failed the raw-JSON check. See [results/README.md](results/README.md) for
which files belong to each run and the summarized figures.

The benchmark counts exact JSON matches only for prompts with an expected JSON
object. An otherwise successful stream may still fail this quality check. Read
both `successful_streams` and `json_checks_passed` when interpreting a run.

## Benchmark options

Run `.\.venv\Scripts\python.exe benchmark.py --help` for all options. Common
options include:

- `--suite original|short|long`: select the prompt set.
- `--concurrency 1|2|4`: set the maximum client worker count.
- `--repetitions N`: measured repetitions of each prompt.
- `--warmup-rounds N`: unmeasured complete passes before measurement.
- `--cache-prompt` / `--no-cache-prompt`: control prompt caching.
- `--pid PID`: sample the llama.cpp process RSS.
- `--output PATH`: choose the CSV output path; the summary is written beside it.

## Repository contents

- `app.py` — FastAPI streaming/non-streaming proxy to llama.cpp.
- `client.py` — small streaming client for a single manual request.
- `benchmark.py` — benchmark runner and JSON quality checks.
- `results/` — CSV request records and JSON summaries from earlier runs.
- `requirements.txt` — Python dependencies.

The code is licensed under the MIT License. Model files and llama.cpp are
separate projects with their own licenses; this repository does not include
model weights.
