import argparse
import csv
import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil


# The optional expected_json field enables exact JSON checks.
# Open-ended tasks are left for human review.
PROMPTS = [
    {
        "id": "ivr_explanation",
        "prompt": "Explain an IVR voice bot in exactly three sentences.",
    },
    {
        "id": "intent_balance",
        "prompt": (
            'Classify: "How much money is in my account?" '
            'Return only JSON with key "intent". '
            "Allowed values: balance_inquiry, card_block, transfer."
        ),
        "expected_json": {"intent": "balance_inquiry"},
    },
    {
        "id": "intent_card",
        "prompt": (
            'Classify: "I lost my debit card. Please block it." '
            'Return only JSON with key "intent". '
            "Allowed values: balance_inquiry, card_block, transfer."
        ),
        "expected_json": {"intent": "card_block"},
    },
    {
        "id": "extract_amount_date",
        "prompt": (
            'Extract from: "Transfer 2500 rupees on 2026-11-05." '
            "Return only JSON with numeric amount and string date. "
            "Use keys amount and date."
        ),
        "expected_json": {"amount": 2500, "date": "2026-11-05"},
    },
    {
        "id": "extract_payment",
        "prompt": (
            'Extract from: "Pay 850 rupees on 2026-12-10." '
            "Return only JSON with numeric amount and string date. "
            "Use keys amount and date."
        ),
        "expected_json": {"amount": 850, "date": "2026-12-10"},
    },
    {
        "id": "support_summary",
        "prompt": (
            "Summarize this fictional conversation in two sentences: "
            "Customer: My debit card transaction failed yesterday. "
            "Agent: Was your account debited? "
            "Customer: Yes, 500 rupees. "
            "Agent: I have opened a dispute and will send a reference number."
        ),
    },
    {
        "id": "small_json",
        "prompt": (
            "Return only a JSON object with exactly these values: "
            'channel is "ivr", language is "en", and authenticated is false.'
        ),
        "expected_json": {
            "channel": "ivr",
            "language": "en",
            "authenticated": False,
        },
    },
    {
        "id": "clarification",
        "prompt": (
            'A fictional banking customer says: "It is not working." '
            "Write one short clarification question. "
            "Do not assume what the problem is."
        ),
    },
    {
        "id": "rewrite_message",
        "prompt": (
            "Rewrite this message in plain English, in one sentence: "
            "'Your transaction could not be processed due to "
            "temporary service unavailability.'"
        ),
    },
    {
        "id": "ivr_steps",
        "prompt": (
            "List exactly three high-level steps an IVR system could use "
            "to handle a balance inquiry. Do not request or invent "
            "real customer information."
        ),
    },
]


def select_prompts(suite):
    if suite == "original":
        return PROMPTS
    background = (
        "Customer: I am reviewing a fictional service request. "
        "Agent: No payment has been submitted and no account accessed. "
        "Customer: These notes are not payment authorization.\n"
    ) * 12 if suite == "long" else ""
    return [
        {
            "id": f"{suite}_payment_{i}",
            "prompt": (
                "Extract amount and payment date from the final message. "
                "Return only JSON with numeric amount and string date, "
                "using keys amount and date.\n"
                f"Background:\n{background}\n"
                f"Final message: Transfer {amount} rupees on {date}."
            ),
            "expected_json": {"amount": amount, "date": date},
        }
        for i, (amount, date) in enumerate([
            (2500, "2026-11-05"), (850, "2026-12-10"),
            (1200, "2026-11-12"), (600, "2026-12-15"),
            (4300, "2026-11-20"),
        ], 1)
    ]


FIELDS = [
    "run_id", "request_id", "suite", "concurrency",
    "seed", "cache_prompt", "max_tokens", "temperature",
    "request_started_monotonic_s", "request_ended_monotonic_s",
    "prompt_tokens", "cached_prompt_tokens",
    "server_processed_prompt_tokens", "server_prompt_ms",
    "server_generation_ms", "response_model",
    "started_at_utc",
    "prompt_id",
    "repetition",
    "status",
    "http_status",
    "time_to_first_answer_text_ms",
    "total_latency_ms",
    "completion_tokens",
    "completion_tokens_source",
    "server_generation_tokens_per_second",
    "finish_reason",
    "stream_done_received",
    "model_server_pid",
    "memory_samples",
    "model_rss_start_mb",
    "model_rss_peak_mb",
    "system_memory_peak_percent",
    "system_available_min_mb",
    "swap_used_start_mb",
    "swap_used_peak_mb",
    "quality_check",
    "quality_pass",
    "manual_quality_pass",
    "manual_quality_notes",
    "answer",
    "prompt",
    "error",
]


class MemorySampler:
    def __init__(self, process):
        self.process = process
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.samples = []

    def sample(self):
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()

        rss = None
        if self.process is not None:
            try:
                rss = self.process.memory_info().rss / (1024 ** 2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        self.samples.append({
            "rss": rss,
            "percent": vm.percent,
            "available": vm.available / (1024 ** 2),
            "swap": swap.used / (1024 ** 2),
        })

    def _run(self):
        while not self.stop_event.wait(0.2):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join()
        self.sample()

    def result(self):
        rss_values = [
            sample["rss"] for sample in self.samples
            if sample["rss"] is not None
        ]

        return {
            "memory_samples": len(self.samples),
            "model_rss_start_mb": self.samples[0]["rss"],
            "model_rss_peak_mb": max(rss_values) if rss_values else None,
            "system_memory_peak_percent": max(
                sample["percent"] for sample in self.samples
            ),
            "system_available_min_mb": min(
                sample["available"] for sample in self.samples
            ),
            "swap_used_start_mb": self.samples[0]["swap"],
            "swap_used_peak_mb": max(
                sample["swap"] for sample in self.samples
            ),
        }


def sse_events(response):
    """Yield complete SSE data payloads, including multiline events."""
    data_lines = []

    for line in response.iter_lines():
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
        elif line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)

    if data_lines:
        yield "\n".join(data_lines)


def check_quality(case, answer):
    if "expected_json" not in case:
        return "manual_review", None

    try:
        parsed = json.loads(answer.strip())
        passed = parsed == case["expected_json"]
    except (json.JSONDecodeError, TypeError):
        passed = False

    return "exact_json_match", passed


def benchmark_request(client, args, process, case, repetition, request_id):
    row = {field: None for field in FIELDS}
    row.update({
        "run_id": args.run_id, "request_id": request_id,
        "suite": args.suite, "concurrency": args.concurrency,
        "seed": args.seed, "cache_prompt": args.cache_prompt,
        "max_tokens": args.max_tokens, "temperature": 0.0,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_id": case["id"],
        "repetition": repetition,
        "prompt": case["prompt"],
        "model_server_pid": process.pid if process else None,
        "stream_done_received": False,
    })

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "Follow the user's instructions precisely.",
            },
            {"role": "user", "content": case["prompt"]},
        ],
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "stream": True,
        "seed": args.seed,
        "cache_prompt": args.cache_prompt,
    }

    answer_parts = []
    usage = {}
    timings = {}
    first_text_at = None
    finished_choice = False
    started = None
    ended = None

    with MemorySampler(process) as memory:
        started = time.perf_counter()

        try:
            with client.stream(
                "POST",
                args.url,
                json=payload,
            ) as response:
                row["http_status"] = response.status_code

                if response.is_error:
                    response.read()
                    row["status"] = "http_error"
                    row["error"] = response.text[:2000]
                else:
                    for data in sse_events(response):
                        if data.strip() == "[DONE]":
                            row["stream_done_received"] = True
                            break

                        event = json.loads(data)
                        if event.get("model"):
                            row["response_model"] = event["model"]

                        if event.get("error"):
                            raise RuntimeError(
                                json.dumps(event["error"])
                            )

                        if isinstance(event.get("usage"), dict):
                            usage.update(event["usage"])

                        if isinstance(event.get("timings"), dict):
                            timings.update(event["timings"])

                        for choice in event.get("choices", []):
                            if choice.get("index", 0) != 0:
                                continue

                            reason = choice.get("finish_reason")
                            if reason is not None:
                                row["finish_reason"] = reason
                                finished_choice = True

                            text = (choice.get("delta") or {}).get(
                                "content"
                            )
                            if isinstance(text, str) and text:
                                if first_text_at is None:
                                    first_text_at = time.perf_counter()
                                answer_parts.append(text)

                    if not (
                        row["stream_done_received"] or finished_choice
                    ):
                        row["status"] = "stream_error"
                        row["error"] = (
                            "Stream ended without a completion marker."
                        )
                    elif "".join(answer_parts).strip():
                        row["status"] = "success"
                    else:
                        row["status"] = "empty_answer"

        except httpx.TimeoutException as exc:
            row["status"] = "timeout"
            row["error"] = str(exc)
        except httpx.RequestError as exc:
            row["status"] = "connection_or_stream_error"
            row["error"] = str(exc)
        except (ValueError, RuntimeError) as exc:
            row["status"] = "stream_error"
            row["error"] = str(exc)
        finally:
            ended = time.perf_counter()

    row.update(memory.result())
    row["request_started_monotonic_s"] = started
    row["request_ended_monotonic_s"] = ended
    row["prompt_tokens"] = usage.get("prompt_tokens")
    row["cached_prompt_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if row["cached_prompt_tokens"] is None:
        row["cached_prompt_tokens"] = timings.get("cache_n")
    row["server_processed_prompt_tokens"] = timings.get("prompt_n")
    row["server_prompt_ms"] = timings.get("prompt_ms")
    row["server_generation_ms"] = timings.get("predicted_ms")
    row["total_latency_ms"] = (ended - started) * 1000
    if first_text_at is not None:
        row["time_to_first_answer_text_ms"] = (
            first_text_at - started
        ) * 1000

    if usage.get("completion_tokens") is not None:
        row["completion_tokens"] = usage["completion_tokens"]
        row["completion_tokens_source"] = "usage.completion_tokens"
    elif timings.get("predicted_n") is not None:
        row["completion_tokens"] = timings["predicted_n"]
        row["completion_tokens_source"] = "timings.predicted_n"

    row["server_generation_tokens_per_second"] = timings.get(
        "predicted_per_second"
    )
    row["answer"] = "".join(answer_parts)

    if row["status"] == "success":
        row["quality_check"], row["quality_pass"] = check_quality(
            case, row["answer"]
        )
    else:
        row["quality_check"] = "not_evaluated"

    return row


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return (
        values[lower]
        + (values[upper] - values[lower]) * (position - lower)
    )


def print_summary(rows, output):
    successful = [r for r in rows if r["status"] == "success"]
    failed = len(rows) - len(successful)

    print(f"\nResults: {output}")
    print(f"Measured requests: {len(rows)}")
    print(f"Successful streams: {len(successful)}")
    print(
        f"Failure rate: {failed}/{len(rows)} "
        f"({100 * failed / len(rows):.1f}%)"
    )

    for field, label in [
        ("time_to_first_answer_text_ms", "First answer text, ms"),
        ("total_latency_ms", "Total latency, ms"),
        (
            "server_generation_tokens_per_second",
            "Server generation, tokens/s",
        ),
    ]:
        values = [
            r[field] for r in successful
            if isinstance(r[field], (int, float))
        ]
        if values:
            print(
                f"{label}: n={len(values)}, "
                f"median={statistics.median(values):.2f}, "
                f"p95={percentile(values, 0.95):.2f}, "
                f"mean={statistics.mean(values):.2f}, "
                f"stdev={statistics.stdev(values) if len(values) > 1 else 0:.2f}"
            )
        else:
            print(f"{label}: unavailable")

    checked = [
        r for r in successful
        if r["quality_check"] == "exact_json_match"
    ]
    if checked:
        passed = sum(r["quality_pass"] is True for r in checked)
        print(f"Exact JSON checks passed: {passed}/{len(checked)}")

    truncated = sum(r["finish_reason"] == "length" for r in rows)
    print(f"Requests ending at token limit: {truncated}")

    missing_usage = sum(
        r["completion_tokens"] is None for r in successful
    )
    if missing_usage:
        print(
            f"WARNING: {missing_usage} successful requests had no "
            "token usage. Check the FastAPI upstream payload."
        )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/chat")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--suite", choices=["original", "short", "long"], default="original")
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-prompt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--run-notes", default="")
    parser.add_argument("--output")
    args = parser.parse_args()
    if (args.repetitions < 1 or not 1 <= args.max_tokens <= 4096
            or args.timeout <= 0 or args.pause < 0 or args.warmup_rounds < 0):
        parser.error("Invalid repetitions, token cap, timeout, pause, or warm-up count")
    if args.concurrency > 1 and args.pause:
        parser.error("Use --pause 0 for concurrency comparisons")
    args.run_id = uuid4().hex[:12]
    process = None
    if args.pid is not None:
        try:
            process = psutil.Process(args.pid)
            process.memory_info()
        except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
            parser.error(str(exc))
    cases = select_prompts(args.suite)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(args.output or f"results/{timestamp}_{args.run_id}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(args.timeout, connect=min(10.0, args.timeout))
    limits = httpx.Limits(max_connections=args.concurrency,
                          max_keepalive_connections=args.concurrency)
    rows = []

    def execute(client, case, repetition, request_id):
        if args.pause:
            time.sleep(args.pause)
        return benchmark_request(client, args, process, case, repetition, request_id)

    with httpx.Client(timeout=timeout, limits=limits, trust_env=False) as client:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            for warm_round in range(args.warmup_rounds):
                print(f"Unmeasured warm-up pass {warm_round + 1}")
                futures = [executor.submit(execute, client, case, 0, f"warm-{i}")
                           for i, case in enumerate(cases)]
                warm_rows = [future.result() for future in as_completed(futures)]
                failures = [r for r in warm_rows if r["status"] != "success"]
                if failures:
                    raise SystemExit(f"Warm-up failed: {failures[0]['error']}")
            jobs = [(case, rep) for rep in range(1, args.repetitions + 1)
                    for case in cases]
            with output.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                with MemorySampler(process) as run_memory:
                    started = time.perf_counter()
                    futures = [executor.submit(execute, client, case, rep, i)
                               for i, (case, rep) in enumerate(jobs, 1)]
                    for future in as_completed(futures):
                        row = future.result()
                        rows.append(row)
                        writer.writerow(row)
                        file.flush()
                        print(f"[{len(rows)}/{len(jobs)}] {row['prompt_id']} "
                              f"status={row['status']} total={row['total_latency_ms']:.0f} ms")
                    ended = max(r["request_ended_monotonic_s"] for r in rows)
    wall_seconds = ended - started
    successful = [r for r in rows if r["status"] == "success"]
    known = all(r["completion_tokens"] is not None for r in successful)
    tokens = sum(r["completion_tokens"] for r in successful) if known else None
    active = peak = 0
    events = [(r[key], change) for r in rows for key, change in [
        ("request_started_monotonic_s", 1), ("request_ended_monotonic_s", -1)]]
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    summary = {
        "settings": vars(args),
        "wall_seconds": wall_seconds,
        "measured_requests": len(rows),
        "successful_streams": len(successful),
        "failed_requests": len(rows) - len(successful),
        "peak_client_inflight": peak,
        "successful_requests_per_second": len(successful) / wall_seconds,
        "successful_output_tokens": tokens,
        "successful_output_tokens_per_second": tokens / wall_seconds if tokens is not None else None,
        "run_memory": run_memory.result(),
        "notes": [
            "Success denotes stream success, not business correctness.",
            "Memory fields ending in _mb use MiB. Concurrent memory peaks must not be summed.",
            "Warm-up is excluded; it does not guarantee identical cache state across slots.",
            "HTTPX timeouts are per operation, not a total request deadline.",
            "CSV rows are in completion order; request_id identifies submitted jobs.",
            "Client overlap is not proof of simultaneous server generation.",
        ],
    }
    for field in ["time_to_first_answer_text_ms", "total_latency_ms"]:
        values = [r[field] for r in successful if isinstance(r[field], (int, float))]
        summary[field] = {"median": statistics.median(values),
                          "p95": percentile(values, 0.95)} if values else None
    checked = [r for r in successful if r["quality_check"] == "exact_json_match"]
    summary["json_checks"] = len(checked)
    summary["json_checks_passed"] = sum(r["quality_pass"] is True for r in checked)
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(rows, output)
    print(f"Measured wall time: {wall_seconds:.3f} s")
    print(f"Peak client in-flight: {peak}")
    print(f"Aggregate output tokens/s: {summary['successful_output_tokens_per_second']}")
    print(f"Run summary: {summary_path}")


if __name__ == "__main__":
    main()
