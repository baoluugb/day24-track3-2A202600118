import argparse
import asyncio
import importlib
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from input_guard import InputGuard, TopicGuard
from output_guard import OutputGuardAPI, OutputGuardLocal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full guardrail pipeline benchmark.")
    parser.add_argument("--rag-module", required=True)
    parser.add_argument("--rag-func", required=True)
    parser.add_argument("--queries-file", default="phase-a/testset_v1.csv")
    parser.add_argument("--question-column", default="question")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--topics", default="banking,loans,cards")
    parser.add_argument("--output", default="phase-c/latency_benchmark.csv")
    parser.add_argument("--use-local-guard", action="store_true")
    parser.add_argument("--groq-api-key", default="")
    return parser.parse_args()


def load_rag_callable(module_name: str, func_name: str) -> Callable[[str], Any]:
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def extract_answer(output: Any) -> str:
    if isinstance(output, tuple) and len(output) >= 1:
        return str(output[0])
    if isinstance(output, dict):
        return str(output.get("answer", ""))
    return str(output)


def refuse_response() -> str:
    return "Sorry, I cannot help with that request."


def load_questions(path: str, column: str, count: int) -> List[str]:
    df = pd.read_csv(path)
    questions = df[column].tolist()
    return questions[:count]


def build_output_guard(args: argparse.Namespace):
    if args.use_local_guard:
        return OutputGuardLocal()
    if not args.groq_api_key:
        raise ValueError("--groq-api-key is required for API guard")
    return OutputGuardAPI(api_key=args.groq_api_key)


def make_topic_guard(args: argparse.Namespace) -> TopicGuard:
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    return TopicGuard(topics)


def build_rag_async(rag_fn: Callable[[str], Any]):
    async def _run(question: str) -> str:
        output = await asyncio.to_thread(rag_fn, question)
        return extract_answer(output)

    return _run


async def guarded_pipeline(
    user_input: str,
    input_guard: InputGuard,
    topic_guard: TopicGuard,
    rag_async: Callable[[str], Any],
    output_guard,
) -> Tuple[str, Dict[str, float]]:
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    pii_task = asyncio.create_task(input_guard.sanitize_async(user_input))
    topic_task = asyncio.create_task(topic_guard.check_async(user_input))

    sanitized, _ = await pii_task
    topic_ok, _ = await topic_task
    timings["L1"] = (time.perf_counter() - t0) * 1000

    if not topic_ok:
        return refuse_response(), timings

    t0 = time.perf_counter()
    answer = await rag_async(sanitized)
    timings["L2"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    safe, _, _ = await output_guard.check_async(sanitized, answer)
    timings["L3"] = (time.perf_counter() - t0) * 1000

    if not safe:
        return refuse_response(), timings

    return answer, timings


async def benchmark(
    questions: List[str],
    input_guard: InputGuard,
    topic_guard: TopicGuard,
    rag_async: Callable[[str], Any],
    output_guard,
) -> List[Dict[str, Any]]:
    rows = []
    for question in questions:
        start = time.perf_counter()
        answer, timings = await guarded_pipeline(
            question, input_guard, topic_guard, rag_async, output_guard
        )
        total_ms = (time.perf_counter() - start) * 1000
        rows.append({
            "question": question,
            "l1_ms": round(timings.get("L1", 0.0), 2),
            "l2_ms": round(timings.get("L2", 0.0), 2),
            "l3_ms": round(timings.get("L3", 0.0), 2),
            "total_ms": round(total_ms, 2),
            "status": "ok" if answer != refuse_response() else "refused",
        })
    return rows


def print_percentiles(rows: List[Dict[str, Any]]) -> None:
    for layer in ["l1_ms", "l2_ms", "l3_ms", "total_ms"]:
        vals = [r[layer] for r in rows]
        if not vals:
            continue
        p50 = np.percentile(vals, 50)
        p95 = np.percentile(vals, 95)
        p99 = np.percentile(vals, 99)
        print(f"{layer}: P50={p50:.0f} ms, P95={p95:.0f} ms, P99={p99:.0f} ms")


def main() -> None:
    args = parse_args()

    rag_fn = load_rag_callable(args.rag_module, args.rag_func)
    rag_async = build_rag_async(rag_fn)

    input_guard = InputGuard()
    topic_guard = make_topic_guard(args)
    output_guard = build_output_guard(args)

    questions = load_questions(
        args.queries_file, args.question_column, args.count)

    rows = asyncio.run(benchmark(questions, input_guard,
                       topic_guard, rag_async, output_guard))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print_percentiles(rows)
    print(f"Saved latency benchmark to {output_path}")


if __name__ == "__main__":
    main()
