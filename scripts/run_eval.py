import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run eval and enforce metric thresholds.")
    parser.add_argument("--testset", default="phase-a/testset_v1.csv")
    parser.add_argument("--summary", default="phase-a/ragas_summary.json")
    parser.add_argument("--rag-module", default=None)
    parser.add_argument("--rag-func", default=None)
    parser.add_argument("--skip-run", action="store_true")
    parser.add_argument("--threshold", action="append", default=[])
    return parser.parse_args()


def load_thresholds(items) -> Dict[str, float]:
    thresholds = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid threshold format: {item}")
        key, value = item.split("=", 1)
        thresholds[key.strip()] = float(value)
    return thresholds


def run_eval(testset: str, rag_module: str, rag_func: str) -> None:
    cmd = [
        sys.executable,
        "phase-a/run_ragas_eval.py",
        "--testset",
        testset,
        "--rag-module",
        rag_module,
        "--rag-func",
        rag_func,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()

    rag_module = args.rag_module or os.getenv("RAG_MODULE")
    rag_func = args.rag_func or os.getenv("RAG_FUNC")

    if not args.skip_run:
        if not rag_module or not rag_func:
            raise ValueError(
                "RAG module/function must be provided for eval run")
        run_eval(args.testset, rag_module, rag_func)

    summary_path = Path(args.summary)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    thresholds = load_thresholds(args.threshold)
    failed = []
    for key, min_value in thresholds.items():
        value = float(summary.get(key, 0.0))
        if value < min_value:
            failed.append((key, value, min_value))

    if failed:
        for key, value, min_value in failed:
            print(f"FAIL {key}: {value:.3f} < {min_value:.3f}")
        sys.exit(1)

    print("All thresholds passed")


if __name__ == "__main__":
    main()
