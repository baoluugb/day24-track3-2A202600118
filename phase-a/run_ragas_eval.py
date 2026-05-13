import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RAGAS evaluation on a test set.")
    parser.add_argument(
        "--testset", default="phase-a/testset_v1.csv", help="Test set CSV")
    parser.add_argument("--output-dir", default="phase-a",
                        help="Output directory")
    parser.add_argument("--rag-module", default=None,
                        help="Python module path for RAG callable")
    parser.add_argument("--rag-func", default=None,
                        help="Function name in rag module")
    parser.add_argument(
        "--judge-model", default="gpt-4o-mini", help="Judge model")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional limit for questions")
    return parser.parse_args()


def load_rag_callable(module_name: str, func_name: str) -> Callable[[str], Any]:
    module = importlib.import_module(module_name)
    rag_fn = getattr(module, func_name)
    return rag_fn


def normalize_contexts(contexts: Any) -> List[str]:
    if contexts is None:
        return []
    if isinstance(contexts, str):
        return [contexts]
    if isinstance(contexts, list):
        normalized = []
        for item in contexts:
            if hasattr(item, "page_content"):
                normalized.append(str(item.page_content))
            else:
                normalized.append(str(item))
        return normalized
    return [str(contexts)]


def parse_rag_output(output: Any) -> Tuple[str, List[str]]:
    if isinstance(output, tuple) and len(output) == 2:
        answer, contexts = output
        return str(answer), normalize_contexts(contexts)
    if isinstance(output, dict):
        answer = output.get("answer", "")
        contexts = output.get("contexts", [])
        return str(answer), normalize_contexts(contexts)
    return str(output), []


def build_results(rag_fn: Callable[[str], Any], questions: Iterable[str]) -> List[Dict[str, Any]]:
    results = []
    for question in questions:
        answer, contexts = parse_rag_output(rag_fn(question))
        results.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
        })
    return results


def main() -> None:
    args = parse_args()

    if not args.rag_module or not args.rag_func:
        raise ValueError("--rag-module and --rag-func are required")

    testset_path = Path(args.testset)
    if not testset_path.exists():
        raise FileNotFoundError(f"Test set not found: {testset_path}")

    testset = pd.read_csv(testset_path)
    if args.limit:
        testset = testset.head(args.limit)

    rag_fn = load_rag_callable(args.rag_module, args.rag_func)

    results = build_results(rag_fn, testset["question"].tolist())
    for idx, row in testset.iterrows():
        results[idx]["ground_truth"] = row.get("ground_truth", "")

    dataset = Dataset.from_list(results)

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy,
                 context_precision, context_recall],
        llm=ChatOpenAI(model=args.judge_model),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = scores.to_pandas()
    results_df = pd.DataFrame(results)
    combined = pd.concat([results_df.reset_index(
        drop=True), metrics_df.reset_index(drop=True)], axis=1)

    results_path = output_dir / "ragas_results.csv"
    combined.to_csv(results_path, index=False)

    summary = {
        "faithfulness": float(scores["faithfulness"]),
        "answer_relevancy": float(scores["answer_relevancy"]),
        "context_precision": float(scores["context_precision"]),
        "context_recall": float(scores["context_recall"]),
    }

    summary_path = output_dir / "ragas_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved results to {results_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
