import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pandas as pd
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

ABSOLUTE_PROMPT = PromptTemplate.from_template(
    """
Score the answer on 4 dimensions, each 1-5 scale:

1. Factual accuracy (1=many errors, 5=fully accurate)
2. Relevance (1=off-topic, 5=directly answers)
3. Conciseness (1=verbose, 5=appropriately brief)
4. Helpfulness (1=unclear, 5=actionable)

Question: {question}
Answer: {answer}

Output JSON only:
{{ "accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int, "overall": float }}
""".strip()
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run absolute LLM-as-judge scoring.")
    parser.add_argument("--questions-file", default="phase-a/testset_v1.csv")
    parser.add_argument("--question-column", default="question")
    parser.add_argument("--answers-file", default=None,
                        help="CSV with question,answer")
    parser.add_argument("--rag-module", default=None)
    parser.add_argument("--rag-func", default=None)
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="phase-b/absolute_scores.csv")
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


def parse_judge_output(text: str) -> Dict[str, Any]:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"accuracy": 1, "relevance": 1, "conciseness": 1, "helpfulness": 1}


def compute_overall(parsed: Dict[str, Any]) -> float:
    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    values = [float(parsed.get(d, 1)) for d in dims]
    return sum(values) / len(values)


def build_inputs(args: argparse.Namespace) -> pd.DataFrame:
    if args.answers_file:
        df = pd.read_csv(args.answers_file)
        if args.limit:
            df = df.head(args.limit)
        return df

    if not args.rag_module or not args.rag_func:
        raise ValueError("Provide --answers-file or --rag-module/--rag-func")

    questions = pd.read_csv(args.questions_file)[args.question_column].tolist()
    if args.limit:
        questions = questions[: args.limit]

    rag_fn = load_rag_callable(args.rag_module, args.rag_func)

    rows: List[Dict[str, str]] = []
    for question in questions:
        answer = extract_answer(rag_fn(question))
        rows.append({"question": question, "answer": answer})

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    inputs = build_inputs(args)

    judge_llm = ChatOpenAI(model=args.judge_model)
    results = []

    for _, row in inputs.iterrows():
        prompt = ABSOLUTE_PROMPT.format(
            question=row["question"], answer=row["answer"])
        out = judge_llm.invoke(prompt)
        parsed = parse_judge_output(out.content)
        overall = float(parsed.get("overall", compute_overall(parsed)))

        results.append({
            "question": row["question"],
            "answer": row["answer"],
            "accuracy": parsed.get("accuracy", 1),
            "relevance": parsed.get("relevance", 1),
            "conciseness": parsed.get("conciseness", 1),
            "helpfulness": parsed.get("helpfulness", 1),
            "overall": overall,
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Saved absolute scores to {output_path}")


if __name__ == "__main__":
    main()
