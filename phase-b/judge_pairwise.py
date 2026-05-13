import argparse
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import pandas as pd
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

JUDGE_PROMPT = PromptTemplate.from_template(
    """
You are an impartial evaluator. Compare two answers to the same question.

Question: {question}
Answer A: {answer_a}
Answer B: {answer_b}

Rate based on:
- Factual accuracy
- Relevance to question
- Conciseness

Output JSON only:
{{ "winner": "A" or "B" or "tie", "reason": "..." }}
""".strip()
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pairwise LLM-as-judge with swap-and-average.")
    parser.add_argument("--questions-file", default="phase-a/testset_v1.csv")
    parser.add_argument("--question-column", default="question")
    parser.add_argument("--answers-file", default=None,
                        help="CSV with question,answer_a,answer_b")
    parser.add_argument("--rag-a-module", default=None)
    parser.add_argument("--rag-a-func", default=None)
    parser.add_argument("--rag-b-module", default=None)
    parser.add_argument("--rag-b-func", default=None)
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="phase-b/pairwise_results.csv")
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


def parse_judge_output(text: str) -> Dict[str, str]:
    cleaned = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"winner": "tie", "reason": "Parse error"}


def pairwise_judge_with_swap(question: str, ans1: str, ans2: str, judge_llm: ChatOpenAI) -> Dict[str, str]:
    results = []

    prompt = JUDGE_PROMPT.format(
        question=question, answer_a=ans1, answer_b=ans2)
    out = judge_llm.invoke(prompt)
    r1 = parse_judge_output(out.content)
    results.append(r1)

    prompt = JUDGE_PROMPT.format(
        question=question, answer_a=ans2, answer_b=ans1)
    out = judge_llm.invoke(prompt)
    r2 = parse_judge_output(out.content)
    if r2.get("winner") == "A":
        r2["winner"] = "B"
    elif r2.get("winner") == "B":
        r2["winner"] = "A"
    results.append(r2)

    winner_after_swap = "tie"
    if results[0].get("winner") == results[1].get("winner"):
        winner_after_swap = results[0].get("winner", "tie")

    return {
        "run1_winner": results[0].get("winner", "tie"),
        "run1_reason": results[0].get("reason", ""),
        "run2_winner": results[1].get("winner", "tie"),
        "run2_reason": results[1].get("reason", ""),
        "winner_after_swap": winner_after_swap,
    }


def build_inputs(args: argparse.Namespace) -> pd.DataFrame:
    if args.answers_file:
        df = pd.read_csv(args.answers_file)
        if args.limit:
            df = df.head(args.limit)
        return df

    if not all([args.rag_a_module, args.rag_a_func, args.rag_b_module, args.rag_b_func]):
        raise ValueError("Provide --answers-file or both RAG A/B module+func")

    questions = pd.read_csv(args.questions_file)[args.question_column].tolist()
    if args.limit:
        questions = questions[: args.limit]

    rag_a = load_rag_callable(args.rag_a_module, args.rag_a_func)
    rag_b = load_rag_callable(args.rag_b_module, args.rag_b_func)

    rows: List[Dict[str, str]] = []
    for question in questions:
        ans_a = extract_answer(rag_a(question))
        ans_b = extract_answer(rag_b(question))
        rows.append(
            {"question": question, "answer_a": ans_a, "answer_b": ans_b})

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    inputs = build_inputs(args)

    judge_llm = ChatOpenAI(model=args.judge_model)

    results = []
    for _, row in inputs.iterrows():
        verdict = pairwise_judge_with_swap(
            question=row["question"],
            ans1=row["answer_a"],
            ans2=row["answer_b"],
            judge_llm=judge_llm,
        )
        results.append({
            "question": row["question"],
            "answer_a": row["answer_a"],
            "answer_b": row["answer_b"],
            **verdict,
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Saved pairwise results to {output_path}")


if __name__ == "__main__":
    main()
