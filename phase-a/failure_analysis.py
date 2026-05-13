import argparse
from pathlib import Path

import pandas as pd

METRICS = ["faithfulness", "answer_relevancy",
           "context_precision", "context_recall"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate failure cluster analysis template.")
    parser.add_argument(
        "--ragas-results", default="phase-a/ragas_results.csv", help="RAGAS results CSV"
    )
    parser.add_argument(
        "--output", default="phase-a/failure_analysis.md", help="Output markdown file"
    )
    parser.add_argument("--top-k", type=int, default=10,
                        help="Number of worst questions")
    return parser.parse_args()


def truncate(text: str, max_len: int = 80) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def main() -> None:
    args = parse_args()

    results_path = Path(args.ragas_results)
    if not results_path.exists():
        raise FileNotFoundError(f"Missing RAGAS results: {results_path}")

    df = pd.read_csv(results_path)
    missing = [m for m in METRICS if m not in df.columns]
    if missing:
        raise ValueError(f"Missing metric columns: {missing}")

    df["avg"] = df[METRICS].mean(axis=1)
    worst = df.nsmallest(args.top_k, "avg").reset_index(drop=True)

    lines = [
        "# Failure Cluster Analysis",
        "",
        "## Bottom 10 Questions",
        "",
        "| # | Question (truncated) | Type | F | AR | CP | CR | Avg | Cluster |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for idx, row in worst.iterrows():
        q = truncate(str(row.get("question", "")))
        q_type = str(row.get("evolution_type", ""))
        f = row.get("faithfulness", "")
        ar = row.get("answer_relevancy", "")
        cp = row.get("context_precision", "")
        cr = row.get("context_recall", "")
        avg = row.get("avg", "")
        lines.append(
            f"| {idx + 1} | {q} | {q_type} | {f:.3f} | {ar:.3f} | {cp:.3f} | {cr:.3f} | {avg:.3f} | TBD |"
        )

    lines.extend(
        [
            "",
            "## Clusters Identified",
            "",
            "### Cluster C1: TBD",
            "",
            "**Pattern:** TBD",
            "",
            "**Examples:**",
            "- TBD",
            "- TBD",
            "",
            "**Root cause:** TBD",
            "",
            "**Proposed fix:**",
            "- TBD",
            "",
            "### Cluster C2: TBD",
            "",
            "**Pattern:** TBD",
            "",
            "**Examples:**",
            "- TBD",
            "- TBD",
            "",
            "**Root cause:** TBD",
            "",
            "**Proposed fix:**",
            "- TBD",
        ]
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
