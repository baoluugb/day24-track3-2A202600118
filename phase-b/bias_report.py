import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate judge bias report.")
    parser.add_argument("--pairwise-file",
                        default="phase-b/pairwise_results.csv")
    parser.add_argument("--output-md", default="phase-b/judge_bias_report.md")
    parser.add_argument("--output-chart", default="phase-b/length_bias.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.pairwise_file)

    run1_a_wins = int((df["run1_winner"] == "A").sum())
    total = len(df)
    position_rate = run1_a_wins / total if total else 0.0

    df["len_a"] = df["answer_a"].astype(str).str.len()
    df["len_b"] = df["answer_b"].astype(str).str.len()
    df["len_diff"] = df["len_b"] - df["len_a"]

    b_wins_when_longer = int(
        ((df["winner_after_swap"] == "B") & (df["len_diff"] > 0)).sum()
    )
    b_total_longer = int((df["len_diff"] > 0).sum())

    lines = [
        "# Judge Bias Report",
        "",
        "## Bias 1: Position Bias",
        "",
        f"A wins when listed first: {run1_a_wins} / {total} ({position_rate:.1%})",
        "",
        "## Bias 2: Length Bias",
        "",
        f"B wins when longer: {b_wins_when_longer} / {b_total_longer}",
        "",
        "## Summary Table",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| A wins when first | {position_rate:.1%} |",
        f"| B wins when longer | {b_wins_when_longer} / {b_total_longer} |",
        "",
        "## Mitigation Plan",
        "- TBD",
    ]

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")

    if total:
        plt.figure(figsize=(6, 4))
        plt.bar(["A wins first"], [position_rate])
        plt.ylim(0, 1)
        plt.ylabel("Rate")
        plt.title("Position Bias")
        plt.tight_layout()
        plt.savefig(args.output_chart)

    print(f"Wrote {output_md}")


if __name__ == "__main__":
    main()
