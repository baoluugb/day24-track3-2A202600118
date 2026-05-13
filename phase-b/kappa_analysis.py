import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Cohen kappa between human and judge labels.")
    parser.add_argument("--human-file", default="phase-b/human_labels.csv")
    parser.add_argument("--pairwise-file",
                        default="phase-b/pairwise_results.csv")
    parser.add_argument("--to-label-file", default="phase-b/to_label.csv")
    parser.add_argument("--count", type=int, default=10)
    return parser.parse_args()


def normalize_label(label: str) -> str:
    value = str(label).strip().lower()
    if value in {"a", "answer_a"}:
        return "A"
    if value in {"b", "answer_b"}:
        return "B"
    return "tie"


def interpret_kappa(kappa: float) -> str:
    if kappa < 0:
        return "Worse than chance"
    if kappa < 0.2:
        return "Slight agreement"
    if kappa < 0.4:
        return "Fair agreement"
    if kappa < 0.6:
        return "Moderate agreement"
    if kappa < 0.8:
        return "Substantial agreement"
    return "Almost perfect agreement"


def main() -> None:
    args = parse_args()

    human = pd.read_csv(args.human_file)
    if Path(args.to_label_file).exists():
        to_label = pd.read_csv(args.to_label_file)
        pairwise = pd.read_csv(args.pairwise_file)
        merged = to_label.merge(pairwise, on="question", how="left")
        judge_labels = merged["winner_after_swap"].tolist()
    else:
        pairwise = pd.read_csv(args.pairwise_file).head(args.count)
        judge_labels = pairwise["winner_after_swap"].tolist()

    human_labels = human["human_winner"].tolist()[: len(judge_labels)]

    human_norm = [normalize_label(x) for x in human_labels]
    judge_norm = [normalize_label(x) for x in judge_labels]

    kappa = cohen_kappa_score(human_norm, judge_norm)
    print(f"Cohen kappa: {kappa:.3f}")
    print(f"Interpretation: {interpret_kappa(kappa)}")


if __name__ == "__main__":
    main()
