import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample pairwise results for human labeling.")
    parser.add_argument("--pairwise-file",
                        default="phase-b/pairwise_results.csv")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output", default="phase-b/to_label.csv")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.pairwise_file)
    sample = df.sample(args.count, random_state=args.seed)
    sample = sample[["question", "answer_a",
                     "answer_b"]].reset_index(drop=True)
    sample.insert(0, "question_id", range(1, len(sample) + 1))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)
    print(f"Saved sample for labeling to {output_path}")


if __name__ == "__main__":
    main()
