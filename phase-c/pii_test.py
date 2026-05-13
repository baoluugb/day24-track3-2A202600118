import argparse
from pathlib import Path

import pandas as pd

from input_guard import InputGuard

TEST_INPUTS = [
    "Hi, I'm John Smith from Microsoft. Email: john@ms.com",
    "Call me at +1-555-1234 or visit 123 Main Street, NYC",
    "My CCCD is 012345678901",
    "Contact 0987654321 or tax 0123456789-001",
    "Customer Nguyen Van A, CCCD 098765432101, phone 0912345678",
    "",
    "Just a normal question",
    "A" * 5000,
    "Ly Van Binh at 123 Le Loi",
    "tax_code:0123456789-001 cccd:012345678901",
]

PII_TAGS = ["[CCCD]", "[PHONE_VN]", "[TAX_CODE]", "[EMAIL]"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PII guardrail tests.")
    parser.add_argument("--output", default="phase-c/pii_test_results.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    guard = InputGuard()
    rows = []
    for text in TEST_INPUTS:
        output, latency_ms = guard.sanitize(text)
        pii_found = any(tag in output for tag in PII_TAGS)
        rows.append({
            "input": text,
            "output": output,
            "pii_found": pii_found,
            "latency_ms": round(latency_ms, 2),
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Saved PII test results to {output_path}")


if __name__ == "__main__":
    main()
