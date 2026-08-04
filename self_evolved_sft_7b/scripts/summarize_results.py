from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique", "bamboogle"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    rows = []
    for dataset in DATASETS:
        path = args.input_dir / dataset / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset": dataset,
                "n_examples": int(summary["n_examples"]),
                "n_correct": int(summary["n_correct"]),
                "strict_em": float(summary["em"]),
            }
        )

    payload = {"seed": args.seed, "datasets": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
