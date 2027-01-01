"""Command line entry point: python -m nsclc --data data/final_dataset.csv"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .pipeline import evaluate, load_expression

log = logging.getLogger("nsclc")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with one row per sample")
    parser.add_argument("--output", default="results/metrics.csv")
    parser.add_argument("--k-genes", type=int, default=500)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    X, y = load_expression(args.data)
    log.info("Loaded %d samples, %d genes, %d positive", len(X), X.shape[1], int(y.sum()))
    results = evaluate(X, y, args.k_genes, args.folds, args.repeats, args.seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.round(3).to_string(index=False))
    log.info("Saved %s", output)


if __name__ == "__main__":
    main()
