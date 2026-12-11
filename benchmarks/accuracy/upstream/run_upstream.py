"""Unified dispatcher for all 8 upstream PyTorch reference accuracy runners.

Examples:
    # Print the full 8-model upstream matrix (repos, checkpoints, precisions, install commands):
    python -m benchmarks.accuracy.upstream.run_upstream --list-models

    # Dry-run Boltz-2 fp32 on 5 seeds:
    python -m benchmarks.accuracy.upstream.run_upstream \\
        --model boltz2 --precision fp32 \\
        --inputs-dir /tmp/upstream_inputs --out-dir /tmp/upstream_preds/boltz2_fp32 \\
        --seeds 42,43,44,45,46 --resume --dry-run
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from benchmarks.accuracy.upstream import bioemu2, boltz2, esmfold2, mol1, opendde2, promera, protenix2
from benchmarks.accuracy.upstream._common import UPSTREAM_SPECS


def _print_models_table() -> None:
    header = (
        f"{'Model':<14} | {'Precisions':<10} | {'Categories':<14} | {'Recycles':>8} | {'Steps':>5} | {'Checkpoint'}"
    )
    print(header)
    print("-" * len(header))
    for spec in UPSTREAM_SPECS.values():
        precs = ",".join(spec.precisions)
        cats = "all (24)" if len(spec.categories) == 5 else "prot-only (16)"
        print(
            f"{spec.model:<14} | {precs:<10} | {cats:<14} | "
            f"{spec.recycling_steps:>8d} | {spec.sampling_steps:>5d} | {spec.checkpoint}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dispatch upstream PyTorch reference inference for any of the 8 mufold folding ports.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show help message.")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print the 8-model upstream matrix (checkpoints, precisions, target coverage) and exit.",
    )
    parser.add_argument(
        "--model",
        choices=tuple(UPSTREAM_SPECS),
        default=None,
        help="Upstream model to run.",
    )
    known, remainder = parser.parse_known_args(argv)
    if known.list_models:
        _print_models_table()
        return 0
    if known.help and known.model is None:
        parser.print_help()
        return 0
    if known.model is None:
        parser.error("--model is required (or pass --list-models)")
    if known.help:
        remainder = ["--help", *remainder]

    model = str(known.model)
    if model == "boltz2":
        return boltz2.main(remainder)
    if model == "opendde2":
        return opendde2.main(remainder)
    if model == "protenix2":
        return protenix2.main(remainder)
    if model == "mol1":
        return mol1.main(remainder)
    if model == "esmfold2":
        return esmfold2.main(["--variant", "default", *remainder])
    if model == "esmfold2:fast":
        return esmfold2.main(["--variant", "fast", *remainder])
    if model == "promera":
        return promera.main(remainder)
    if model == "bioemu2":
        return bioemu2.main(remainder)
    raise ValueError(f"unsupported model {model!r}")


if __name__ == "__main__":
    raise SystemExit(main())
