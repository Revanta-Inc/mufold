"""Unified dispatcher for all 9 upstream PyTorch reference accuracy runners."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

_BENCH_ROOT = str(Path(__file__).resolve().parents[1])
if _BENCH_ROOT not in sys.path:
    sys.path.insert(0, _BENCH_ROOT)

from upstream import af3_json, bioemu2, boltz2, esmfold2, promera, simplefold2  # noqa: E402
from upstream._common import UPSTREAM_SPECS  # noqa: E402


def _print_models_table() -> None:
    hdr = (
        f"{'Model':<14} | {'Ref':<12} | {'Precisions':<10} | {'Categories':<14} | "
        f"{'Recycles':>8} | {'Steps':>5} | Checkpoint"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in UPSTREAM_SPECS.values():
        cats = "all (24)" if len(s.categories) == 5 else "prot-only (16)"
        print(
            f"{s.model:<14} | {s.upstream_ref[:12]:<12} | {','.join(s.precisions):<10} | "
            f"{cats:<14} | {s.recycling_steps:>8d} | {s.sampling_steps:>5d} | {s.checkpoint}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Dispatch upstream PyTorch reference inference.", add_help=False)
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("--list-models", action="store_true", help="Print the 8-model upstream matrix and exit.")
    p.add_argument("--model", choices=tuple(UPSTREAM_SPECS), default=None, help="Upstream model to run.")
    known, rest = p.parse_known_args(argv)
    if known.list_models:
        _print_models_table()
        return 0
    if known.help and known.model is None:
        p.print_help()
        return 0
    if known.model is None:
        p.error("--model is required (or pass --list-models)")
    if known.help:
        rest = ["--help", *rest]

    model = str(known.model)
    if model in ("opendde2", "protenix2", "mol1"):
        return af3_json.main_family(model, rest)  # type: ignore[arg-type]
    dispatch = {
        "boltz2": lambda a: boltz2.main(a),
        "esmfold2": lambda a: esmfold2.main(["--variant", "default", *a]),
        "esmfold2:fast": lambda a: esmfold2.main(["--variant", "fast", *a]),
        "promera": lambda a: promera.main(a),
        "bioemu2": lambda a: bioemu2.main(a),
        "simplefold2": lambda a: simplefold2.main(a),
    }
    return dispatch[model](rest)


if __name__ == "__main__":
    raise SystemExit(main())
