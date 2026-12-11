"""Upstream PyTorch Mol-1 runner (``molence/Mol-1``).

Install on Linux CUDA:
    git clone https://github.com/molence/Mol-1
    uv venv .venv-mol1 --python 3.12
    uv pip install --python .venv-mol1/bin/python -e Mol-1
"""

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.accuracy.upstream.af3_json import build_family_parser, run_family


def main(argv: Sequence[str] | None = None) -> int:
    return run_family("mol1", build_family_parser("mol1").parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
