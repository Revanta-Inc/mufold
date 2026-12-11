"""Upstream PyTorch Protenix-v2 runner (``bytedance/Protenix``).

Install on Linux CUDA:
    uv venv .venv-protenix --python 3.12
    uv pip install --python .venv-protenix/bin/python protenix
"""

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.accuracy.upstream.af3_json import build_family_parser, run_family


def main(argv: Sequence[str] | None = None) -> int:
    return run_family("protenix2", build_family_parser("protenix2").parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
