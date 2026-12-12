"""Upstream PyTorch OpenDDE v2 runner (``aurekaresearch/OpenDDE``).

Install on Linux CUDA:
    docker pull aurekaresearch/opendde:v2
    # or: git clone https://github.com/aurekaresearch/OpenDDE && uv pip install -e OpenDDE
"""

from __future__ import annotations

from collections.abc import Sequence

from benchmarks.accuracy.upstream.af3_json import build_family_parser, run_family


def main(argv: Sequence[str] | None = None) -> int:
    return run_family("opendde2", build_family_parser("opendde2").parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
