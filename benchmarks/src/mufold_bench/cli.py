"""Unified ``mufold bench`` CLI dispatcher and R2 publish/pull commands."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from mufold_bench import _r2, _store

_DELEGATED: dict[str, tuple[str, str]] = {
    "accuracy": ("mufold_bench.accuracy.run", "Run structural accuracy benchmark -> Parquet"),
    "ensemble": ("mufold_bench.accuracy.ensemble", "Run/prepare/report BioEmu2 TESK2 WT equilibrium ensemble"),
    "gradients": ("mufold_bench.gradients.run", "Run 3-tier gradient verification -> Parquet"),
    "perf": ("mufold_bench.perf.run", "Run warm inference & design gradient perf -> Parquet"),
    "perf-gradients": ("mufold_bench.perf.gradients", "Run standalone binder-design gradient perf -> Parquet"),
    "large-n": ("mufold_bench.perf.large_n", "Run max-token scaling sweep -> Parquet"),
    "score": ("mufold_bench.accuracy.score", "Score external/upstream predictions -> Parquet"),
}
_REPORTS: dict[str, tuple[str, str]] = {
    "accuracy": ("mufold_bench.accuracy.report", "Compare accuracy Parquet tables against pass/fail gates"),
    "ensemble": ("mufold_bench.accuracy.ensemble", "Compare ensemble Parquet tables (`ensemble report`)"),
    "gradients": ("mufold_bench.gradients.report", "Render 3-tier gradient verification Markdown report"),
    "perf": ("mufold_bench.perf.report", "Compare perf Parquet tables and optional regression gate"),
}


def _run_module(module_name: str, argv: Sequence[str]) -> int:
    return int(importlib.import_module(module_name).main(list(argv)))


def _cmd_report(argv: Sequence[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: mufold bench report <accuracy|ensemble|gradients|perf> [args...]")
        for name, (_, desc) in _REPORTS.items():
            print(f"  {name:12s} {desc}")
        return 0
    suite = argv[0].strip().lower()
    if suite not in _REPORTS:
        raise ValueError(f"unknown report suite {suite!r}; expected one of: {', '.join(_REPORTS)}")
    return _run_module(_REPORTS[suite][0], ["report", *argv[1:]] if suite == "ensemble" else list(argv[1:]))


def _cmd_publish(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="mufold bench publish", description="Merge/upsert Parquet file(s) to R2.")
    p.add_argument("files", nargs="+", type=Path, help="Local .parquet file(s) to publish.")
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument("--release", type=str, help="Release tag (e.g. v0.4.0).")
    dest.add_argument("--baseline", type=str, help="Baseline name (e.g. accuracy_upstream).")
    p.add_argument("--table", type=str, default=None, help="Explicit table name (default: file stem).")
    p.add_argument("--replace", action="store_true", help="Overwrite remote Parquet instead of merging.")
    p.add_argument("--no-latest", action="store_true", help="Do not update `latest` pointer in index.json.")
    p.add_argument("--bucket", type=str, default=_r2.DEFAULT_BUCKET)
    p.add_argument("--prefix", type=str, default=_r2.DEFAULT_BENCHMARKS_PREFIX)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--env-file", type=Path, default=None)
    args = p.parse_args(list(argv))
    if args.baseline and len(args.files) != 1:
        raise ValueError("--baseline accepts exactly one Parquet file at a time")
    for fpath in args.files:
        if not fpath.is_file():
            raise FileNotFoundError(f"Parquet file not found: {fpath}")
        table = _store.resolve_table_spec(args.table or args.baseline or fpath.stem)
        meta = _store.publish_table(
            table, _store.read_table(fpath, table=table), release=args.release, baseline_name=args.baseline,
            merge=not args.replace, set_latest=not args.no_latest, env_file=args.env_file,
            bucket=args.bucket, prefix=args.prefix, base_url=args.base_url,
        )
        print(f"Published {meta['key']} ({meta['rows']} rows, {meta['size_bytes']:,} B) -> {meta['url']}", flush=True)
    return 0


def _cmd_list(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="mufold bench list", description="List published releases and baselines.")
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--json", dest="as_json", action="store_true", help="Print raw index.json.")
    args = p.parse_args(list(argv))
    index = _store.read_index(base_url=args.base_url)
    if args.as_json:
        print(json.dumps(index, indent=2))
        return 0
    print(f"Benchmarks index: {_store.default_benchmarks_url(args.base_url)}/index.json")
    print(f"Latest release:   {index.get('latest') or '-'}")
    if releases := index.get("releases"):
        print("\nReleases:")
        for rel, info in sorted(releases.items()):
            print(f"  {rel}:")
            for tname, m in sorted((info.get("tables") or {}).items()):
                devs = f" [{', '.join(m['devices'])}]" if m.get("devices") else ""
                print(f"    - {tname:18s} {m.get('rows', 0):6d} rows  {m.get('size_bytes', 0):9,d} B{devs}")
    if baselines := index.get("baselines"):
        print("\nBaselines:")
        for bname, m in sorted(baselines.items()):
            print(f"  - {bname:22s} {m.get('rows', 0):6d} rows  {m.get('size_bytes', 0):9,d} B  {m.get('url')}")
    return 0


def _cmd_pull(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="mufold bench pull", description="Fetch or preview a published R2 Parquet table.")
    p.add_argument("source", type=str, help="Parquet source (r2:<key>, https://..., or local path).")
    p.add_argument("-o", "--out", type=Path, default=None, help="Optional destination .parquet path.")
    p.add_argument("--head", type=int, default=10, help="Preview row count when --out is omitted.")
    p.add_argument("--base-url", type=str, default=None)
    args = p.parse_args(list(argv))
    df = _store.read_table(args.source, base_url=args.base_url)
    if args.out is not None:
        _store.write_parquet_atomic(df, args.out)
        print(f"Saved {df.height} rows -> {args.out}")
    else:
        print(f"Shape: {df.shape}\n{df.head(args.head)}")
    return 0


_LOCAL: dict[str, tuple[Callable[[Sequence[str]], int], str]] = {
    "report": (_cmd_report, "Compare/gate Parquet tables (accuracy | ensemble | gradients | perf)"),
    "publish": (_cmd_publish, "Merge/upsert local Parquet file(s) to R2 and update index.json"),
    "list": (_cmd_list, "List published releases and baselines from R2 index.json"),
    "pull": (_cmd_pull, "Download or inspect a published R2 Parquet table"),
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        cmds = "\n".join(f"  {k:16s} {desc}" for k, (_, desc) in (*_DELEGATED.items(), *_LOCAL.items()))
        print(
            "usage: mufold bench <command> [args...]\n\n"
            f"Run, inspect, and publish mufold Parquet benchmarks.\n\n{cmds}\n\n"
            "Run `mufold bench <command> --help` for command-specific options."
        )
        return 0
    cmd, rest = args[0].strip().lower(), args[1:]
    if cmd in _LOCAL:
        return _LOCAL[cmd][0](rest)
    if cmd in _DELEGATED:
        return _run_module(_DELEGATED[cmd][0], rest)
    raise ValueError(f"unknown bench command {cmd!r}; run `mufold bench --help` for usage")


if __name__ == "__main__":
    raise SystemExit(main())
