"""Argument parser and entrypoint for the ``mufold`` CLI."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, cast

from mufold.registry import DEFAULT_MODEL, MODELS

if TYPE_CHECKING:
    from rich.console import Console

    from mufold.nn.kernels import TriangleKernel
    from mufold.nn.precision import Precision

__all__ = ["build_parser", "main"]

_API_URL_HELP = "Mu API URL (defaults to $MU_API_URL or https://mu.revanta.bio)."


def _int_range(lo: int, hi: int | None = None) -> Callable[[str], int]:
    def parse(value: str) -> int:
        parsed = int(value)
        if parsed < lo or (hi is not None and parsed > hi):
            msg = f"must be between {lo} and {hi}" if hi is not None else f"must be >= {lo}"
            raise argparse.ArgumentTypeError(msg)
        return parsed

    return parse


def _format_models_help() -> str:
    width = max(len(spec) for spec in MODELS)
    lines = ["Supported --model specs:"]
    for spec, info in MODELS.items():
        tags = ("" if info.supports_msa else " [no MSA]") + (" (default)" if spec == DEFAULT_MODEL else "")
        lines.append(f"  {spec:<{width}}  {info.description}{tags}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mufold",
        description="Protein structure prediction CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser(
        "predict",
        help="Fold proteins, DNA, RNA, and ligands and write .bcif structure and _pae.npz confidence files.",
        epilog=_format_models_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    predict.add_argument(
        "sequences",
        metavar="SEQUENCE",
        nargs="+",
        help=(
            "Component(s): protein sequence, 'uniprot:<id>[:<range>]', 'pdb:<id>[:<chains>][:<range>]', "
            "'dna:<seq>', 'rna:<seq>', 'smiles:<smiles>', or 'ccd:<code[,code...]>' "
            "(pass multiple args for a complex)."
        ),
    )
    predict.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model spec (<name> or <name>:<variant>). Default: {DEFAULT_MODEL}.",
    )
    predict.add_argument("-o", "--out", default="mufold", help="Parent directory for the run folder. Default: mufold.")
    predict.add_argument("--name", default=None, help="Run folder name (defaults to r-<lowercase ULID>).")
    predict.add_argument(
        "--weights", default=None, help="Override checkpoint path or URL (defaults to $MUFOLD_WEIGHTS)."
    )
    predict.add_argument(
        "--msa", action="store_true", help="Fetch MSAs from ColabFold MMseqs2 (cached on disk; disabled by default)."
    )
    predict.add_argument(
        "--msa-server",
        default=os.environ.get("MMSEQS_SERVICE_HOST_URL") or "https://api.colabfold.com",
        help="ColabFold MMseqs2 server URL (defaults to $MMSEQS_SERVICE_HOST_URL or https://api.colabfold.com).",
    )
    predict.add_argument(
        "--recycling-steps",
        type=_int_range(0),
        default=None,
        help="Additional trunk passes (0 runs one pass; omitted keeps the model preset).",
    )
    predict.add_argument(
        "--sampling-steps",
        type=_int_range(1),
        default=None,
        help="Diffusion denoising steps (omitted keeps the model preset).",
    )
    predict.add_argument(
        "--samples", type=_int_range(1), default=1, help="Number of structures to sample, ranked best-first."
    )
    predict.add_argument(
        "--seed", type=_int_range(0, 4_294_967_295), default=0, help="Integer random seed (0..4294967295). Default: 0."
    )
    predict.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto", help="Projection precision.")
    predict.add_argument(
        "--kernel", choices=("auto", "highpairformer", "xla"), default="auto", help="Triangle kernel backend."
    )
    predict.add_argument("--no-progress", action="store_true", help="Disable interactive progress bars.")
    predict.add_argument("-q", "--quiet", action="store_true", help="Suppress progress bars and summary output.")
    predict.add_argument(
        "--remote",
        action="store_true",
        help="Run on the Mu API instead of this machine (sign in with `mufold login` or set $MU_TOKEN).",
    )
    predict.add_argument("--api-url", default=None, help=_API_URL_HELP)
    predict.set_defaults(run=_run_predict)

    api = argparse.ArgumentParser(add_help=False)
    api.add_argument("--api-url", default=None, help=_API_URL_HELP)
    login = subparsers.add_parser(
        "login", parents=[api], help="Sign in to the Mu API by approving a code in the browser."
    )
    login.add_argument("--no-browser", action="store_true", help="Print the approval link without opening a browser.")
    login.set_defaults(run=_run_login)
    subparsers.add_parser("logout", parents=[api], help="Revoke and remove the stored session.").set_defaults(
        run=_run_logout
    )
    subparsers.add_parser("whoami", parents=[api], help="Show the signed-in account and organization.").set_defaults(
        run=_run_whoami
    )
    for name in sorted(_cli_plugins()):
        plugin = subparsers.add_parser(
            name,
            help=f"Run the `mufold {name}` plugin command.",
            add_help=False,
        )
        plugin.add_argument("plugin_args", nargs=argparse.REMAINDER)
    return parser


def _run_predict(args: argparse.Namespace, console: "Console") -> None:
    from mufold.cli.predict import PredictRequest, run_predict_command

    request = PredictRequest(
        sequences=tuple(args.sequences),
        model=args.model,
        out=args.out,
        name=args.name,
        weights=args.weights,
        msa=args.msa,
        msa_server=args.msa_server,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=args.samples,
        seed=args.seed,
        precision=None if args.precision == "auto" else cast("Precision", args.precision),
        kernel=cast("TriangleKernel", args.kernel),
        no_progress=args.no_progress,
        quiet=args.quiet,
        remote=args.remote,
        api_url=args.api_url,
    )
    run_predict_command(request, console=console)


def _run_login(args: argparse.Namespace, console: "Console") -> None:
    from mufold.cli.auth import run_login

    run_login(args.api_url, open_browser=not args.no_browser, console=console)


def _run_logout(args: argparse.Namespace, console: "Console") -> None:
    from mufold.cli.auth import run_logout

    run_logout(args.api_url, console=console)


def _run_whoami(args: argparse.Namespace, console: "Console") -> None:
    from mufold.cli.auth import run_whoami

    run_whoami(args.api_url, console=console)


def _cli_plugins() -> dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group="mufold.cli")}


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv:
        plugins = _cli_plugins()
        ep = plugins.get(raw_argv[0])
        if ep is not None:
            try:
                return int(ep.load()(raw_argv[1:]))
            except KeyboardInterrupt:
                print("\nInterrupted.", file=sys.stderr)
                return 130
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
        if raw_argv[0] == "bench":
            print(
                "Error: `mufold bench` requires the `mufold-bench` package; install with "
                "`uv sync --package mufold-bench` (in-repo) or "
                "`uv tool install 'mufold[cli]' --with "
                "'git+https://github.com/Revanta-Inc/mufold.git#subdirectory=benchmarks'`.",
                file=sys.stderr,
            )
            return 1
    args = build_parser().parse_args(raw_argv)
    try:
        import pydantic  # noqa: F401
        import yaml  # noqa: F401
        from rich.console import Console
        from rich.markup import escape
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "mufold CLI requires optional dependencies; install with `uv tool install 'mufold[cli]'`."
        ) from exc
    console = Console(stderr=True)
    try:
        args.run(args, console)
        return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]", highlight=False)
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/] {escape(str(exc))}", highlight=False)
        return 1


def entrypoint() -> None:
    raise SystemExit(main(sys.argv[1:]))
