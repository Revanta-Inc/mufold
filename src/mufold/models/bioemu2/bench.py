"""Time batched BioEmu2 sequence-design gradients."""

import argparse
import json
from typing import Any

import numpy as np

KERNELS = ("xla", "cueq", "highpairformer")
OBJECTIVES = ("contact", "sampled")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from mufold.nn.precision import default_precision

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=(*KERNELS, "auto"), default="xla")
    parser.add_argument("--objective", choices=OBJECTIVES, default="contact")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default=default_precision(non_mlx="fp32"),
        help="the trunk's precision",
    )
    parser.add_argument("--sampler-precision", choices=("fp32", "fp16", "bf16"), default=None)
    parser.add_argument("--tiny", action="store_true", help="the tests' tiny model (a smoke test of this script)")
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    parser.add_argument("--microbatch", type=int, default=None, help="designs differentiated at once (default: 1)")
    parser.add_argument("--recycling-steps", type=int, default=1)
    parser.add_argument("--sampling-steps", type=int, default=2, help="EDM steps of --objective sampled (>= 2)")
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def random_model(tiny: bool, key: Any) -> Any:
    import equinox as eqx
    import jax

    from mufold.models.bioemu2.config import PREVIEW_CONFIG, tiny_config
    from mufold.models.bioemu2.model import BioEmu2
    from mufold.models.bioemu2.predict import prepare
    from mufold.nn.linear import Linear

    k_model, k_fill = jax.random.split(key)
    model = BioEmu2(tiny_config() if tiny else PREVIEW_CONFIG, key=k_model)

    def is_linear(node: Any) -> bool:
        return isinstance(node, Linear)

    count = sum(map(is_linear, jax.tree.leaves(model, is_leaf=is_linear)))
    keys = iter(jax.random.split(k_fill, count))

    def redraw(node: Any) -> Any:
        if not is_linear(node):
            return node
        weight = jax.random.normal(next(keys), node.weight.shape) * node.weight.shape[-1] ** -0.5
        return eqx.tree_at(lambda linear: linear.weight, node, weight)

    return prepare(jax.tree.map(redraw, model, is_leaf=is_linear))


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold.alphabet import AMINO_ACIDS
    from mufold.design import BinderTargetContact, SampledBinderTargetContact, WithinBinderContact
    from mufold.design.evaluation import Unset
    from mufold.models.bioemu2.data import Job, Protein, features_for_job
    from mufold.models.bioemu2.design import BioEmu2DesignLoss
    from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain

    key = jax.random.key(args.seed)
    k_model, k_x = jax.random.split(key)
    model = random_model(args.tiny, k_model)
    window = model.config.atoms_per_window_queries
    rng = np.random.default_rng(args.seed)
    target = "".join(rng.choice(list(AMINO_ACIDS), args.target_length))
    job = features_for_job(
        Job("bench", [Protein("G" * args.binder_length, ids="B"), Protein(target, ids="T")]), window_size=window
    )
    features = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=window)
    sampled = args.objective == "sampled"
    loss = BioEmu2DesignLoss(
        model,
        features,
        output_loss=SampledBinderTargetContact() if sampled else BinderTargetContact() + WithinBinderContact(),
        kernel=args.kernel,
        trunk_precision=args.precision,
        sampler_precision=args.sampler_precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=Unset.DEFAULT if args.microbatch is None else args.microbatch,
        coordinate_gradients=sampled,
    )
    x = jax.nn.softmax(jax.random.normal(k_x, (args.designs, args.binder_length, 20)))
    return loss, x, jax.random.split(jax.random.key(args.seed + 1), args.designs)


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    from mufold.benchmark import time_design_step

    loss, report = time_design_step(lambda: build(args), runs=args.runs, cache_dir=args.cache_dir)
    return {
        "kernel": args.kernel,
        "objective": args.objective,
        "precision": loss.trunk_precision,
        "sampler_precision": loss.sampler_precision,
        "tiny": args.tiny,
        "target_length": args.target_length,
        "binder_length": args.binder_length,
        "atoms": loss.features.capacity,
        "designs": args.designs,
        "recycling_steps": args.recycling_steps,
        "sampling_steps": args.sampling_steps if args.objective == "sampled" else None,
    } | report


def main() -> None:
    print(json.dumps(run_one(parse_args())))


if __name__ == "__main__":
    main()
