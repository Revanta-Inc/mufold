"""Time batched BioEmu2 sequence-design gradients."""

import argparse
import json
from typing import Any

from mufold.benchmark import (
    design_bench_parser,
    design_inputs,
    design_objective,
    run_design_bench,
    synthetic_design_job,
)

KERNELS = ("xla", "highpairformer")
OBJECTIVES = ("contact", "sampled")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = design_bench_parser(
        __doc__,
        kernels=(*KERNELS, "auto"),
        objectives=OBJECTIVES,
        precision=True,
        tiny_help="the tests' tiny model (a smoke test of this script)",
        microbatch=True,
        microbatch_default=None,
        recycling_steps=1,
        sampling_steps=2,
        sampling_steps_help="EDM steps of --objective sampled (>= 2)",
    )
    parser.add_argument("--sampler-precision", choices=("fp32", "bf16"), default=None)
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

    from mufold.design.evaluation import Unset
    from mufold.models.bioemu2.data import features_for_job
    from mufold.models.bioemu2.design import BioEmu2DesignLoss
    from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = random_model(args.tiny, k_model)
    window = model.config.atoms_per_window_queries
    job = features_for_job(
        synthetic_design_job(args.binder_length, args.target_length, args.seed),
        window_size=window,
    )
    features = BioEmu2DesignFeatures(job, binder_rows_of_chain(job, "B"), window_size=window)
    loss = BioEmu2DesignLoss(
        model,
        features,
        output_loss=design_objective(args.objective),
        kernel=args.kernel,
        trunk_precision=args.precision,
        sampler_precision=args.sampler_precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=Unset.DEFAULT if args.microbatch is None else args.microbatch,
        coordinate_gradients=args.objective == "sampled",
    )
    x, keys = design_inputs(k_x, args.designs, args.binder_length, args.seed)
    return loss, x, keys


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    return run_design_bench(
        build,
        args,
        fields=("kernel", "objective", "tiny", "target_length", "binder_length", "designs", "recycling_steps"),
        extra=lambda loss: {
            "precision": loss.trunk_precision,
            "sampler_precision": loss.sampler_precision,
            "atoms": loss.features.capacity,
            "sampling_steps": args.sampling_steps if args.objective == "sampled" else None,
        },
    )


def main() -> None:
    print(json.dumps(run_one(parse_args())))


if __name__ == "__main__":
    main()
