"""Time batched Promera sequence-design gradients."""

import argparse
import json
from typing import Any

import numpy as np

from mufold.benchmark import (
    design_bench_parser,
    design_inputs,
    design_objective,
    random_model_tree,
    run_design_bench,
    synthetic_design_job,
)

KERNELS = ("xla", "auto", "highpairformer")
OBJECTIVES = ("contact", "confidence")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return design_bench_parser(
        __doc__,
        kernels=KERNELS,
        objectives=OBJECTIVES,
        kernel_help="the trunk and confidence triangles",
        microbatch=True,
        microbatch_default=1,
        microbatch_help="designs differentiated at once (0: all)",
        recycling_steps=0,
        sampling_steps=1,
    ).parse_args(argv)


def tiny_config() -> Any:
    from mufold.models.promera.config import Dims, MSAConfig, PairformerConfig, PromeraConfig, ScoreModelConfig

    return PromeraConfig(
        dims=Dims(atom_s=8, atom_z=4, token_s=32, token_z=16),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=2, num_heads=4, pairwise_head_width=4, pairwise_num_heads=2),
        score_model=ScoreModelConfig(
            dim_fourier=8,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=4,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
        ),
        confidence_pairformer=PairformerConfig(num_blocks=1, num_heads=4, pairwise_head_width=4, pairwise_num_heads=2),
        contact_pairformer=PairformerConfig(num_blocks=0),
    )


def random_model(tiny: bool, key: Any) -> Any:
    import equinox as eqx
    import jax.numpy as jnp

    from mufold.models.promera.config import promera_2606
    from mufold.models.promera.inference import prepare
    from mufold.models.promera.model.promera import PromeraModel

    config = tiny_config() if tiny else promera_2606()
    model = random_model_tree(PromeraModel, config, key=key)
    bins = jnp.linspace(2, config.max_dist, config.num_dist_bins - 1)
    model = eqx.tree_at(lambda m: (m.sm_confidence_module.boundaries, m.contact_module.boundaries), model, (bins, bins))
    return prepare(model)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold.design import EvaluationOptions
    from mufold.models.promera.data import features_for_job
    from mufold.models.promera.design import PromeraDesignLoss
    from mufold.models.promera.design_features import PromeraDesignFeatures

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = random_model(args.tiny, k_model)
    job = synthetic_design_job(args.binder_length, args.target_length, args.seed, unpaired_msa="")
    built = features_for_job(job, rng=np.random.RandomState(args.seed))
    rows = np.flatnonzero(np.asarray(built.features["asym_id"]) == 0)
    features = PromeraDesignFeatures(built.features, rows, atom_names=built.host["ref_atom_name"])
    loss = PromeraDesignLoss(
        model,
        features,
        output_loss=design_objective(args.objective),
        kernel=args.kernel,
        evaluation=EvaluationOptions(
            recycling_steps=args.recycling_steps,
            sampling_steps=args.sampling_steps,
            num_samples=1,
            batch_size=args.microbatch or None,
            remat=not args.no_remat,
        ),
    )
    x, keys = design_inputs(k_x, args.designs, args.binder_length, args.seed)
    return loss, x, keys


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    return run_design_bench(build, args)


def main() -> None:
    print(json.dumps(run_one(parse_args())))


if __name__ == "__main__":
    main()
