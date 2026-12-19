"""Time batched Boltz-2 sequence-design gradients."""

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
    # The Karras schedule divides by steps - 1.
    return design_bench_parser(
        __doc__,
        kernels=KERNELS,
        objectives=OBJECTIVES,
        precision=True,
        recycling_steps=0,
        sampling_steps=2,
    ).parse_args(argv)


def tiny_config() -> Any:
    from mufold.models.boltz2.config import (
        Boltz2Config,
        ConfidenceConfig,
        Dims,
        EmbedderConfig,
        MSAConfig,
        PairformerConfig,
        ScoreModelConfig,
        TemplateConfig,
    )

    def pairformer(blocks: int) -> PairformerConfig:
        return PairformerConfig(num_blocks=blocks, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2)

    return Boltz2Config(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        embedder=EmbedderConfig(atom_encoder_depth=1, atom_encoder_heads=2),
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=pairformer(2),
        template=TemplateConfig(template_dim=8, template_blocks=1),
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
        confidence=ConfidenceConfig(pairformer=pairformer(1)),
    )


def random_model(config: Any, key: Any) -> Any:
    import equinox as eqx
    import jax.numpy as jnp

    from mufold.models.boltz2.inference import prepare
    from mufold.models.boltz2.model.boltz2 import Boltz2
    from mufold.models.boltz2.model.trunk import torch_linspace

    model = random_model_tree(Boltz2, config, key=key)
    c = config.confidence
    edges = jnp.asarray(torch_linspace(2.0, c.max_dist, c.num_dist_bins - 1))
    return prepare(eqx.tree_at(lambda m: m.confidence_module.boundaries, model, edges))


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold.models.boltz2.config import boltz2_conf
    from mufold.models.boltz2.data.features import features_for_job
    from mufold.models.boltz2.design import BoltzDesignLoss
    from mufold.models.boltz2.model.encoders import token_atom_features

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = random_model(tiny_config() if args.tiny else boltz2_conf(), k_model)
    job = synthetic_design_job(args.binder_length, args.target_length, args.seed)
    feats = features_for_job(job).features
    feats = feats | token_atom_features(feats)
    asym = np.asarray(feats["asym_id"])
    real = np.asarray(feats["token_pad_mask"]) > 0
    loss = BoltzDesignLoss(
        model,
        feats,
        np.flatnonzero(real & (asym == 0)),
        output_loss=design_objective(args.objective),
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
    )
    x, keys = design_inputs(k_x, args.designs, args.binder_length, args.seed)
    return loss, x, keys


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    return run_design_bench(
        build,
        args,
        fields=(
            "kernel",
            "objective",
            "precision",
            "tiny",
            "target_length",
            "binder_length",
            "designs",
            "recycling_steps",
            "sampling_steps",
        ),
    )


def main() -> None:
    print(json.dumps(run_one(parse_args())))


if __name__ == "__main__":
    main()
