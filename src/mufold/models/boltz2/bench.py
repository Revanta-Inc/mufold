"""Time batched Boltz-2 sequence-design gradients."""

import argparse
import json
from typing import Any

import numpy as np

KERNELS = ("xla", "auto", "cueq", "highpairformer")
OBJECTIVES = ("contact", "confidence")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from mufold.nn.precision import default_precision

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=KERNELS, default="xla")
    parser.add_argument("--objective", choices=OBJECTIVES, default="contact")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default=default_precision(non_mlx="fp32"),
        help="the trunk's precision",
    )
    parser.add_argument("--tiny", action="store_true", help="a tiny model (a smoke test of this script)")
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    parser.add_argument("--recycling-steps", type=int, default=0)
    # The Karras schedule divides by steps - 1.
    parser.add_argument("--sampling-steps", type=int, default=2)
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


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
    import jax
    import jax.numpy as jnp

    from mufold.models.boltz2.inference import prepare
    from mufold.models.boltz2.model.boltz2 import Boltz2
    from mufold.models.boltz2.model.trunk import torch_linspace

    shape = eqx.filter_eval_shape(Boltz2, config, key=key)
    leaves, structure = jax.tree.flatten(shape)
    keys = jax.random.split(key, len(leaves))
    filled = [
        (1.0 / max(1, leaf.shape[-1]) ** 0.5 + 0.3 * (len(leaf.shape) == 1)) * jax.random.normal(k, leaf.shape)
        if isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.floating)
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    model = jax.tree.unflatten(structure, filled)
    c = config.confidence
    edges = jnp.asarray(torch_linspace(2.0, c.max_dist, c.num_dist_bins - 1))
    return prepare(eqx.tree_at(lambda m: m.confidence_module.boundaries, model, edges))


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold import Job, Protein
    from mufold.alphabet import AMINO_ACIDS
    from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PLDDTLoss, WithinBinderContact
    from mufold.models.boltz2.config import boltz2_conf
    from mufold.models.boltz2.data.features import features_for_job
    from mufold.models.boltz2.design import BoltzDesignLoss
    from mufold.models.boltz2.model.encoders import token_atom_features

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = random_model(tiny_config() if args.tiny else boltz2_conf(), k_model)
    rng = np.random.default_rng(args.seed)
    target = "".join(rng.choice(list(AMINO_ACIDS), args.target_length))
    job = Job("bench", [Protein("G" * args.binder_length, ids="B"), Protein(target, ids="T")])
    feats = features_for_job(job).features
    feats = feats | token_atom_features(feats)
    asym = np.asarray(feats["asym_id"])
    real = np.asarray(feats["token_pad_mask"]) > 0
    objective = (
        BinderTargetContact() + WithinBinderContact()
        if args.objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    loss = BoltzDesignLoss(
        model,
        feats,
        np.flatnonzero(real & (asym == 0)),
        output_loss=objective,
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
    )
    x = jax.nn.softmax(jax.random.normal(k_x, (args.designs, args.binder_length, 20)))
    return loss, x, jax.random.split(jax.random.key(args.seed + 1), args.designs)


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    from mufold.benchmark import time_design_step

    _, report = time_design_step(lambda: build(args), runs=args.runs, cache_dir=args.cache_dir)
    return {
        "kernel": args.kernel,
        "objective": args.objective,
        "precision": args.precision,
        "tiny": args.tiny,
        "target_length": args.target_length,
        "binder_length": args.binder_length,
        "designs": args.designs,
        "recycling_steps": args.recycling_steps,
        "sampling_steps": args.sampling_steps,
    } | report


def main() -> None:
    print(json.dumps(run_one(parse_args())))


if __name__ == "__main__":
    main()
