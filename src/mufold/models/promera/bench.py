"""Time batched Promera sequence-design gradients."""

import argparse
import json
from typing import Any

import numpy as np

KERNELS = ("xla", "auto", "highpairformer")
OBJECTIVES = ("contact", "confidence")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=KERNELS, default="xla", help="the trunk and confidence triangles")
    parser.add_argument("--objective", choices=OBJECTIVES, default="contact")
    parser.add_argument("--tiny", action="store_true", help="a tiny model (a smoke test of this script)")
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    parser.add_argument("--microbatch", type=int, default=1, help="designs differentiated at once (0: all)")
    parser.add_argument("--recycling-steps", type=int, default=0)
    parser.add_argument("--sampling-steps", type=int, default=1)
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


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
    import jax
    import jax.numpy as jnp

    from mufold.models.promera.config import promera_2606
    from mufold.models.promera.inference import prepare
    from mufold.models.promera.model.promera import PromeraModel

    config = tiny_config() if tiny else promera_2606()
    shape = eqx.filter_eval_shape(PromeraModel, config, key=key)
    leaves, structure = jax.tree.flatten(shape)
    keys = jax.random.split(key, len(leaves))
    filled = [
        (1.0 / max(1, leaf.shape[-1]) ** 0.5 + 0.3 * (len(leaf.shape) == 1)) * jax.random.normal(k, leaf.shape)
        if isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.floating)
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    model = jax.tree.unflatten(structure, filled)
    bins = jnp.linspace(2, config.max_dist, config.num_dist_bins - 1)
    model = eqx.tree_at(lambda m: (m.sm_confidence_module.boundaries, m.contact_module.boundaries), model, (bins, bins))
    return prepare(model)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    from mufold import Assembly, Protein
    from mufold.alphabet import AMINO_ACIDS
    from mufold.design import (
        BinderTargetContact,
        BinderTargetPAE,
        EvaluationOptions,
        IPTMLoss,
        PLDDTLoss,
        WithinBinderContact,
    )
    from mufold.models.promera.data import features_for_job
    from mufold.models.promera.design import PromeraDesignLoss
    from mufold.models.promera.design_features import PromeraDesignFeatures

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = random_model(args.tiny, k_model)
    rng = np.random.default_rng(args.seed)
    target = "".join(rng.choice(list(AMINO_ACIDS), args.target_length))
    job = Assembly(
        [
            Protein("G" * args.binder_length, ids="B", unpaired_msa=""),
            Protein(target, ids="T", unpaired_msa=""),
        ],
        name="bench",
    )
    built = features_for_job(job, rng=np.random.RandomState(args.seed))
    rows = np.flatnonzero(np.asarray(built.features["asym_id"]) == 0)
    features = PromeraDesignFeatures(built.features, rows, atom_names=built.host["ref_atom_name"])
    objective = (
        BinderTargetContact() + WithinBinderContact()
        if args.objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    loss = PromeraDesignLoss(
        model,
        features,
        output_loss=objective,
        kernel=args.kernel,
        evaluation=EvaluationOptions(
            recycling_steps=args.recycling_steps,
            sampling_steps=args.sampling_steps,
            num_samples=1,
            batch_size=args.microbatch or None,
            remat=not args.no_remat,
        ),
    )
    x = jax.nn.softmax(jax.random.normal(k_x, (args.designs, args.binder_length, 20)))
    return loss, x, jax.random.split(jax.random.key(args.seed + 1), args.designs)


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    from mufold.benchmark import time_design_step

    _, report = time_design_step(lambda: build(args), runs=args.runs, cache_dir=args.cache_dir)
    return {
        "kernel": args.kernel,
        "objective": args.objective,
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
