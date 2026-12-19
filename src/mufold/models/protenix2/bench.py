"""Compare cold, warm-cache, and steady-state design-gradient timings across kernels and precisions."""

import argparse
import json
import os
import statistics
import time
from typing import Any

import numpy as np

from mufold.benchmark import (
    common_sweep_args,
    design_bench_parser,
    design_inputs,
    design_objective,
    random_model_tree,
    run_design_bench,
    synthetic_design_job,
)
from mufold.benchmark import sweep as sweep_benchmark

KERNELS = ("xla", "highpairformer")
OBJECTIVES = ("contact", "confidence")
VARIANTS = {"fp32": "fp32", "bf16": "bf16"}  # name -> trunk precision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = design_bench_parser(
        __doc__,
        kernels=(*KERNELS, "auto"),
        objectives=OBJECTIVES,
        precision=True,
        microbatch=True,
        microbatch_default=None,
        microbatch_help="designs differentiated at once (default: the loss's, one)",
        recycling_steps=1,
        sampling_steps=1,
        sweep_kernels=KERNELS,
        sweep_variants=tuple(VARIANTS),
        sweep_help="every kernel, objective and variant, cold then warm",
        triton_cache_dir=True,
    )
    parser.add_argument("--model", choices=("protenix2", "mol1"), default="protenix2")
    parser.add_argument("--released", action="store_true", help="load the selected model's released weights")
    parser.add_argument(
        "--compare-precision", action="store_true", help="fp32 against bf16 gradients (cosine), same inputs"
    )
    parser.add_argument("--compare-kernels", action="store_true", help="XLA against highpairformer gradients")
    parser.add_argument("--full-recycling-gradient", action="store_true", help="differentiate every recycle")
    parser.add_argument(
        "--transition-budget", type=int, default=None, help="bytes per transition row chunk (0: unchunked)"
    )
    parser.add_argument("--breakdown", action="store_true", help="time each trunk component's forward and backward")
    parser.add_argument("--profile-dir", default=None, help="record one steady design step's JAX profile")
    return parser.parse_args(argv)


def random_model(tiny: bool, key: Any, *, model: str = "protenix2") -> Any:
    import equinox as eqx
    import jax.numpy as jnp

    from mufold.models.protenix2.inference import prepare
    from mufold.models.protenix2.model.protenix import Protenix

    if model == "mol1":
        from mufold.models.mol1.config import mol1_base
        from mufold.models.mol1.tests._fixtures import TINY

        config = TINY if tiny else mol1_base()
    else:
        from mufold.models.protenix2.config import protenix_v2
        from mufold.models.protenix2.tests._tiny import TINY

        config = TINY if tiny else protenix_v2()
    net = random_model_tree(Protenix, config, key=key)
    lower = jnp.arange(3.25, 52.0, 1.25)
    upper = jnp.concatenate([lower[1:], jnp.array([1e6])])
    assert lower.shape == net.confidence_head.lower_bins.shape
    net = eqx.tree_at(lambda m: (m.confidence_head.lower_bins, m.confidence_head.upper_bins), net, (lower, upper))
    return prepare(net)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    if args.transition_budget is not None:
        from mufold.nn.alphafold3 import transition

        transition.INTERMEDIATE_BUDGET = args.transition_budget or 1 << 62

    from mufold.design.evaluation import Unset
    from mufold.models.protenix2.design import ProtenixDesignLoss
    from mufold.models.protenix2.design_features import ProtenixDesignFeatures

    if args.model == "mol1":
        from mufold.models.mol1.data import features_for_job
        from mufold.models.mol1.inference import load_model
    else:
        from mufold.models.protenix2.data import features_for_job
        from mufold.models.protenix2.inference import load_model

    k_model, k_x = jax.random.split(jax.random.key(args.seed))
    model = load_model().result() if args.released else random_model(args.tiny, k_model, model=args.model)
    job = features_for_job(
        synthetic_design_job(args.binder_length, args.target_length, args.seed, ids=None),
        ref_pos_augment=False,
    )
    rows = np.flatnonzero(np.asarray(job.features["asym_id"]) == 0)
    loss = ProtenixDesignLoss(
        model,
        ProtenixDesignFeatures(job, rows),
        output_loss=design_objective(args.objective),
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=Unset.DEFAULT if args.microbatch is None else args.microbatch,
        stop_recycling_gradient=not args.full_recycling_gradient,
    )
    x, keys = design_inputs(k_x, args.designs, args.binder_length, args.seed)
    return loss, x, keys


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    return run_design_bench(
        build,
        args,
        fields=(
            "model",
            "kernel",
            "objective",
            "precision",
            "target_length",
            "binder_length",
            "designs",
            "recycling_steps",
            "sampling_steps",
        ),
        profile_dir=args.profile_dir,
    )


def breakdown(args: argparse.Namespace) -> dict[str, Any]:
    """Forward and backward (a gradient of each output's sum) of each component, at the step's shapes."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from mufold.models.protenix2.model.protenix import draw_trunk, key_mask_bias, pair_mask
    from mufold.nn.precision import autocast
    from mufold.nn.scan import Grouped

    loss, x, keys = build(args)
    model, kernel = loss.model, args.kernel
    f = loss.features(x[0])
    from mufold.nn.precision import precision_dtype

    dtype = precision_dtype(args.precision)
    remat = not args.no_remat
    n = f["restype"].shape[0]
    c = model.config
    rng = jax.random.key(3)
    s = jax.random.normal(rng, (n, c.c_s))
    s_inputs = jax.random.normal(rng, (n, c.c_s_inputs))
    z = jax.random.normal(rng, (n, n, c.c_z))
    pairs = None if np.all(f["token_mask"]) else pair_mask(f["token_mask"])
    bias = None if pairs is None else key_mask_bias(f["token_mask"])
    kernels = {"trimul_kernel": kernel, "triattn_kernel": kernel}

    def median(step: Any, *inputs: Any) -> float:
        jax.block_until_ready(step(*inputs))
        times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            jax.block_until_ready(step(*inputs))
            times.append(time.perf_counter() - t0)
        return round(statistics.median(times), 4)

    def timed(name: str, fn: Any, *inputs: Any, module: Any = None) -> tuple[str, dict[str, float]]:
        module = model if module is None else module

        def total(m: Any, data: Any, *a: Any) -> Any:
            with autocast(None if name == "confidence_head" else dtype):
                out = fn(m, data, *a)
            return sum(jnp.sum(leaf.astype(jnp.float32)) for leaf in jax.tree.leaves(out))

        forward = median(eqx.filter_jit(total), module, data, *inputs)
        gradient = jax.value_and_grad(total, argnums=tuple(range(2, 2 + len(inputs))))
        both = median(eqx.filter_jit(gradient), module, data, *inputs)
        return name, {"forward": forward, "forward_backward": both}

    templates = model.template_features(f)
    msa = model.msa_module.embed_msa(f["msa"], f["has_deletion"][..., None], f["deletion_value"][..., None], s_inputs)
    rows = draw_trunk(rng, c, f["msa_row_mask"], n_cycle=1, mc_dropout=False, msa_sampling=False).msa_rows[0]
    msa_mask = (rows[:, None] & f["token_mask"][None, :]).astype(jnp.float32)
    coords = jax.random.normal(rng, (f["ref_pos"].shape[0], 3)) * 10
    # Match the design trunk's actual residual and mask dtypes in each component.
    s = s.astype(jnp.float32)
    z = z.astype(jnp.float32 if dtype is None else dtype)
    msa = msa.astype(jnp.float32 if dtype is None else dtype)
    data = f | {
        "_templates": templates,
        "_pairs": None if pairs is None else pairs.astype(z.dtype),
        "_bias": bias,
        "_msa_mask": msa_mask.astype(z.dtype),
        "_s_inputs": s_inputs,
        "_coords": coords,
    }
    results = dict(
        [
            timed("input_embedder", lambda m, f, r: m.embed_inputs(f | {"restype": r}), f["restype"]),
            timed(
                "template_embedder",
                lambda m, f, z: m.template_embedder(
                    f["_templates"],
                    z,
                    f["_pairs"],
                    multiplicity=f.get("template_multiplicity"),
                    remat=remat,
                    **kernels,
                ),
                z,
            ),
            timed(
                "msa_module",
                lambda net, f, z, m: net.msa_module(
                    m,
                    z,
                    f["_pairs"],
                    msa_mask=f["_msa_mask"],
                    token_mask=f["token_mask"],
                    remat=remat,
                    **kernels,
                ),
                z,
                msa,
            ),
            timed(
                "pairformer_48",
                lambda m, f, s, z: m.pairformer_stack(
                    s, z, f["_pairs"], extra_attn_bias=f["_bias"], remat=remat, **kernels
                ),
                s,
                z,
            ),
            timed(
                "confidence_head",
                lambda m, f, s, z: m.confidence_head.score(
                    *m.confidence_head.condition(f["_s_inputs"], s.astype(jnp.float32), z.astype(jnp.float32)),
                    f["_coords"][f["rep_atom_idx"]],
                    f["atom_to_token_idx"],
                    f["atom_to_tokatom_idx"],
                    remat=remat,
                    **kernels,
                ),
                s,
                z,
            ),
        ]
    )
    blocks = model.pairformer_stack.blocks
    groups = blocks.groups if isinstance(blocks, Grouped) else (blocks,)
    for group in groups:
        block = eqx.combine(jax.tree.map(lambda p: p[0], group.params), group.static)
        transition = block.pair_transition.with_stacked_ab()
        width = transition.layernorm1.weight.shape[0]
        pair = jax.random.normal(rng, (n, n, width)).astype(z.dtype)
        results |= dict(
            [
                timed(
                    f"pair_transition_{width}",
                    lambda t, f, z: t(z, kernel=kernel, residual=True),
                    pair,
                    module=transition,
                ),
                timed(
                    f"triangle_update_{width}",
                    lambda b, f, z: b.tri_mul_out(z, f["_pairs"], kernel=kernel),
                    pair,
                    module=block,
                ),
            ]
        )
    # The complete trunk with the requested recycles, followed by the whole step.
    from mufold.design.optimizers import batch_value_and_grad

    results |= dict(
        [timed("trunk_pass", lambda loss, f, p: loss.trunk(p, key=jax.random.key(0))[1], x[0], module=loss)]
    )
    results["design_step"] = {"forward_backward": median(lambda: batch_value_and_grad(loss, x, keys))}
    return {
        "model": args.model,
        "kernel": kernel,
        "precision": args.precision,
        "remat": remat,
        "n_token": n,
        "seconds": results,
    }


def compare_steps(args: argparse.Namespace, field: str, variants: tuple[str, str]) -> dict[str, Any]:
    """Compare the same step's loss and gradient across precisions or kernel backends."""
    import jax

    from mufold.design.optimizers import batch_value_and_grad

    out: dict[str, Any] = {
        "model": args.model,
        "objective": args.objective,
        "released": args.released,
        "kernel": args.kernel,
        "precision": args.precision,
        "comparison": field,
        "variants": variants,
    }
    grads = {}
    for variant in variants:
        loss, x, keys = build(_with(args, **{field: variant}))
        (values, _), grad = batch_value_and_grad(loss, x, keys)
        jax.block_until_ready(grad)
        gradient = np.asarray(grad, np.float64)
        # Match the design benchmark's per-position simplex projection.
        gradient = gradient - gradient.mean(axis=-1, keepdims=True)
        grads[variant] = gradient.reshape(len(gradient), -1)
        out[f"loss_{variant}"] = [float(v) for v in np.asarray(values)]
    a, b = (grads[name] for name in variants)
    cosine = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    out["gradient_cosine"] = [float(c) for c in cosine]
    out["gradient_norm_ratio"] = [float(r) for r in np.linalg.norm(b, axis=-1) / np.linalg.norm(a, axis=-1)]
    return out


def _with(args: argparse.Namespace, **changes: Any) -> argparse.Namespace:
    copy = argparse.Namespace(**vars(args))
    vars(copy).update(changes)
    return copy


def sweep(args: argparse.Namespace) -> None:
    forwarded = [
        *common_sweep_args(args),
        *("--model", args.model),
        *(("--transition-budget", str(args.transition_budget)) if args.transition_budget is not None else ()),
        *(("--released",) if args.released else ()),
        *(("--full-recycling-gradient",) if args.full_recycling_gradient else ()),
    ]
    sweep_benchmark(
        "mufold.models.protenix2.bench",
        args,
        forwarded=forwarded,
        variants={name: ["--precision", precision] for name, precision in VARIANTS.items()},
        baseline="fp32",
    )


def main() -> None:
    args = parse_args()
    if args.triton_cache_dir:
        os.environ["TRITON_CACHE_DIR"] = args.triton_cache_dir
    if args.sweep:
        sweep(args)
    elif args.breakdown:
        print(json.dumps(breakdown(args)))
    elif args.compare_precision:
        print(json.dumps(compare_steps(args, "precision", ("fp32", "bf16"))))
    elif args.compare_kernels:
        print(json.dumps(compare_steps(args, "kernel", ("xla", "highpairformer"))))
    else:
        print(json.dumps(run_one(args)))


if __name__ == "__main__":
    main()
