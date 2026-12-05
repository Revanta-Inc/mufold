"""Compare cold, warm-cache, and steady-state design-gradient timings across kernels and precisions."""

import argparse
import json
import os
import statistics
import time
from typing import Any

import numpy as np

from mufold.benchmark import sweep as sweep_benchmark

KERNELS = ("xla", "cueq", "highpairformer")
OBJECTIVES = ("contact", "confidence")
VARIANTS = {"fp32": "fp32", "bf16": "bf16"}  # name -> trunk precision


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from mufold.nn.precision import default_precision

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("protenix2", "mol1"), default="protenix2")
    parser.add_argument("--sweep", action="store_true", help="every kernel, objective and variant, cold then warm")
    parser.add_argument("--kernel", choices=(*KERNELS, "auto"), default="xla")
    parser.add_argument("--kernels", default=",".join(KERNELS), help="--sweep: comma-separated kernels")
    parser.add_argument("--objective", choices=OBJECTIVES, default="contact")
    parser.add_argument("--objectives", default=",".join(OBJECTIVES), help="--sweep: comma-separated objectives")
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default=default_precision(non_mlx="fp32"),
        help="the trunk's precision",
    )
    parser.add_argument("--variants", default=",".join(VARIANTS), help="--sweep: comma-separated of fp32,bf16")
    parser.add_argument("--tiny", action="store_true", help="a tiny model (a smoke test of this script)")
    parser.add_argument("--released", action="store_true", help="load the selected model's released weights")
    parser.add_argument(
        "--compare-precision", action="store_true", help="fp32 against bf16 gradients (cosine), same inputs"
    )
    parser.add_argument("--compare-kernels", action="store_true", help="XLA against highpairformer gradients")
    parser.add_argument("--target-length", type=int, default=150)
    parser.add_argument("--binder-length", type=int, default=100)
    parser.add_argument("--designs", type=int, default=1, help="designs per step (the leading axis of [B, L, 20])")
    parser.add_argument(
        "--microbatch", type=int, default=None, help="designs differentiated at once (default: the loss's, one)"
    )
    parser.add_argument("--recycling-steps", type=int, default=1)
    parser.add_argument("--sampling-steps", type=int, default=1)
    parser.add_argument("--no-remat", action="store_true")
    parser.add_argument("--full-recycling-gradient", action="store_true", help="differentiate every recycle")
    parser.add_argument("--runs", type=int, default=5, help="steady-state calls to time")
    parser.add_argument(
        "--transition-budget", type=int, default=None, help="bytes per transition row chunk (0: unchunked)"
    )
    parser.add_argument("--breakdown", action="store_true", help="time each trunk component's forward and backward")
    parser.add_argument("--cache-dir", default=None, help="JAX compilation cache directory (this process)")
    parser.add_argument("--profile-dir", default=None, help="record one steady design step's JAX profile")
    parser.add_argument("--triton-cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def random_model(tiny: bool, key: Any, *, model: str = "protenix2") -> Any:
    import equinox as eqx
    import jax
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
    shape = eqx.filter_eval_shape(Protenix, config, key=key)
    bins = (shape.confidence_head.lower_bins, shape.confidence_head.upper_bins)
    leaves, structure = jax.tree.flatten(shape)
    keys = jax.random.split(key, len(leaves))
    filled = [
        (1.0 / max(1, leaf.shape[-1]) ** 0.5 + 0.3 * (len(leaf.shape) == 1)) * jax.random.normal(k, leaf.shape)
        if isinstance(leaf, jax.ShapeDtypeStruct) and jnp.issubdtype(leaf.dtype, jnp.floating)
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    model = jax.tree.unflatten(structure, filled)
    lower = jnp.arange(3.25, 52.0, 1.25)
    upper = jnp.concatenate([lower[1:], jnp.array([1e6])])
    assert lower.shape == bins[0].shape
    model = eqx.tree_at(lambda m: (m.confidence_head.lower_bins, m.confidence_head.upper_bins), model, (lower, upper))
    return prepare(model)


def build(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    import jax

    if args.transition_budget is not None:
        from mufold.nn.alphafold3 import transition

        transition.INTERMEDIATE_BUDGET = args.transition_budget or 1 << 62

    from mufold import Job, Protein
    from mufold.alphabet import AMINO_ACIDS
    from mufold.design import BinderTargetContact, BinderTargetPAE, IPTMLoss, PLDDTLoss, WithinBinderContact
    from mufold.design.evaluation import Unset
    from mufold.models.protenix2.design import ProtenixDesignLoss
    from mufold.models.protenix2.design_features import ProtenixDesignFeatures

    if args.model == "mol1":
        from mufold.models.mol1.data import features_for_job
        from mufold.models.mol1.inference import load_model
    else:
        from mufold.models.protenix2.data import features_for_job
        from mufold.models.protenix2.inference import load_model

    key = jax.random.key(args.seed)
    k_model, k_x = jax.random.split(key)
    if args.released:
        model = load_model().result()
    else:
        model = random_model(args.tiny, k_model, model=args.model)
    rng = np.random.default_rng(args.seed)
    target = "".join(rng.choice(list(AMINO_ACIDS), args.target_length))
    job = features_for_job(Job("bench", (Protein("G" * args.binder_length), Protein(target))), ref_pos_augment=False)
    rows = np.flatnonzero(np.asarray(job.features["asym_id"]) == 0)
    features = ProtenixDesignFeatures(job, rows)
    objective = (
        BinderTargetContact() + WithinBinderContact()
        if args.objective == "contact"
        else PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    )
    loss = ProtenixDesignLoss(
        model,
        features,
        output_loss=objective,
        kernel=args.kernel,
        trunk_precision=args.precision,
        remat=not args.no_remat,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        num_samples=1,
        batch_size=Unset.DEFAULT if args.microbatch is None else args.microbatch,
        stop_recycling_gradient=not args.full_recycling_gradient,
    )
    x = jax.nn.softmax(jax.random.normal(k_x, (args.designs, args.binder_length, 20)))
    return loss, x, jax.random.split(jax.random.key(args.seed + 1), args.designs)


def run_one(args: argparse.Namespace) -> dict[str, Any]:
    from mufold.benchmark import time_design_step

    _, report = time_design_step(
        lambda: build(args), runs=args.runs, cache_dir=args.cache_dir, profile_dir=args.profile_dir
    )
    return {
        "model": args.model,
        "kernel": args.kernel,
        "objective": args.objective,
        "precision": args.precision,
        "target_length": args.target_length,
        "binder_length": args.binder_length,
        "designs": args.designs,
        "recycling_steps": args.recycling_steps,
        "sampling_steps": args.sampling_steps,
    } | report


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
    kernels = {"trimul_kernel": kernel, "triatt_kernel": kernel}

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
    s = s.astype(jnp.float32 if c.fp32_single or dtype is None else dtype)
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
        *("--model", args.model),
        *("--target-length", str(args.target_length)),
        *("--binder-length", str(args.binder_length)),
        *("--designs", str(args.designs)),
        *("--recycling-steps", str(args.recycling_steps)),
        *("--sampling-steps", str(args.sampling_steps)),
        *("--runs", str(args.runs)),
        *("--seed", str(args.seed)),
    ]
    if args.transition_budget is not None:
        forwarded += ["--transition-budget", str(args.transition_budget)]
    for flag, on in (("--no-remat", args.no_remat), ("--tiny", args.tiny), ("--released", args.released)):
        if on:
            forwarded.append(flag)
    if args.full_recycling_gradient:
        forwarded.append("--full-recycling-gradient")
    if args.microbatch is not None:
        forwarded += ["--microbatch", str(args.microbatch)]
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
