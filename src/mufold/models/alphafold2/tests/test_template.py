from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mufold.models.alphafold2.model.template import (
    SingleTemplateEmbedding,
    TemplateEmbedding,
    TemplateEmbeddingIteration,
    TemplateEmbeddingMultimer,
    TemplatePairStack,
)
from mufold.models.alphafold2.tests.parity import assert_close, build, load_fixture, parity
from mufold.tests._fixtures import highest_precision as highest_precision

TOL: dict[str, Any] = {"atol": 1e-5, "rtol": 1e-6}
MONOMER_KEYS = (
    "template_aatype",
    "template_pseudo_beta",
    "template_pseudo_beta_mask",
    "template_all_atom_masks",
)


def _template_config(f):
    return f.config.model.embeddings_and_evoformer.template


@parity("template_pair_stack")
def test_template_pair_stack():
    f = load_fixture("template_pair_stack")
    tc = _template_config(f)
    module = build(lambda key: TemplatePairStack(tc.template_pair_stack, 64, key=key), f)
    out = module(f.inputs["pair_act"], f.inputs["pair_mask"], kernel="xla")
    assert_close(out, f.output, **TOL)


@parity("template_single_embedding")
def test_template_single_embedding():
    f = load_fixture("template_single_embedding")
    module = build(lambda key: SingleTemplateEmbedding(_template_config(f), key=key), f)
    batch = {k: jnp.asarray(f.inputs[k]) for k in MONOMER_KEYS}
    assert_close(module(batch, f.inputs["mask_2d"]), f.output, **TOL)


@parity("template_embedding")
def test_template_embedding():
    f = load_fixture("template_embedding")
    module = build(lambda key: TemplateEmbedding(_template_config(f), 128, key=key), f)
    batch = {k: jnp.asarray(f.inputs[k]) for k in (*MONOMER_KEYS, "template_mask")}
    assert_close(module(f.inputs["query"], batch, f.inputs["mask_2d"]), f.output, **TOL)


def test_template_embedding_without_templates_is_zero():
    f = load_fixture("template_embedding")
    module = build(lambda key: TemplateEmbedding(_template_config(f), 128, key=key), f)
    batch = {k: jnp.asarray(f.inputs[k]) for k in MONOMER_KEYS}
    batch["template_mask"] = jnp.zeros_like(f.inputs["template_mask"])
    out = module(f.inputs["query"], batch, f.inputs["mask_2d"])
    assert float(jnp.abs(out).max()) == 0.0


@parity("template_multimer_iteration")
def test_template_multimer_iteration():
    f = load_fixture("template_multimer_iteration")
    tc = _template_config(f)
    module = build(lambda key: TemplateEmbeddingIteration(tc.template_pair_stack, 64, key=key), f)
    out = module(f.inputs["act"], f.inputs["pair_mask"], kernel="xla")
    assert_close(out, f.output, **TOL)


@parity("template_multimer_embedding")
def test_template_multimer_embedding():
    f = load_fixture("template_multimer_embedding")
    module = build(lambda key: TemplateEmbeddingMultimer(_template_config(f), 128, key=key), f)
    batch = {
        k: jnp.asarray(f.inputs[k])
        for k in ("template_aatype", "template_all_atom_positions", "template_all_atom_mask")
    }
    out = module(f.inputs["query"], batch, f.inputs["padding_mask_2d"], f.inputs["multichain_mask_2d"])
    assert_close(out, f.output, **TOL)


@parity("template_multimer_embedding_bf16")
def test_template_multimer_embedding_bf16(on_cpu):
    from mufold.models.alphafold2.nn import bfloat16_params

    f = load_fixture("template_multimer_embedding_bf16")
    module = build(lambda key: TemplateEmbeddingMultimer(_template_config(f), 128, key=key), f)
    module = bfloat16_params(module)
    batch = {
        k: jnp.asarray(f.inputs[k])
        for k in ("template_aatype", "template_all_atom_positions", "template_all_atom_mask")
    }
    out = module(
        jnp.asarray(f.inputs["query"], jnp.bfloat16),
        batch,
        jnp.asarray(f.inputs["padding_mask_2d"], jnp.bfloat16),
        jnp.asarray(f.inputs["multichain_mask_2d"], bool),
    )
    assert out.dtype == jnp.bfloat16
    assert_close(out.astype(jnp.float32), f.output, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("model", "scope", "make"),
    [
        (
            "model_1_ptm",
            "alphafold/alphafold_iteration/evoformer/template_embedding",
            lambda cfg, key: TemplateEmbedding(cfg, 128, key=key),
        ),
        (
            "model_1_multimer_v3",
            "alphafold/alphafold_iteration/evoformer/template_embedding",
            lambda cfg, key: TemplateEmbeddingMultimer(cfg, 128, key=key),
        ),
    ],
)
def test_real_checkpoint_loads_strict(model: str, scope: str, make):
    import equinox as eqx
    import tensorferry as tf
    from tensorferry import exists

    from mufold.convert import tree_keys
    from mufold.models.alphafold2.config import model_config
    from mufold.models.alphafold2.nn import haiku_key, load_params
    from mufold.weights import repo_path

    path = repo_path("alphafold2", f"params_{model}.safetensors")
    if not exists(path):
        pytest.skip(f"{path} not converted")
    names = {k for k in tf.index(str(path)) if k.startswith(scope + "/")}
    cfg = model_config(model).model.embeddings_and_evoformer.template
    shaped = eqx.filter_eval_shape(lambda k: make(cfg, k), jax.random.key(0))
    rendered = {k for k, _ in tree_keys(shaped, key_fn=lambda p: haiku_key(p, scope))}
    assert rendered == names
    load_params(shaped, path, scope=scope)
