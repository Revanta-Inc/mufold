import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.evoformer import OuterProductMean, Transition, TriangleMultiplication
from mufold.models.alphafold2.model.heads import DistogramHead
from mufold.models.alphafold2.model.template import TemplateEmbedding, TemplateEmbeddingMultimer
from mufold.models.alphafold2.tests.parity import build, compare, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import randomize_tree


def test_transition_ignores_mask():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer.msa_transition
    module = randomize_tree(Transition(cfg, 16, key=jax.random.key(0)), jax.random.key(1))
    rng = np.random.default_rng(2)
    act = jnp.asarray(rng.normal(size=(4, 6, 16)), jnp.float32)
    mask = jnp.ones((4, 6), jnp.float32).at[2:, 4:].set(0.0)
    out = module(act, mask)
    assert (np.abs(np.asarray(out)[np.asarray(mask) == 0]).max(axis=-1) > 1e-3).all()
    np.testing.assert_array_equal(out, module(act, None))


def test_outer_product_mean_uncovered_pair_is_bias_over_epsilon():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer.outer_product_mean
    module = randomize_tree(OuterProductMean(cfg, 16, 12, key=jax.random.key(0)), jax.random.key(3))
    rng = np.random.default_rng(4)
    act = jnp.asarray(rng.normal(size=(4, 6, 16)), jnp.float32)
    mask = jnp.ones((4, 6), jnp.float32).at[:, 4:].set(0.0)
    uncovered = np.einsum("si,sj->ij", np.asarray(mask), np.asarray(mask)) == 0
    assert uncovered.any()
    expected = np.broadcast_to(np.asarray(module.output_b) / np.float32(1e-3), (6, 6, 12))
    out = np.asarray(module(act, mask))
    np.testing.assert_allclose(out[uncovered], expected[uncovered], atol=0.0, rtol=1e-6)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("outgoing", [True, False])
def test_shared_triangle_update_matches_module(fused: bool, outgoing: bool, on_cpu):
    preset = "model_1_multimer_v3" if fused else "model_1_ptm"
    direction = "outgoing" if outgoing else "incoming"
    cfg = model_config(preset).model.embeddings_and_evoformer.evoformer[f"triangle_multiplication_{direction}"]
    cfg = cfg.replace({"num_intermediate_channel": 8})
    module = randomize_tree(TriangleMultiplication(cfg, 16, key=jax.random.key(0)), jax.random.key(10))
    assert module.fused == fused
    assert module.outgoing == outgoing
    rng = np.random.default_rng(20)
    act = jnp.asarray(rng.normal(size=(6, 6, 16)), jnp.float32)
    mask = jnp.ones((6, 6), jnp.float32).at[4:, :].set(0.0).at[:, 4:].set(0.0)
    expected = module(act, mask, kernel="xla")
    shared = module.shared_update(act, mask, kernel="xla")
    np.testing.assert_allclose(np.asarray(shared), np.asarray(expected), atol=1e-6, rtol=1e-6)


def test_distogram_head_is_symmetric():
    head = DistogramHead(model_config("model_1_ptm").model.heads.distogram, 16, key=jax.random.key(0))
    pair = jax.random.normal(jax.random.key(1), (6, 6, 16), jnp.float32)
    logits = np.asarray(randomize_tree(head, jax.random.key(2))({"pair": pair})["logits"])
    assert logits.any()
    np.testing.assert_array_equal(logits, np.swapaxes(logits, 0, 1))


def test_template_embedding_without_templates_is_zero():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.template.replace(
        {
            "attention.num_head": 2,
            "attention.key_dim": 16,
            "attention.value_dim": 16,
            "template_pair_stack.num_block": 1,
            "template_pair_stack.triangle_attention_starting_node.num_head": 2,
            "template_pair_stack.triangle_attention_ending_node.num_head": 2,
            "template_pair_stack.triangle_multiplication_outgoing.num_intermediate_channel": 8,
            "template_pair_stack.triangle_multiplication_incoming.num_intermediate_channel": 8,
        }
    )
    module = TemplateEmbedding(cfg, 16, key=jax.random.key(0))
    n_templ, n_res = 2, 5
    batch = {
        "template_aatype": jnp.zeros((n_templ, n_res), jnp.int32),
        "template_pseudo_beta": jnp.zeros((n_templ, n_res, 3), jnp.float32),
        "template_pseudo_beta_mask": jnp.zeros((n_templ, n_res), jnp.float32),
        "template_all_atom_masks": jnp.zeros((n_templ, n_res, 37), jnp.float32),
        "template_mask": jnp.zeros((n_templ,), jnp.float32),
    }
    query = jax.random.normal(jax.random.key(1), (n_res, n_res, 16), jnp.float32)
    mask_2d = jnp.ones((n_res, n_res), jnp.float32)
    out = module(query, batch, mask_2d)
    assert float(jnp.abs(out).max()) == 0.0


@pytest.mark.parametrize(
    ("name", "cls", "masks"),
    [
        ("template_embedding", TemplateEmbedding, ("mask_2d",)),
        ("template_multimer_embedding", TemplateEmbeddingMultimer, ("padding_mask_2d", "multichain_mask_2d")),
    ],
)
def test_template_embedding_matches_reference(name: str, cls, masks: tuple[str, ...]):
    f = load_fixture("modules", name)
    cfg = model_config(f.meta["preset"]).model.embeddings_and_evoformer.template
    module = build(lambda key: cls(cfg, 128, key=key), f)
    x = f.jnp_inputs
    batch = {k: v for k, v in x.items() if k.startswith("template_")}
    compare(module(x["query"], batch, *(x[k] for k in masks)), f.outputs, atol=1e-5, rtol=1e-6)
