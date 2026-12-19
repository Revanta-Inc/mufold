import jax
import jax.numpy as jnp

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.template import TemplateEmbedding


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
