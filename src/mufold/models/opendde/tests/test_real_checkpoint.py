import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
import tensorferry as tf
from tensorferry import exists

from mufold.convert import CheckpointMismatchError, load_weights
from mufold.convert.load import tree_keys
from mufold.models.opendde.config import opendde_v1
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.nn.alphafold3.embedders import relative_position_features
from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.weights import repo_path

WEIGHTS = repo_path("opendde", "opendde.safetensors.index.json")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not exists(WEIGHTS), reason=f"no converted checkpoint at {WEIGHTS}"),
]

TRUNK = {"n_blocks": 48, "n_heads": 16, "c_z": 384, "c_s": 384, "hidden_scale_up": True}
XLA = {"trimul_kernel": "xla", "triattn_kernel": "xla"}


@pytest.fixture(scope="module")
def checkpoint_keys():
    return set(tf.index(str(WEIGHTS)).keys())


@pytest.fixture(scope="module")
def trunk_shape():
    return eqx.filter_eval_shape(PairformerStack, key=jax.random.key(0), **TRUNK)


def test_wrong_prefix_is_reported_rather_than_silently_empty(trunk_shape):
    with pytest.raises(CheckpointMismatchError, match="missing from checkpoint"):
        load_weights(trunk_shape, WEIGHTS, prefix="msa_module")


@pytest.fixture(scope="module")
def model_shape():
    return eqx.filter_eval_shape(OpenDDE, opendde_v1(), key=jax.random.key(0))


def test_whole_model_accounts_for_every_checkpoint_tensor(model_shape, checkpoint_keys):
    assert {name for name, _ in tree_keys(model_shape)} == checkpoint_keys


def test_rank_zero_scalars_survive_the_safetensors_round_trip(model_shape):
    model = load_weights(model_shape, WEIGHTS)
    assert model.structural_token_expander.attn_bias_same_parent.shape == ()
    assert model.structural_token_expander.attn_bias_role_pair_type.shape == (8,)


N_RES, N_ATOM, N_STRUCT = 4, 16, 8


def synthetic_atom_features(atom_to_token_idx):
    keys = jax.random.split(jax.random.key(1), 2)
    n_trunks = -(-N_ATOM // 32)
    return {
        "ref_pos": jax.random.normal(keys[0], (N_ATOM, 3)),
        "ref_charge": jnp.zeros((N_ATOM,)),
        "ref_mask": jnp.ones((N_ATOM,)),
        "ref_element": jax.nn.one_hot(jnp.full(N_ATOM, 6), 128),
        "ref_atom_name_chars": jnp.zeros((N_ATOM, 4, 64)),
        "d_lm": jax.random.normal(keys[1], (n_trunks, 32, 128, 3)),
        "v_lm": jnp.ones((n_trunks, 32, 128, 1)),
        "atom_to_token_idx": atom_to_token_idx,
    }


def synthetic_relp(n):
    idx, zero = jnp.arange(n), jnp.zeros(n, int)
    return relative_position_features(zero, idx, zero, idx, zero)


@pytest.fixture(scope="module")
def loaded_model(model_shape):
    return load_weights(model_shape, WEIGHTS)


def test_full_pipeline_produces_coordinates_and_confidence(loaded_model):
    model = loaded_model
    zero = jnp.zeros(N_RES, int)
    batch = {
        **synthetic_atom_features(jnp.repeat(jnp.arange(N_RES), 4)),
        "restype": jax.nn.one_hot(jnp.arange(N_RES) % 20, 32),
        "profile": jnp.zeros((N_RES, 32)),
        "deletion_mean": jnp.zeros((N_RES, 1)),
        "token_bonds": jnp.zeros((N_RES, N_RES)),
        "relp": synthetic_relp(N_RES),
    }
    trunk = model.embed_trunk(batch, n_token=N_RES, n_cycle=1, **XLA)
    assert trunk.s.shape == (N_RES, 384)
    assert trunk.z.shape == (N_RES, N_RES, 384)
    assert jnp.isfinite(trunk.z).all()

    parent = jnp.repeat(jnp.arange(N_RES), 2)
    structural = {
        "parent_residue_idx": parent,
        "subtoken_role_id": jnp.tile(jnp.array([1, 2]), N_RES),
        "asym_id": zero,
        "structural_polymer_type": jnp.ones(N_STRUCT, int),
        "prev_parent_residue_idx": jnp.repeat(jnp.arange(-1, N_RES - 1), 2),
        "next_parent_residue_idx": jnp.repeat(jnp.concatenate([jnp.arange(1, N_RES), jnp.array([-1])]), 2),
    }
    expanded, attn_bias = model.expand_structural_tokens(trunk, structural, **XLA)
    assert expanded.s.shape == (N_STRUCT, 384)
    assert attn_bias.shape == (N_STRUCT, N_STRUCT)

    struct_batch = {
        **synthetic_atom_features(jnp.repeat(jnp.arange(N_STRUCT), 2)),
        "relp": synthetic_relp(N_STRUCT),
    }
    coords = model.sample_coordinates(
        struct_batch,
        expanded,
        key=jax.random.key(2),
        config=SamplerConfig(num_steps=8, num_samples=2),
        extra_attn_bias=attn_bias,
    )
    assert coords.shape == (2, N_ATOM, 3)
    assert jnp.isfinite(coords).all()
    assert not jnp.allclose(coords[0], coords[1])

    preds = model.confidence_head(
        expanded.s_inputs,
        expanded.s,
        expanded.z,
        coords[0][::2],
        struct_batch["atom_to_token_idx"],
        jnp.tile(jnp.array([0, 1]), N_STRUCT),
        **XLA,
    )
    assert preds.plddt.shape == (N_ATOM, 50)
    assert preds.pae.shape == (N_STRUCT, N_STRUCT, 64)
    assert preds.resolved.shape == (N_ATOM, 2)
    assert jnp.isfinite(preds.plddt).all()


def test_diffusion_rollout_contracts_the_structure(loaded_model):
    model = loaded_model
    struct_batch = {
        **synthetic_atom_features(jnp.repeat(jnp.arange(N_STRUCT), 2)),
        "relp": synthetic_relp(N_STRUCT),
    }
    trunk = TrunkOutputs(
        s_inputs=jnp.zeros((N_STRUCT, 449)),
        s=jnp.zeros((N_STRUCT, 384)),
        z=jnp.zeros((N_STRUCT, N_STRUCT, 384)),
    )
    coords = model.sample_coordinates(
        struct_batch, trunk, key=jax.random.key(3), config=SamplerConfig(num_steps=40, num_samples=1)
    )
    radius = jnp.sqrt(((coords[0] - coords[0].mean(0)) ** 2).sum(-1).mean())
    assert jnp.isfinite(coords).all()
    assert float(radius) < 100.0, f"rollout did not contract: radius of gyration {radius:.1f} A"
