import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.heads import DistogramHead, MaskedMsaHead


def test_masked_msa_head_output_channels():
    assert len(residue_constants.restypes_with_x_and_gap) == 22
    assert "num_output" not in model_config("model_1_multimer_v3").model.heads.masked_msa
    msa = jnp.zeros((3, 5, 16), jnp.float32)
    for preset, expected_channels in (("model_1_ptm", 23), ("model_1_multimer_v3", 22)):
        cfg = model_config(preset).model
        head = MaskedMsaHead(
            cfg.heads.masked_msa, 16, key=jax.random.key(0), multimer_mode=cfg.global_config.multimer_mode
        )
        assert head({"msa": msa})["logits"].shape == (3, 5, expected_channels)


def test_distogram_head_is_symmetric():
    cfg = model_config("model_1_ptm").model
    head = DistogramHead(cfg.heads.distogram, 16, key=jax.random.key(0))
    pair = jax.random.normal(jax.random.key(1), (6, 6, 16), jnp.float32)
    logits = np.asarray(head({"pair": pair})["logits"])
    np.testing.assert_array_equal(logits, np.swapaxes(logits, 0, 1))
