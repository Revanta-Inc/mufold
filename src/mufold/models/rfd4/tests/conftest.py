from dataclasses import replace

import equinox as eqx
import jax
import pytest

from mufold.models.rfd4.config import rfd4_release
from mufold.models.rfd4.model import RFD4, DecoderTransformer, EncoderTransformer, LocalLatentsTransformer
from mufold.models.rfd4.tests.test_parity import model_from_fixture


@pytest.fixture(scope="module")
def tiny_model():
    with jax.default_device(jax.devices("cpu")[0]):
        nn, _, _ = model_from_fixture("flow_rmsnorm_torch_fused", LocalLatentsTransformer)
        encoder, _, _ = model_from_fixture("encoder", EncoderTransformer)
        decoder, _, _ = model_from_fixture("decoder", DecoderTransformer)
        cfg = replace(rfd4_release(), nn=nn.cfg, encoder=encoder.cfg, decoder=decoder.cfg)
        shape = eqx.filter_eval_shape(RFD4, cfg, key=jax.random.key(0))
        return eqx.tree_at(
            lambda m: (m.nn, m.autoencoder.encoder, m.autoencoder.decoder), shape, (nn, encoder, decoder)
        )
