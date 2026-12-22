import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.models.esmc import EsmcConfig, EsmcModel, load_model
from mufold.models.esmc import layers as esmc_layers
from mufold.nn.precision import autocast

CONFIG = EsmcConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=5)
IDS = jnp.array([[0, 5, 6, 7, 8, 2, 0, 9, 10, 2, 1, 1]])
SEQUENCE_ID = jnp.array([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1]])


@pytest.fixture(scope="module")
def models():
    plain = EsmcModel(CONFIG, key=jax.random.key(0))
    return plain, plain.prestacked()


def test_hidden_states_and_the_final_state_agree(models):
    plain, scanned = models
    a = plain(IDS, sequence_id=SEQUENCE_ID, output_hidden_states=True)
    b = scanned(IDS, sequence_id=SEQUENCE_ID, output_hidden_states=True)
    assert a.hidden_states.shape == (CONFIG.num_hidden_layers + 1, 1, IDS.shape[1], 32)
    np.testing.assert_allclose(b.hidden_states, a.hidden_states, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(b.last_hidden_state, a.last_hidden_state, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(b.last_hidden_state_prenorm, a.last_hidden_state_prenorm, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(hpf_jax.active_backend() != "mlx", reason="requires MLX")
@pytest.mark.parametrize("precision", [None, "bf16", "fp32"])
def test_scanned_bfloat16_checkpoint_accepts_each_compute_precision(models, precision):
    plain = jax.tree.map(lambda w: w.astype(jnp.bfloat16), models[0])
    a = plain(IDS, precision=precision).last_hidden_state
    b = plain.prestacked()(IDS, precision=precision).last_hidden_state
    if precision is None:
        np.testing.assert_array_equal(b, plain.prestacked()(IDS, precision="bf16").last_hidden_state)
    if precision == "fp32":
        assert b.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(b, np.float32), np.asarray(a, np.float32), atol=0.02, rtol=0.02)


def test_selected_layers_and_attention_weights_agree(models):
    plain, scanned = models
    kwargs = {"layers_to_collect": (1, 3, CONFIG.num_hidden_layers), "output_attentions": True}
    a = plain.transformer(plain.embed(IDS), None, **kwargs)
    b = scanned.transformer(scanned.embed(IDS), None, **kwargs)
    assert len(a[2]) == len(b[2]) == 3
    for x, y in zip(a[2] + a[3], b[2] + b[3], strict=True):
        np.testing.assert_allclose(y, x, atol=1e-5, rtol=1e-5)
    assert len(b[3]) == CONFIG.num_hidden_layers


@pytest.mark.parametrize("remat", [False, True])
def test_gradient_with_respect_to_soft_tokens_agrees(models, remat):
    plain, scanned = models
    soft = jax.nn.softmax(jax.random.normal(jax.random.key(1), (1, 12, CONFIG.vocab_size)))

    def loss(model, tokens):
        out = model(soft_tokens=tokens, sequence_id=SEQUENCE_ID, output_hidden_states=True, remat=remat)
        return jnp.sum(out.hidden_states[3] ** 2) + jnp.sum(out.last_hidden_state)

    a = jax.grad(lambda t: loss(plain, t))(soft)
    b = jax.grad(lambda t: loss(scanned, t))(soft)
    assert float(jnp.abs(a).max()) > 0
    np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-3)


def test_one_traced_block_body_whatever_the_depth():
    def equations(n_layers: int) -> int:
        config = EsmcConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=n_layers)
        model = EsmcModel(config, key=jax.random.key(0)).prestacked()
        return len(jax.make_jaxpr(lambda m: m(IDS).last_hidden_state)(model).jaxpr.eqns)

    assert equations(2) == equations(9)


@pytest.mark.parametrize("stacked", [False, True])
def test_a_saved_stacked_encoder_loads_and_runs_like_the_plain_one(models, tmp_path, stacked):
    plain, scanned = models
    scanned.save_pretrained(tmp_path)
    loaded = load_model(tmp_path, dtype=jnp.float32, stacked=stacked).result()

    def hidden(model):
        return model(IDS, sequence_id=SEQUENCE_ID).last_hidden_state

    for encoder in (loaded, loaded.prestacked()):
        np.testing.assert_allclose(hidden(encoder), hidden(plain), atol=1e-5, rtol=1e-5)


def test_hoisted_rotary_stays_bf16_under_autocast_with_fp32_x(models, monkeypatch):
    plain, scanned = models
    x_fp32 = plain.embed(IDS).astype(jnp.float32)
    seen_rotary_dtypes: list[jnp.dtype] = []
    seen_q_dtypes: list[jnp.dtype] = []
    orig_rotary = esmc_layers.EsmcRotaryEmbedding.__call__

    def spy_rotary(self, q, k, *, seqlen_offset=0, cos_sin=None):
        assert cos_sin is not None
        seen_rotary_dtypes.append(cos_sin[0].dtype)
        q_rot, k_rot = orig_rotary(self, q, k, seqlen_offset=seqlen_offset, cos_sin=cos_sin)
        seen_q_dtypes.append(q_rot.dtype)
        return q_rot, k_rot

    monkeypatch.setattr(esmc_layers.EsmcRotaryEmbedding, "__call__", spy_rotary)
    for model in (plain, scanned):
        seen_rotary_dtypes.clear()
        seen_q_dtypes.clear()
        with autocast(jnp.bfloat16):
            model.transformer(x_fp32, None)
        assert seen_rotary_dtypes
        assert all(d == jnp.bfloat16 for d in seen_rotary_dtypes)
        assert seen_q_dtypes
        assert all(d == jnp.bfloat16 for d in seen_q_dtypes)


def test_4d_sequence_mask_hoists_bias_once_and_handles_multi_head(models, monkeypatch):
    plain, scanned = models
    x = plain.embed(IDS).astype(jnp.float32)
    mask_1h = (SEQUENCE_ID[:, None, :, None] == SEQUENCE_ID[:, None, None, :]) & (SEQUENCE_ID[:, None, :, None] >= 0)
    mask_mh = jnp.broadcast_to(mask_1h, (1, CONFIG.num_attention_heads, IDS.shape[1], IDS.shape[1]))
    orig_prep = hpf_jax.prepare_attention_bias
    calls = 0

    def spy_prep(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(hpf_jax, "prepare_attention_bias", spy_prep)
    for model in (plain, scanned):
        calls = 0
        out_1h = model.transformer(x, mask_1h)[0]
        assert calls == 1
        out_mh = model.transformer(x, mask_mh)[0]
        assert calls == 2
        np.testing.assert_allclose(np.asarray(out_mh), np.asarray(out_1h), atol=1e-5, rtol=1e-5)
