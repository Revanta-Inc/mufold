import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2 import confidence
from mufold.models.alphafold2.tests.test_all_atom import compare, function_parity, load_function_fixture

TOL = {"atol": 2e-5, "rtol": 1e-6}


def _metrics(x: dict[str, jax.Array]) -> dict[str, object]:
    logits, breaks = x["pae_logits"], x["breaks"]
    result = {
        "predicted_lddt": {"logits": x["plddt_logits"]},
        "predicted_aligned_error": {"logits": logits, "breaks": breaks, "asym_id": x["asym_id"]},
    }
    return {
        "plddt": confidence.compute_plddt(x["plddt_logits"]),
        "pae": confidence.compute_predicted_aligned_error(logits, breaks),
        "ptm": confidence.predicted_tm_score(logits, breaks),
        "ptm_weighted": confidence.predicted_tm_score(logits, breaks, residue_weights=x["residue_weights"]),
        "iptm": confidence.predicted_tm_score(logits, breaks, asym_id=x["asym_id"], interface=True),
        "metrics_monomer": confidence.get_confidence_metrics(result, multimer_mode=False),
        "metrics_multimer": confidence.get_confidence_metrics(result, multimer_mode=True),
    }


@function_parity("confidence_short")
@function_parity("confidence_long")
def _confidence(name: str, *, jit: bool = False) -> None:
    f = load_function_fixture(name)
    fn = jax.jit(_metrics) if jit else _metrics
    compare(fn(f.jnp_inputs), f.outputs, what=name, **TOL)


@pytest.mark.parametrize("name", ["confidence_short", "confidence_long"])
@pytest.mark.parametrize("jit", [False, True])
def test_confidence(name: str, jit: bool):
    _confidence(name, jit=jit)


def test_ptm_d0_truncates_fractional_weight_sum():
    f = load_function_fixture("confidence_long")
    x = f.jnp_inputs
    n = x["pae_logits"].shape[0]
    frac = jnp.ones(n).at[0].set(0.5)
    got = confidence.predicted_tm_score(x["pae_logits"], x["breaks"], residue_weights=frac)

    probs = jax.nn.softmax(x["pae_logits"], axis=-1)
    step = x["breaks"][1] - x["breaks"][0]
    centers = jnp.append(x["breaks"] + step / 2, x["breaks"][-1] + 1.5 * step)
    d0 = 1.24 * (n - 1 - 15) ** (1 / 3) - 1.8
    term = jnp.sum(probs / (1 + jnp.square(centers) / d0**2), axis=-1)
    w = frac[None, :] * frac[:, None]
    per_alignment = jnp.sum(term * w / (1e-8 + w.sum(-1, keepdims=True)), -1)
    np.testing.assert_allclose(got, per_alignment[jnp.argmax(per_alignment * frac)], rtol=1e-5)


def test_ptm_clips_short_chains_to_19_residues():
    f = load_function_fixture("confidence_short")
    x = f.jnp_inputs
    assert x["pae_logits"].shape[0] < 19
    ones = jnp.ones(x["pae_logits"].shape[0])
    np.testing.assert_allclose(
        confidence.predicted_tm_score(x["pae_logits"], x["breaks"]),
        confidence.predicted_tm_score(x["pae_logits"], x["breaks"], residue_weights=ones),
        rtol=1e-6,
    )


def test_json_writers():
    plddt = np.array([95.0, 72.5, 55.0, 12.3])
    out = confidence.confidence_json(plddt)
    assert out == (
        '{"residueNumber":[1,2,3,4],"confidenceScore":[95.0,72.5,55.0,12.3],"confidenceCategory":["H","M","L","D"]}'
    )
    pae = np.array([[0.04, 1.26], [3.0, 0.0]], np.float32)
    assert confidence.pae_json(pae, 31.75) == (
        '[{"predicted_aligned_error":[[0.0,1.3],[3.0,0.0]],"max_predicted_aligned_error":31.75}]'
    )
    with pytest.raises(ValueError, match="Invalid pLDDT"):
        confidence.confidence_json(np.array([101.0]))
