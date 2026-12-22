import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.alphabet import AMINO_ACIDS
from mufold.design import optimize_then_sharpen
from mufold.design.structure import StructureOutput
from mufold.models.proton_potts import AcidOnLoss, ProtonPottsMPNN, energy, expected_energy
from mufold.models.proton_potts.alphabet import TOKEN_TO_IDX
from mufold.models.proton_potts.model import PottsContext
from mufold.models.proton_potts.tests.test_parity import engine_fixture, fixture_model


class InterfaceModel(ProtonPottsMPNN):
    def encode_arrays(self, xyz, atom_mask, residue_mask, residue_idx, chain):
        n = len(xyz)
        idx = (jnp.arange(n)[:, None] + jnp.arange(n)) % n
        table = jnp.zeros((n, n, 30, 30))
        fields = jnp.arange(30, dtype=jnp.float32) * 11
        table = table.at[:, 0].set(jnp.diag(fields))
        coupling = jnp.zeros((30, 30)).at[25, 21].set(-4).at[25, 22].set(2)
        coupling += coupling.T
        cross = (chain[:, None] != chain[idx]) & (jnp.arange(n)[None] != 0)
        table += cross[..., None, None] * coupling
        mask = residue_mask[:, None] & residue_mask[idx]
        return PottsContext(table * mask[..., None, None], idx, mask, jnp.zeros((n, 1)), jnp.zeros((n, n, 1)))


def output_fixture():
    return StructureOutput(
        distogram_logits=None,
        distogram_bins=None,
        full_sequence=jax.nn.one_hot(jnp.array([0, 0, 0, AMINO_ACIDS.index("H")]), 20),
        residue_idx=jnp.array([17, 83, 18, 84]),
        asym_id=jnp.array([0, 1, 0, 1]),
        token_mask=jnp.ones(4, bool),
        binder_rows=jnp.array([2, 0]),
        target_rows=jnp.array([3, 1]),
        backbone_coordinates=jnp.arange(48, dtype=jnp.float32).reshape(4, 4, 3) / 5,
        backbone_mask=jnp.ones((4, 4), bool),
    )


def test_expected_energy_matches_hard_hamiltonian_and_exact_enumeration():
    f, context, _ = engine_fixture()
    s = jnp.asarray(f["sequence"])
    np.testing.assert_allclose(expected_energy(context, jax.nn.one_hot(s, 30)), energy(context, s), atol=2e-6)
    q = jax.nn.one_hot(s, 30)
    choices = ((21, 22), (0, 3))
    masses = ((0.3, 0.7), (0.4, 0.6))
    for row in range(2):
        q = q.at[row].set(jnp.zeros(30).at[jnp.array(choices[row])].set(jnp.array(masses[row])))
    exact = 0.0
    for a, b in itertools.product(range(2), repeat=2):
        candidate = s.at[0].set(choices[0][a]).at[1].set(choices[1][b])
        exact += masses[0][a] * masses[1][b] * float(energy(context, candidate))
    np.testing.assert_allclose(expected_energy(context, q), exact, atol=2e-6)


def test_binding_gap_cancels_fields_and_has_correct_optimization_sign():
    output = output_fixture()
    loss = AcidOnLoss(InterfaceModel({}), switch_sites=((3, "HIS-P"),), normalize=False)
    q = jnp.full((2, 20), 0.05)
    value, metrics = eqx.filter_jit(loss)(q, output, key=jax.random.key(0))
    np.testing.assert_allclose(metrics["acid_on_binding_energy"], -0.8, atol=1e-4)
    np.testing.assert_allclose(metrics["acid_off_binding_energy"], 0.4, atol=1e-4)
    np.testing.assert_allclose(metrics["acid_binding_gap"], 1.2, atol=1e-4)
    assert np.isfinite(value)
    grad = eqx.filter_jit(jax.grad(lambda p: loss(p, output, key=jax.random.key(0))[0]))(q)
    direction = jnp.zeros_like(q).at[:, AMINO_ACIDS.index("D")].set(1).at[:, 0].set(-1)
    assert float((grad * direction).sum()) < 0
    eps = 1e-2
    fd = (
        loss(q + eps * direction, output, key=jax.random.key(0))[0]
        - loss(q - eps * direction, output, key=jax.random.key(0))[0]
    ) / (2 * eps)
    np.testing.assert_allclose((grad * direction).sum(), fd, atol=0.02, rtol=2e-3)
    coords_grad = jax.grad(
        lambda xyz: loss(q, eqx.tree_at(lambda o: o.backbone_coordinates, output, xyz), key=jax.random.key(0))[0]
    )(output.backbone_coordinates)
    np.testing.assert_array_equal(coords_grad, 0)


def test_binder_switch_maps_only_its_parent_channel_and_reports_identity():
    loss = AcidOnLoss(InterfaceModel({}), switch_sites=((2, "ASP-P"),))
    q = jax.nn.one_hot(jnp.array([0, 0, 0, 8]), 20)
    np.testing.assert_array_equal(loss._distributions(q, loss.on_states, on=True)[2], jax.nn.one_hot(0, 30))
    q = q.at[2].set(jax.nn.one_hot(AMINO_ACIDS.index("D"), 20))
    on = loss._distributions(q, loss.on_states, on=True)
    off = loss._distributions(q, loss.off_states, on=False)
    assert int(on[2].argmax()) == TOKEN_TO_IDX["ASP-P"]
    assert int(off[2].argmax()) == TOKEN_TO_IDX["ASP-D"]
    _, metrics = loss(jnp.full((2, 20), 0.05), output_fixture(), key=jax.random.key(0))
    np.testing.assert_allclose(metrics["acid_switch_identity_loss"], 0.95, atol=1e-6)


def test_real_encoder_hard_binding_cycle_and_soft_gradient(fp32_reference):
    output = output_fixture()
    model = fixture_model("randomized")
    loss = AcidOnLoss(model, switch_sites=((3, "HIS-P"),), normalize=False)
    q = jax.nn.one_hot(jnp.array([AMINO_ACIDS.index("D"), 0]), 20)
    _, metrics = eqx.filter_jit(loss)(q, output, key=jax.random.key(0))
    rows = (jnp.arange(4), output.binder_rows, output.target_rows)
    contexts = [
        model.encode_arrays(
            output.backbone_coordinates[r],
            output.backbone_mask[r],
            output.token_mask[r],
            output.residue_idx[r],
            output.asym_id[r],
        )
        for r in rows
    ]
    for name, state in (("acid_on_binding_energy", 21), ("acid_off_binding_energy", 22)):
        s = jnp.array([0, 0, 25, state])
        expected = energy(contexts[0], s) - energy(contexts[1], s[rows[1]]) - energy(contexts[2], s[rows[2]])
        np.testing.assert_allclose(metrics[name], expected, atol=1e-5)
    soft = jnp.full((2, 20), 0.05)
    grad = eqx.filter_jit(jax.grad(lambda p: loss(p, output, key=jax.random.key(0))[0]))(soft)
    assert np.isfinite(grad).all()
    assert float(jnp.ptp(grad, axis=-1).min()) > 1e-5


def test_masked_nan_padding_is_sanitized_and_fixed_target_mismatch_fails():
    loss = AcidOnLoss(InterfaceModel({}), switch_sites=((3, "HIS-P"),))
    output = output_fixture()
    padded = eqx.tree_at(
        lambda o: (o.backbone_coordinates, o.backbone_mask, o.token_mask),
        output,
        (
            output.backbone_coordinates.at[1].set(jnp.nan),
            output.backbone_mask.at[1].set(False),
            output.token_mask.at[1].set(False),
        ),
    )
    q = jnp.full((2, 20), 0.05)
    value, _ = eqx.filter_jit(loss)(q, padded, key=jax.random.key(0))
    assert np.isfinite(value)
    wrong = eqx.tree_at(lambda o: o.full_sequence, output, output.full_sequence.at[3].set(jax.nn.one_hot(0, 20)))
    value, metrics = eqx.filter_jit(loss)(q, wrong, key=jax.random.key(0))
    assert not np.isfinite(value)
    assert not bool(metrics["acid_valid_inputs"])
    with pytest.raises(ValueError, match="outside"):
        AcidOnLoss(InterfaceModel({}), switch_sites=((99, "HIS-P"),))(q, output, key=jax.random.key(0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"switch_sites": ()},
        {"switch_sites": ((1, "HIS-S"),)},
        {"switch_sites": ((1, "HIS-P"), (1, "ASP-P"))},
        {"temperature": 0},
        {"margin": float("nan")},
        {"on_states": ("HIS-A", "ASP-D", "GLU-D")},
    ],
)
def test_invalid_configuration(kwargs):
    options = {"switch_sites": ((3, "HIS-P"),)} | kwargs
    with pytest.raises(ValueError, match=r"switch_sites|weights/margin|background states"):
        AcidOnLoss(InterfaceModel({}), **options)


def test_sharpening_only_acid_objective_improves_hard_binding_gap():
    output = output_fixture()
    loss = AcidOnLoss(InterfaceModel({}), switch_sites=((3, "HIS-P"),), normalize=False)
    initial = jnp.full((1, 2, 20), 0.05)

    def base(p, *, key):
        return jnp.zeros(p.shape[0]), {}

    def acid(p, *, key):
        return jax.vmap(lambda q, k: loss(q, output, key=k))(p, key)

    result = optimize_then_sharpen(
        base,
        initial,
        sharpen_loss=acid,
        key=jax.random.key(0),
        soft_steps=2,
        sharpen_steps=8,
        sharpen_min_steps=4,
        sharpen_stepsize=0.2,
    )
    np.testing.assert_allclose(result.soft, initial, atol=1e-7)
    hard = jax.nn.one_hot(result.final[0].argmax(-1), 20)
    _, final_metrics = loss(hard, output, key=jax.random.key(0))
    assert float(final_metrics["acid_binding_gap"]) == 24
    assert float(final_metrics["acid_on_binding_energy"]) == -16
