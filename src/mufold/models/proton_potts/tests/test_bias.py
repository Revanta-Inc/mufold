from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.models.mpnn.design as mpnn_design
from mufold.alphabet import AMINO_ACIDS
from mufold.design.outputs import OutputRequirements
from mufold.models.mpnn.model import MPNN
from mufold.models.proton_potts import AcidOnLoss, ProtonPottsMPNN, ProtonPottsMutationBias
from mufold.models.proton_potts.model import PottsContext
from mufold.models.proton_potts.tests.test_loss import InterfaceModel, output_fixture
from mufold.models.proton_potts.tests.test_parity import fixture_model


class AsymmetricModel(ProtonPottsMPNN):
    def encode_arrays(self, xyz, atom_mask, residue_mask, residue_idx, chain):
        n = len(xyz)
        idx = (jnp.arange(n)[:, None] + jnp.arange(2)) % n
        table = jax.random.normal(jax.random.key(n), (n, 2, 30, 30))
        mask = residue_mask[:, None] & residue_mask[idx]
        return PottsContext(table * mask[..., None, None], idx, mask, jnp.zeros((n, 1)), jnp.zeros((n, 2, 1)))


class HistidineModel(InterfaceModel):
    def encode_arrays(self, xyz, atom_mask, residue_mask, residue_idx, chain):
        context = super().encode_arrays(xyz, atom_mask, residue_mask, residue_idx, chain)
        active = ((residue_idx == 18) & (xyz[:, 1, 0] > 1)) | (residue_idx == 84)
        cross = (chain[:, None] != chain[context.E_idx]) & active[:, None] & active[context.E_idx]
        fields = jnp.zeros_like(context.etab).at[:, 0].set(context.etab[:, 0])
        table = fields + jnp.where(cross[..., None, None], context.etab - fields, 0.0)
        return context._replace(etab=table)


def brute_force_deltas(acid, sequence, output):
    baseline, _ = acid(sequence, output, key=jax.random.key(0))

    def substitute(row, aa):
        candidate = sequence.at[row].set(jax.nn.one_hot(aa, 20))
        return acid(candidate, output, key=jax.random.key(0))[0] - baseline

    return jax.vmap(lambda row: jax.vmap(lambda aa: substitute(row, aa))(jnp.arange(20)))(jnp.arange(len(sequence)))


@pytest.mark.parametrize("real_encoder", [False, True])
@pytest.mark.parametrize("soft", [False, True])
def test_exact_loss_deltas_match_all_direct_mutations(real_encoder, soft):
    output = output_fixture()
    output = replace(output, full_sequence=output.full_sequence.at[1].set(0))
    model = fixture_model("randomized") if real_encoder else AsymmetricModel({})
    acid = AcidOnLoss(
        model,
        switch_sites=((2, "HIS-P"), (0, "GLU-P"), (3, "HIS-P")),
        on_weight=0.7,
        gap_weight=1.3,
        margin=0.5,
        temperature=0.4,
        identity_weight=0.8,
        normalize=soft,
    )
    sequence = (
        jax.nn.softmax(jnp.arange(40, dtype=jnp.float32).reshape(2, 20) / 17, axis=-1)
        if soft
        else jax.nn.one_hot(jnp.array([AMINO_ACIDS.index("D"), AMINO_ACIDS.index("H")]), 20)
    )
    expected = eqx.filter_jit(brute_force_deltas)(acid, sequence, output)
    actual = eqx.filter_jit(lambda loss, p, o: loss.mutation_deltas(p, o))(acid, sequence, output)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    if not soft:
        np.testing.assert_allclose(actual[jnp.arange(2), sequence.argmax(-1)], 0, atol=2e-6)


def histidine_setup():
    output = output_fixture()
    output = replace(output, full_sequence=output.full_sequence.at[3].set(jax.nn.one_hot(AMINO_ACIDS.index("D"), 20)))
    acid = AcidOnLoss(
        HistidineModel({}), switch_sites=((2, "HIS-P"), (0, "HIS-P")), identity_weight=0.0, normalize=False
    )
    return output, acid


def test_bias_introduces_histidine_where_unbiased_recovery_never_proposes_it(monkeypatch):
    output, acid = histidine_setup()
    calls = []
    encode_potts = HistidineModel.encode_arrays

    def record(self, xyz, *args):
        calls.append(len(xyz))
        return encode_potts(self, xyz, *args)

    monkeypatch.setattr(HistidineModel, "encode_arrays", record)
    monkeypatch.setattr(mpnn_design, "_encode", lambda *args: ())
    monkeypatch.setattr(
        mpnn_design,
        "decode_parallel",
        lambda params, encoded, sequence, *args: jnp.zeros_like(sequence).at[:, AMINO_ACIDS.index("A")].set(2),
    )
    baseline = mpnn_design.InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}), temp=0, num_samples=3, jacobi_iterations=2
    )
    biased = mpnn_design.InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}),
        structure_bias=ProtonPottsMutationBias(acid),
        temp=0,
        num_samples=3,
        jacobi_iterations=2,
    )
    assert biased.requirements == OutputRequirements(backbone=True)
    recover = eqx.filter_jit(lambda loss, o: loss.recovery_target(o, key=jax.random.key(0)))
    np.testing.assert_array_equal(recover(baseline, output).argmax(-1), [0, 0])
    np.testing.assert_array_equal(recover(biased, output).argmax(-1), [AMINO_ACIDS.index("H"), 0])
    assert calls == [4, 2, 2]
    moved = replace(output, backbone_coordinates=output.backbone_coordinates.at[2, 1, 0].set(0))
    np.testing.assert_array_equal(recover(biased, moved).argmax(-1), [0, 0])
    assert calls == [4, 2, 2]

    sequence = jnp.full((2, 20), 0.05)

    def evaluate(p, xyz):
        current = replace(
            output, full_sequence=output.full_sequence.at[output.binder_rows].set(p), backbone_coordinates=xyz
        )
        return biased(p, current, key=jax.random.key(0))[0]

    sequence_grad, geometry_grad = eqx.filter_jit(jax.grad(evaluate, argnums=(0, 1)))(
        sequence, output.backbone_coordinates
    )
    current = replace(output, full_sequence=output.full_sequence.at[output.binder_rows].set(sequence))
    np.testing.assert_array_equal(sequence_grad, -recover(biased, current) / 2)
    np.testing.assert_array_equal(geometry_grad, 0)


def test_bias_scale_clip_and_candidate_rows_follow_full_row_mapping():
    output, acid = histidine_setup()
    deltas = eqx.filter_jit(lambda a, o: a.mutation_deltas(o.full_sequence[o.binder_rows], o))(acid, output)
    bias = ProtonPottsMutationBias(acid, beta=2, candidate_rows=(2,), max_bias=3)
    actual = eqx.filter_jit(bias)(output)
    np.testing.assert_allclose(actual[0], jnp.clip(-2 * deltas[0], -3, 3), atol=1e-5)
    np.testing.assert_array_equal(actual[1], 0)
    assert float(actual[0, AMINO_ACIDS.index("H")]) == 3
    np.testing.assert_array_equal(eqx.filter_jit(ProtonPottsMutationBias(acid, beta=0))(output), 0)

    def evaluate(sequence, xyz):
        current = replace(output, full_sequence=sequence, backbone_coordinates=xyz)
        return bias(current).sum()

    sequence_grad, geometry_grad = eqx.filter_jit(jax.grad(evaluate, argnums=(0, 1)))(
        output.full_sequence, output.backbone_coordinates
    )
    np.testing.assert_array_equal(sequence_grad, 0)
    np.testing.assert_array_equal(geometry_grad, 0)


def test_masked_rows_and_invalid_candidates_and_switch_scenarios():
    output, _ = histidine_setup()
    acid = AcidOnLoss(InterfaceModel({}), switch_sites=((3, "ASP-P"),), identity_weight=0)
    padded = replace(
        output,
        backbone_coordinates=output.backbone_coordinates.at[0].set(jnp.nan),
        backbone_mask=output.backbone_mask.at[0].set(False),
        token_mask=output.token_mask.at[0].set(False),
    )
    bias = eqx.filter_jit(ProtonPottsMutationBias(acid))(padded)
    assert np.isfinite(bias).all()
    np.testing.assert_array_equal(bias[1], 0)
    with pytest.raises(ValueError, match="outside"):
        ProtonPottsMutationBias(acid, candidate_rows=(99,))(output)
    assert np.isnan(eqx.filter_jit(ProtonPottsMutationBias(acid, candidate_rows=(3,)))(output)).all()
    invalid = replace(output, full_sequence=output.full_sequence.at[3].set(jax.nn.one_hot(0, 20)))
    assert np.isnan(eqx.filter_jit(ProtonPottsMutationBias(acid))(invalid)).all()


@pytest.mark.parametrize("invalid", [jnp.nan, jnp.inf, -jnp.inf])
def test_clipping_cannot_hide_invalid_mutation_scores(monkeypatch, invalid):
    output, acid = histidine_setup()
    monkeypatch.setattr(AcidOnLoss, "mutation_deltas", lambda self, p, o: jnp.full((len(p), 20), invalid))
    bias = ProtonPottsMutationBias(acid, max_bias=2, candidate_rows=(2,))
    assert np.isnan(eqx.filter_jit(bias)(output)).all()


def test_model_weights_are_dynamic_jit_arguments_and_do_not_recompile():
    output = output_fixture()
    adapter = ProtonPottsMutationBias(
        AcidOnLoss(fixture_model("randomized"), switch_sites=((3, "HIS-P"),), identity_weight=0)
    )
    traces = []

    def evaluate(bias, o):
        traces.append(1)
        return bias(o)

    compiled = eqx.filter_jit(evaluate)
    original = compiled(adapter, output)
    assert float(jnp.abs(original).max()) > 1e-5
    changed = eqx.tree_at(
        lambda b: (b.acid.model.params["etab_out.weight"], b.acid.model.params["etab_out.bias"]),
        adapter,
        (
            jnp.zeros_like(adapter.acid.model.params["etab_out.weight"]),
            jnp.zeros_like(adapter.acid.model.params["etab_out.bias"]),
        ),
    )
    np.testing.assert_array_equal(compiled(changed, output), 0)
    assert traces == [1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"beta": -1},
        {"beta": float("nan")},
        {"max_bias": 0},
        {"max_bias": float("inf")},
        {"candidate_rows": ()},
        {"candidate_rows": (2, 2)},
        {"candidate_rows": (-1,)},
        {"candidate_rows": (True,)},
        {"candidate_rows": (1.5,)},
    ],
)
def test_invalid_configuration(kwargs):
    _, acid = histidine_setup()
    with pytest.raises(ValueError, match=r"beta|max_bias|candidate_rows"):
        ProtonPottsMutationBias(acid, **kwargs)
