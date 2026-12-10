import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    AMINO_ACIDS,
    BinderTargetContact,
    BinderTargetIPSAE,
    BinderTargetPAE,
    IPTMLoss,
    LigandContext,
    OutputLoss,
    PLDDTLoss,
    TargetBinderIPSAE,
    batch_value_and_grad,
)
from mufold.design.outputs import validate_output
from mufold.design.validation import check_directional_derivatives, check_gradient_boundary
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery, SidechainProximityBias
from mufold.models.mpnn.model import MPNN
from mufold.models.opendde.config import StageConfig
from mufold.models.opendde.design import OpenDDEDesignLoss, ResidueProximityBias
from mufold.models.opendde.design_features import OpenDDEDesignFeatures
from mufold.models.opendde.inference import _prepare
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.tests.test_design import job, probabilities
from mufold.models.opendde.tests.test_design import model as small_model_fixture
from mufold.models.opendde.tests.test_design import templates as atom_templates_fixture
from mufold.nn.alphafold3.sampler import SamplerConfig

model = small_model_fixture
templates = atom_templates_fixture


@pytest.fixture(scope="module")
def full_model(model):
    config = model.config.evolve(
        refiner_n_blocks=1,
        confidence_n_blocks=1,
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )


class BackboneLoss(OutputLoss):
    @property
    def requires_structure(self):
        return True

    def __call__(self, sequence, output, *, key):
        del sequence, key
        value = jnp.square(output.backbone_coordinates).mean()
        return value, {"backbone": value}


def adapter(full_model, templates, term, **kwargs):
    # Finite differences need inputs without straight-through gradients.
    kwargs.setdefault("trunk_precision", "fp32")
    features = OpenDDEDesignFeatures(job(), np.arange(2, 5), templates=templates, straight_through=())
    return OpenDDEDesignLoss(full_model, features, output_loss=term, augment_geometry=False, sampling_steps=2, **kwargs)


@pytest.mark.parametrize("with_sugars", [True, False])
def test_fixed_sugar_context_survives_rounded_atom_refresh(full_model, templates, with_sugars):
    context = (
        LigandContext(jnp.array([[1.0, 2, 3], [4.0, 5, 6]]), jnp.array([6, 8]), jnp.array([True, False]))
        if with_sugars
        else None
    )
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), num_samples=1, jacobi_iterations=1)
    loss = adapter(full_model, templates, recovery, ligand_context=context)

    @eqx.filter_jit
    def output(loss, p):
        f = loss.features(p)
        xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3)
        return loss.model_output(f, None, coordinates=xyz)

    for sequence in ("AGW", "WGA"):
        out = output(loss, probabilities(sequence))
        validate_output(out, recovery.requirements, check_values=True)
        for actual, expected in zip(
            jax.tree.leaves(out.ligand_context), jax.tree.leaves(loss.ligand_context), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
    if with_sugars:
        assert context is not None
        moved = eqx.tree_at(lambda loss: loss.ligand_context.coordinates, loss, context.coordinates + 10)
        np.testing.assert_array_equal(
            output(moved, probabilities("AGW")).ligand_context.coordinates, context.coordinates + 10
        )


@pytest.mark.parametrize("amino_acids", ["DE", "KR"])
def test_proximity_recovery_uses_each_sample_and_native_atom_mapping(full_model, templates, monkeypatch, amino_acids):
    import mufold.models.mpnn.design as mpnn_design

    recovery = InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}),
        bias=jnp.zeros((3, 20)).at[:, AMINO_ACIDS.index("A")].set(1.0),
        structure_bias=ResidueProximityBias(target_row=0, amino_acids=amino_acids, beta=4.0, width=1.0),
        temp=0,
        num_samples=2,
        jacobi_iterations=2,
    )
    loss = adapter(full_model, templates, recovery, num_samples=2)

    def samples(self, f, trunk, *, key):
        ca_atoms = f["backbone_indices"][self.features.binder_rows, 1]
        xyz = jnp.zeros((2, self.features.atom_capacity, 3))
        xyz = xyz.at[0, ca_atoms, 0].set(jnp.array([2.0, 30.0, 30.0]))
        return xyz.at[1, ca_atoms, 0].set(jnp.array([30.0, 2.0, 30.0]))

    monkeypatch.setattr(OpenDDEDesignLoss, "sample_coordinates", samples)
    monkeypatch.setattr(mpnn_design, "_encode", lambda *args: ())
    monkeypatch.setattr(
        mpnn_design, "decode_parallel", lambda params, encoded, sequence, *args: jnp.zeros_like(sequence)
    )
    preferred = min(AMINO_ACIDS.index(a) for a in amino_acids)
    p = probabilities(AMINO_ACIDS[preferred] + "AA")[None]
    (value, aux), grad = batch_value_and_grad(loss, p, jax.random.split(jax.random.key(0), 1))
    np.testing.assert_allclose(aux["samples"]["sequence_recovery"], [[1.0, 1 / 3]])
    np.testing.assert_allclose(value, [-2 / 3])
    expected = jnp.zeros_like(p).at[:, :2, preferred].set(-1 / 6)
    expected = expected.at[:, :2, AMINO_ACIDS.index("A")].set(-1 / 6)
    expected = expected.at[:, 2, AMINO_ACIDS.index("A")].set(-1 / 3)
    np.testing.assert_allclose(grad, expected)


def test_expansion_and_denoiser_match_native_without_phantom_glycine(full_model, templates):
    loss = adapter(full_model, templates, BackboneLoss())
    p = probabilities("AGW")
    native = job("AGW")
    args, static = _prepare(
        full_model,
        native,
        jax.random.key(0),
        sampler=SamplerConfig(),
        recycling_steps=0,
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    residue_batch, structural, structural_batch, msa, template = args[:5]
    f, _ = loss.trunk(p, key=jax.random.key(0))
    valid = np.flatnonzero(np.asarray(f["structural_token_mask"]))
    n_atom = native.n_atom

    @eqx.filter_jit
    def compare(loss, args, p):
        residue_batch, structural, structural_batch, msa, template = args
        f, trunk = loss.trunk(p, key=jax.random.key(0))
        metadata, batch = loss.structural_features(f)
        actual, bias = loss.model.expand_structural_tokens(
            trunk, metadata, role_pairs=static["role_pairs"], trimul_kernel="xla", triattn_kernel="xla"
        )
        nt = loss.model.embed_trunk(
            residue_batch,
            native.n_token,
            n_cycle=1,
            msa=msa,
            template_features=None if template is None else template[0],
            template_multiplicity=None if template is None else template[1],
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        expected, nbias = loss.model.expand_structural_tokens(
            nt, structural, role_pairs=static["role_pairs"], trimul_kernel="xla", triattn_kernel="xla"
        )
        xyz = jax.random.normal(jax.random.key(4), (1, loss.features.atom_capacity, 3))
        xyz = xyz.at[:, n_atom:].set(10000)
        denoised = loss.model.denoiser(batch, actual, extra_attn_bias=bias)(xyz, jnp.array([1.0]))
        reference = loss.model.denoiser(structural_batch, expected, extra_attn_bias=nbias)(
            xyz[:, :n_atom], jnp.array([1.0])
        )
        return actual, expected, denoised[:, :n_atom], reference

    actual, expected, denoised, reference = compare(
        loss, (residue_batch, structural, structural_batch, msa, template), p
    )
    np.testing.assert_allclose(actual.s_inputs[valid], expected.s_inputs, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(actual.s[valid], expected.s, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(actual.z[valid[:, None], valid], expected.z, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(denoised, reference, rtol=2e-5, atol=2e-6)


def test_sampling_masks_and_stopped_coordinate_gradients(full_model, templates):
    loss = adapter(full_model, templates, BackboneLoss(), num_samples=2)
    x = (0.8 * probabilities("AGW") + 0.01)[None]
    keys = jax.random.split(jax.random.key(7), 1)
    (values, aux), grad = batch_value_and_grad(loss, x, keys)
    assert np.isfinite(values).all()
    assert aux["samples"]["backbone"].shape == (1, 2)
    assert not np.isclose(aux["samples"]["backbone"][0, 0], aux["samples"]["backbone"][0, 1])
    np.testing.assert_array_equal(grad, 0)
    full = adapter(full_model, templates, BackboneLoss(), coordinate_gradients=True)
    (_, _), grad = batch_value_and_grad(full, x, keys)
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad) > 0

    @eqx.filter_jit
    def get_output(loss, p):
        f, trunk = loss.trunk(p, key=keys[0])
        return loss.model_output(f, trunk, key=keys[0])

    output = get_output(loss, x[0])
    np.testing.assert_array_equal(output.structure_coordinates[~output.structure_mask], 0)
    assert output.backbone_mask.all()
    assert output.backbone_coordinates.shape == (5, 4, 3)
    assert output.plddt_token is None
    assert output.plddt_atom is None


def test_confidence_values_and_gradients_with_fixed_coordinates(full_model, templates):
    # The wider cutoff keeps random-head ipSAE derivatives nonempty.
    terms = (PLDDTLoss(), BinderTargetPAE(), IPTMLoss(), BinderTargetIPSAE(32), TargetBinderIPSAE(32))
    loss = adapter(full_model, templates, terms[0] + terms[1] + terms[2] + terms[3] + terms[4])
    p = 0.8 * probabilities("AGW") + 0.01
    xyz = jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))

    def evaluate(loss, p, xyz):
        f, trunk = loss.trunk(p, key=jax.random.key(0))
        output = loss.model_output(f, trunk, coordinates=xyz)
        values = jnp.stack([term(p, output, key=jax.random.key(0))[0] for term in terms])
        return values, output

    @eqx.filter_jit
    def derivatives(loss, p, xyz):
        return jax.jacrev(lambda p: evaluate(loss, p, xyz), has_aux=True)(p)

    grad, output = derivatives(loss, p, xyz)
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=(1, 2)) > 0)
    assert output.plddt_atom is not None
    np.testing.assert_array_equal(output.plddt_token, output.plddt_ca)
    assert not np.allclose(output.plddt_ca, output.plddt_contact_rep)
    assert output.plddt_ca[3] == output.plddt_contact_rep[3]
    contact_loss = adapter(full_model, templates, terms[0], plddt_token_atom="contact")
    contact_out = eqx.filter_jit(lambda m, q, x: m.model_output(*m.trunk(q, key=jax.random.key(0)), coordinates=x))(
        contact_loss, p, xyz
    )
    np.testing.assert_array_equal(contact_out.plddt_token, contact_out.plddt_contact_rep)
    direction = jax.random.normal(jax.random.key(21), p.shape)
    direction -= direction.mean(-1, keepdims=True)
    direction /= jnp.linalg.norm(direction)
    forward = eqx.filter_jit(evaluate)
    eps = 0.01
    for i in range(len(grad)):
        check_directional_derivatives(
            lambda p, i=i: forward(loss, p, xyz)[0][i],
            p,
            grad[i],
            direction,
            epsilons=(eps,),
            preserve_argmax=True,
            rtol=0.05,
        )
    full = adapter(full_model, templates, loss.output_loss, coordinate_gradients=True)

    def score(loss, p, xyz):
        return evaluate(loss, p, xyz)[0].sum()

    check_gradient_boundary(eqx.Partial(score, loss, p), eqx.Partial(score, full, p), xyz)


def test_contact_only_skips_sampling_and_confidence(monkeypatch, full_model, templates):
    def forbidden(*args, **kwargs):
        pytest.fail("contact-only loss called a structure stage")

    monkeypatch.setattr(OpenDDEDesignLoss, "sample_coordinates", forbidden)
    loss = adapter(full_model, templates, BinderTargetContact())
    values, _ = eqx.filter_jit(lambda loss, p: loss(p, key=jax.random.split(jax.random.key(0), 1)))(
        loss, probabilities("AGW")[None]
    )
    assert np.isfinite(values).all()


@pytest.mark.parametrize("term", [PLDDTLoss(), BinderTargetPAE(), BinderTargetIPSAE(), TargetBinderIPSAE()])
def test_only_requested_confidence_heads_run(full_model, templates, term):
    loss = adapter(full_model, templates, term)

    @eqx.filter_jit
    def evaluate(loss, p):
        f, trunk = loss.trunk(p, key=jax.random.key(0))
        xyz = jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))
        return loss.output((f, trunk), xyz, requirements=term.requirements)

    output = evaluate(loss, probabilities("AGW"))
    validate_output(output, term.requirements, check_values=True)
    assert output.distogram_logits is None
    assert (output.plddt_token is not None) == term.requirements.plddt_token
    assert (output.pae is not None) == term.requirements.pae


def test_sidechain_context_uses_current_atom_templates_and_sample(full_model, templates):
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), use_sidechain_context=True)
    loss = adapter(full_model, templates, recovery)

    @eqx.filter_jit
    def output(loss, p, shift):
        f = loss.features(p)
        xyz = jnp.arange(loss.features.atom_capacity * 3, dtype=jnp.float32).reshape(-1, 3) + shift
        return loss.model_output(f, None, coordinates=xyz)

    counts = []
    for sequence in ("WWW", "GGG"):
        first = output(loss, probabilities(sequence), 0.0)
        second = output(loss, probabilities(sequence), 10.0)
        validate_output(first, recovery.requirements, check_values=True)
        counts.append(int(first.sidechain_context.mask.sum()))
        np.testing.assert_array_equal(second.sidechain_context.coordinates, first.sidechain_context.coordinates + 10)
        np.testing.assert_array_equal(first.sidechain_context.mask, second.sidechain_context.mask)
    assert counts == [33, 6]


def test_sidechain_context_uses_atomic_numbers_not_opendde_element_indices(full_model, templates):
    recovery = InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), use_sidechain_context=True)
    loss = adapter(full_model, templates, recovery)

    @eqx.filter_jit
    def output(loss, p):
        f = loss.features(p)
        xyz = jnp.zeros((loss.features.atom_capacity, 3))
        return loss.model_output(f, None, coordinates=xyz)

    result = output(loss, probabilities("HDE"))
    context = result.sidechain_context
    owners, numbers, mask = map(np.asarray, (context.residue_rows, context.atomic_numbers, context.mask))
    # OpenDDE's zero-based element channel 6 corresponds to nitrogen Z=7.
    his = numbers[(owners == 2) & mask]
    assert sorted(his.tolist()) == [6, 6, 6, 7, 7]
    assert 8 in numbers[(owners == 3) & mask]
    assert 16 in numbers[(owners == 1) & mask]
    selected = eqx.tree_at(lambda o: (o.binder_rows, o.target_rows), result, (jnp.array([3, 4]), jnp.array([2])))
    bias = SidechainProximityBias(2, 1.0)(selected)
    assert np.asarray(bias[:, [AMINO_ACIDS.index("D"), AMINO_ACIDS.index("E")]]).min() > 0.9
