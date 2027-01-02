from typing import Any

import equinox as eqx
import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    BinderTargetContact,
    EvaluationOptions,
    GradientPolicy,
    OutputCapabilities,
    OutputLoss,
    OutputRequirements,
    PLDDTLoss,
    PooledDistogramLoss,
    StructureDesignLoss,
    StructureOutput,
    UnigramExcess,
    WithinBinderContact,
    batch_value_and_grad,
    evaluation,
    pool_distograms,
)
from mufold.design.outputs import validate_output
from mufold.design.pooling import FAR, GRID_EDGES, bin_edges, on_grid, rebinning
from mufold.design.structure import (
    ActualRadiusOfGyration,
    DistogramCE,
    DistogramIPTMProxy,
    DistogramRadiusOfGyration,
    ESMFoldInterContact,
    HelixLoss,
    OutputCombination,
    SampledBinderTargetContact,
    StrandLoss,
    TargetTemplateDistogram,
    contact_log_probability,
)
from mufold.nn.recycling import split_recycling


def _centers(low: float, high: float, n: int) -> np.ndarray:
    return low + (np.arange(n) + 0.5) * (high - low) / n


LAYOUTS = {
    "protenix2": (_centers(2.3125, 21.6875, 64), np.linspace(2.3125, 21.6875, 63)),
    "opendde": (_centers(2.25, 25.75, 96), np.linspace(2.25, 25.75, 95)),
    "boltz2": (np.linspace(2.0, 22.0, 64), np.linspace(2.0, 22.0, 63)),
    "esmfold2": (
        np.convolve(np.concatenate([[1.0], np.linspace(2.0, 52.0, 127), [57.0]]), [0.5, 0.5], "valid"),
        np.linspace(2.0, 52.0, 127),
    ),
}


def output(logits: jax.Array, layout: str, binder: int) -> StructureOutput:
    n = logits.shape[0]
    values, boundaries = LAYOUTS[layout]
    return StructureOutput(
        logits,
        jnp.asarray(values, jnp.float32),
        jnp.full((n, 20), 0.05),
        jnp.arange(n),
        (jnp.arange(n) >= binder).astype(int),
        jnp.ones(n, bool),
        jnp.arange(binder),
        jnp.arange(binder, n),
        distogram_boundaries=jnp.asarray(boundaries, jnp.float32),
    )


def _logits(seed: int, layout: str, scale: float = 1.0) -> jax.Array:
    return scale * jax.random.normal(jax.random.key(seed), (12, 12, len(LAYOUTS[layout][0])))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_rebinning_keeps_every_bins_probability(layout):
    shares = np.asarray(rebinning(jnp.asarray(LAYOUTS[layout][1], jnp.float32), GRID_EDGES))
    np.testing.assert_allclose(shares.sum(-1), 1, atol=1e-5)
    assert np.all(shares >= 0)


def test_identical_members_pool_to_their_own_distribution():
    member = output(_logits(0, "protenix2"), "protenix2", 5)
    pooled, disagreement = pool_distograms([member, member], [0.5, 0.5])
    assert member.distogram_logits is not None
    assert member.distogram_boundaries is not None
    assert pooled.distogram_logits is not None
    rebinned = jax.nn.softmax(member.distogram_logits, -1) @ rebinning(member.distogram_boundaries, GRID_EDGES)
    probabilities = jax.nn.softmax(pooled.distogram_logits, -1)
    np.testing.assert_allclose(probabilities[..., :-1], rebinned, atol=1e-5)
    assert float(disagreement.max()) < 1e-5


def test_disagreement_lowers_the_pooled_contact_probability_below_the_members_mean():
    first = output(_logits(1, "protenix2"), "protenix2", 5)
    second = output(_logits(2, "esmfold2", 3.0), "esmfold2", 5)
    pooled, disagreement = pool_distograms([first, second], [0.5, 0.5])
    bins = pooled.distogram_bins
    assert bins is not None
    assert pooled.distogram_logits is not None
    pooled_contact = contact_log_probability(pooled.distogram_logits, 8.0, bins)
    members = []
    for m in (first, second):
        assert m.distogram_logits is not None
        assert m.distogram_boundaries is not None
        members.append(jnp.log(jax.nn.softmax(m.distogram_logits, -1) @ rebinning(m.distogram_boundaries, GRID_EDGES)))
    mean_contact = sum(0.5 * contact_log_probability(m, 8.0, bins[:-1]) for m in members)
    assert np.all(np.asarray(pooled_contact) <= np.asarray(mean_contact) + 1e-5)
    assert float(disagreement.min()) > 0


def test_a_contact_term_scores_the_pool_and_its_gradient_reaches_every_member():
    first, second = _logits(3, "boltz2"), _logits(4, "esmfold2")

    def loss(a: jax.Array, b: jax.Array) -> jax.Array:
        members = [output(a, "boltz2", 5), output(b, "esmfold2", 5)]
        pooled, _ = pool_distograms(members, [0.5, 0.5])
        return BinderTargetContact()(pooled.full_sequence[:5], pooled, key=jax.random.key(0))[0]

    value, (grad_first, grad_second) = jax.value_and_grad(loss, argnums=(0, 1))(first, second)
    assert np.isfinite(float(value))
    for grad in (grad_first, grad_second):
        assert np.isfinite(grad).all()
        assert float(jnp.abs(grad).sum()) > 0


def test_identical_members_score_the_same_pooled_or_each_on_the_grid():
    member = output(_logits(5, "esmfold2"), "esmfold2", 5)
    pooled, _ = pool_distograms([member, member], [0.5, 0.5])
    term, key = BinderTargetContact(), jax.random.key(0)
    alone = on_grid(member)
    np.testing.assert_array_equal(alone.distogram_bins, pooled.distogram_bins)
    np.testing.assert_allclose(
        term(pooled.full_sequence[:5], pooled, key=key)[0], term(alone.full_sequence[:5], alone, key=key)[0], atol=1e-4
    )


class BilinearDesigner(StructureDesignLoss):
    projection: jax.Array
    target: jax.Array
    bins: jax.Array
    boundaries: jax.Array
    gain: float
    length: int = eqx.field(static=True)

    def __init__(
        self,
        key: jax.Array,
        length: int,
        gain: float,
        layout: str = "protenix2",
        *,
        target_length: int = 7,
        evaluation: EvaluationOptions | None = None,
        gradients: GradientPolicy | None = None,
    ) -> None:
        projection_key, target_key = jax.random.split(key)
        bins, boundaries = LAYOUTS[layout]
        self.projection = jax.random.normal(projection_key, (20, 20, len(bins)))
        self.target = jax.nn.one_hot(jax.random.randint(target_key, (target_length,), 0, 20), 20)
        self.bins, self.boundaries = jnp.asarray(bins, jnp.float32), jnp.asarray(boundaries, jnp.float32)
        self.gain, self.length = gain, length
        self.evaluation, self.gradients = evaluation or EvaluationOptions(), gradients or GradientPolicy()

    @property
    def terms(self):
        return BinderTargetContact()

    @property
    def design_length(self) -> int:
        return self.length

    @property
    def distogram_boundaries(self) -> jax.Array:
        return self.boundaries

    @property
    def capabilities(self) -> OutputCapabilities:
        return OutputCapabilities(OutputRequirements(distogram=True))

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array | None) -> jax.Array:
        return jnp.concatenate([sequence, self.target])

    def output(self, state: jax.Array, coordinates, *, requirements: OutputRequirements) -> StructureOutput:
        n, binder = state.shape[0], self.length
        logits = self.gain * jnp.einsum("ia,jb,abk->ijk", state, state, self.projection)
        return StructureOutput(
            logits,
            self.bins,
            state,
            jnp.arange(n),
            (jnp.arange(n) >= binder).astype(int),
            jnp.ones(n, bool),
            jnp.arange(binder),
            jnp.arange(binder, n),
            distogram_boundaries=self.boundaries,
        )


def test_members_are_rebinned_by_the_boundaries_they_were_trained_on():
    values, boundaries = LAYOUTS["opendde"]
    lower, upper = bin_edges(jnp.asarray(boundaries))
    assert (float(lower[0]), float(upper[-1])) == (0.0, FAR)
    np.testing.assert_allclose(upper[:-1], boundaries, atol=1e-5)
    k = int(np.searchsorted(boundaries, 7.75)) + 1
    shares = np.asarray(rebinning(jnp.asarray(boundaries, jnp.float32), GRID_EDGES))
    below = np.asarray(GRID_EDGES[1:]) <= 8.0
    np.testing.assert_allclose(shares[k, below].sum(), 1.0, atol=1e-5)
    halfway = ((values[k - 1] + values[k]) / 2, (values[k] + values[k + 1]) / 2)
    assert halfway[0] < 8.0 < halfway[1]
    member = output(_logits(14, "opendde"), "opendde", 5)
    with pytest.raises(ValueError, match="boundaries"):
        pool_distograms([member, eqx.tree_at(lambda o: o.distogram_boundaries, member, None)], [0.5, 0.5])


def test_pooled_bins_increase_and_the_disagreement_bin_lies_past_the_open_bin():
    member = output(_logits(12, "boltz2"), "boltz2", 5)
    assert member.distogram_logits is not None
    pooled, _ = pool_distograms([member, output(member.distogram_logits, "protenix2", 5)], [0.5, 0.5])
    bins = np.asarray(pooled.distogram_bins)
    assert np.all(np.diff(bins) > 0)
    np.testing.assert_allclose(bins[-2:], [22.5, 23.5])
    validate_output(pooled, OutputRequirements(distogram=True), check_values=True)


@pytest.mark.parametrize(
    ("weights", "edges", "message"),
    [
        ([1.0, 1.0], GRID_EDGES, "sum to one"),
        ([0.25, 0.25], GRID_EDGES, "sum to one"),
        ([1.0], GRID_EDGES, "one weight per member"),
        ([0.5, 0.5], GRID_EDGES[:-1], "from 0 to FAR"),
        ([0.5, 0.5], GRID_EDGES[::-1], "strictly increasing"),
    ],
)
def test_weights_and_grids_the_pool_cannot_use_are_refused(weights, edges, message):
    member = output(_logits(13, "protenix2"), "protenix2", 5)
    with pytest.raises(ValueError, match=message):
        pool_distograms([member, member], weights, edges)


class StructureDesigner(BilinearDesigner):
    __init__ = BilinearDesigner.__init__

    @property
    def capabilities(self) -> OutputCapabilities:
        products = OutputRequirements(distogram=True, backbone=True, coordinates=True, plddt_token=True)
        return OutputCapabilities(products)

    def sample(self, state, *, key):
        state = self.gradients.sampling_inputs(state)
        positions = (state @ jnp.arange(20))[:, None, None]
        xyz = jnp.broadcast_to(positions, (len(state), 4, 3)).reshape(-1, 3)
        return self.gradients.coordinates(xyz[None] + jax.random.normal(key, (self.num_samples, *xyz.shape)))

    def output(self, state, coordinates, *, requirements):
        result = super().output(state, coordinates, requirements=requirements)
        if not requirements.structure:
            return result
        return eqx.tree_at(
            lambda out: (
                out.backbone_coordinates,
                out.backbone_mask,
                out.structure_coordinates,
                out.structure_mask,
                out.plddt_token,
            ),
            result,
            (
                coordinates.reshape(len(state), 4, 3),
                jnp.ones((len(state), 4), bool),
                coordinates,
                jnp.ones(len(coordinates), bool),
                jax.nn.sigmoid(state @ jnp.arange(20) + coordinates.mean()),
            ),
            is_leaf=lambda x: x is None,
        )


def test_disagreement_metrics_leave_out_self_pairs_and_a_missing_target():
    x = jax.nn.softmax(jax.random.normal(jax.random.key(18), (5, 20)), -1)
    key = jax.random.key(19)
    alone = [BilinearDesigner(jax.random.key(k), 5, 3.0, target_length=0) for k in (20, 21)]
    loss = PooledDistogramLoss(alone, names=("a", "b"), output_loss=WithinBinderContact())
    pool = loss.evaluate_one(x, key=key)[1]["pool"]
    assert set(pool) == {"members", "disagreement_binder"}
    outputs = [
        member.output(member.trunk(x, key=key), None, requirements=OutputRequirements(distogram=True))
        for member in alone
    ]
    _, disagreement = pool_distograms(outputs, [0.5, 0.5])
    distinct = ~np.eye(5, dtype=bool)
    np.testing.assert_allclose(pool["disagreement_binder"], np.asarray(disagreement)[distinct].mean(), rtol=1e-5)


class PrecisionRecorder(BilinearDesigner):
    __init__ = BilinearDesigner.__init__

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array | None) -> jax.Array:
        SEEN.append(jax.config.jax_default_matmul_precision)
        return super().trunk(sequence, key=key)


SEEN: list = []


def test_each_member_runs_at_its_own_matrix_precision():
    SEEN.clear()
    members = [
        PrecisionRecorder(jax.random.key(22), 5, 1.0, evaluation=EvaluationOptions(matmul_precision="highest")),
        PrecisionRecorder(jax.random.key(23), 5, 1.0),
    ]
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=BinderTargetContact())
    loss.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(24))
    assert SEEN == ["highest", "highest"]


@pytest.mark.parametrize(
    "term",
    [
        TargetTemplateDistogram(jnp.zeros((7, 3))),
        DistogramRadiusOfGyration(),
        ESMFoldInterContact(contact_distance=25.0),
    ],
)
def test_terms_that_need_native_distances_are_routed_to_members(term):
    members = [BilinearDesigner(jax.random.key(k), 5, 1.0, layout="opendde") for k in (25, 26)]
    automatic = PooledDistogramLoss(members, names=("a", "b"), output_loss=term)
    manual = PooledDistogramLoss(members, names=("a", "b"), output_loss=OutputCombination((), ()), member_loss=term)
    assert automatic.routing == {"pooled": None, "sequence": None, "member": term}
    x = jnp.full((5, 20), 0.05)
    key = jax.random.key(26)
    for actual, expected in zip(
        jax.tree.leaves(jax.value_and_grad(lambda x: automatic.evaluate_one(x, key=key)[0])(x)),
        jax.tree.leaves(jax.value_and_grad(lambda x: manual.evaluate_one(x, key=key)[0])(x)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_a_template_restraint_scores_each_members_own_distogram_as_member_loss():
    members = [BilinearDesigner(jax.random.key(k), 5, 1.0, layout) for k, layout in ((27, "protenix2"), (28, "boltz2"))]
    template = TargetTemplateDistogram(jax.random.uniform(jax.random.key(29), (7, 3), maxval=30.0))
    loss = PooledDistogramLoss(
        members, names=("a", "b"), output_loss=ESMFoldInterContact(contact_distance=20.0), member_loss=template
    )
    x = jnp.full((5, 20), 0.05)
    value, aux = loss.evaluate_one(x, key=jax.random.key(30))
    assert np.isfinite(float(value))
    own = [m.output(m.trunk(x, key=None), None, requirements=OutputRequirements(distogram=True)) for m in members]
    expected = [template(x, o, key=jax.random.key(0))[0] for o in own]
    np.testing.assert_allclose(aux["structure"]["template_distogram"], np.mean(expected), rtol=1e-5)


def test_member_terms_record_each_members_values_and_the_mean_of_their_losses():
    members = [
        BilinearDesigner(jax.random.key(k), 5, gain, layout)
        for k, gain, layout in ((57, 1.0, "protenix2"), (58, 4.0, "esmfold2"))
    ]
    x = jax.nn.softmax(3 * jax.random.normal(jax.random.key(59), (5, 20)), -1)
    own = [m.output(m.trunk(x, key=None), None, requirements=OutputRequirements(distogram=True)) for m in members]
    probe = DistogramRadiusOfGyration(target_radius=0.0)
    radii = [float(probe(x, o, key=jax.random.key(0))[1]["radius_of_gyration"]) for o in own]
    assert abs(radii[0] - radii[1]) > 1.0
    term = DistogramRadiusOfGyration(target_radius=float(np.mean(radii)))
    losses = [float(term(x, o, key=jax.random.key(0))[0]) for o in own]
    weights = (0.25, 0.75)
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=BinderTargetContact() + 2 * term, weights=weights)
    _, aux = loss.evaluate_one(x, key=jax.random.key(60))
    for name, radius, member_loss in zip(loss.names, radii, losses, strict=True):
        recorded = aux["pool"]["members"][name]["structure"]["1"]
        np.testing.assert_allclose(recorded["radius_of_gyration"], radius, rtol=1e-5)
        np.testing.assert_allclose(recorded["loss"], member_loss, rtol=1e-5, atol=1e-6)
    mean = aux["structure"]["1"]
    np.testing.assert_allclose(mean["loss"], np.dot(weights, losses), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mean["radius_of_gyration"], np.dot(weights, radii), rtol=1e-5)
    assert float(jax.nn.elu(mean["radius_of_gyration"] - term.target_radius)) < float(mean["loss"]) - 1e-2


@pytest.mark.parametrize("mode", ["distribution", "loss"])
def test_a_term_with_fixed_bins_reads_one_layout_pooled_and_on_the_grid(mode):
    members = [
        BilinearDesigner(jax.random.key(k), 5, 1.0, layout) for k, layout in ((31, "protenix2"), (32, "esmfold2"))
    ]
    target = jnp.concatenate(
        [jax.nn.softmax(jax.random.normal(jax.random.key(33), (len(GRID_EDGES) - 1,))), jnp.zeros(1)]
    )
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=DistogramCE(target), mode=mode)
    value, aux = loss.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(34))
    assert np.isfinite(float(value))
    assert set(aux["pool"]["members"]) == {"a", "b"}


SEQUENCE_CALLS: list = []


class SequenceProbe(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements()

    def __call__(self, sequence, output, *, key):
        SEQUENCE_CALLS.append(1)
        draw = jax.random.uniform(key)
        value = jnp.square(sequence).sum() * draw
        return value, {"prior": value, "draw": draw}


class NativeProbe(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements(distogram=True)

    def __call__(self, sequence, output, *, key):
        draw = jax.random.uniform(key)
        value = output.distogram_logits[..., 0].mean() * draw
        return value, {"native": value, "draw": draw}


@pytest.mark.parametrize("mode", ["distribution", "loss"])
def test_mixed_objective_matches_a_manual_split_and_respects_member_options(monkeypatch, mode):
    sample_calls = []
    sample = StructureDesigner.sample

    def recorded(self, state, *, key):
        sample_calls.append(self.num_samples)
        return sample(self, state, key=key)

    monkeypatch.setattr(StructureDesigner, "sample", recorded)
    members = [
        StructureDesigner(
            jax.random.key(k),
            5,
            gain,
            layout,
            evaluation=EvaluationOptions(num_samples=samples),
            gradients=GradientPolicy(coordinate_gradients=True),
        )
        for k, gain, layout, samples in ((35, 1.0, "protenix2", 1), (36, 2.0, "esmfold2", 3))
    ]
    contact = 2 * BinderTargetContact()
    native = (
        0.4 * TargetTemplateDistogram(jax.random.normal(jax.random.key(37), (7, 3)))
        + 0.2 * ActualRadiusOfGyration(4.0)
        + 0.1 * PLDDTLoss()
    )
    prior = 0.3 * UnigramExcess()
    terms = contact + native + prior
    kwargs: dict[str, Any] = {"names": ("a", "b"), "weights": (0.3, 0.7), "mode": mode}
    automatic = PooledDistogramLoss(members, output_loss=terms, **kwargs)
    manual = PooledDistogramLoss(members, output_loss=contact + prior, member_loss=native, **kwargs)
    assert all(actual is original for actual, original in zip(automatic.members, members, strict=True))
    assert all(isinstance(m.terms, BinderTargetContact) for m in automatic.members)
    automatic.validate_requirements()
    x, key = jnp.full((5, 20), 0.05), jax.random.key(38)
    _, aux = automatic.evaluate_one(x, key=key)
    assert sample_calls == [1, 3]
    assert set(aux["structure"]) == {"1", "2", "3"}
    assert set(aux["sequence"]) == {"4"}
    for actual, expected in zip(
        jax.tree.leaves(jax.value_and_grad(lambda p: automatic.evaluate_one(p, key=key)[0])(x)),
        jax.tree.leaves(jax.value_and_grad(lambda p: manual.evaluate_one(p, key=key)[0])(x)),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_nested_weights_metric_paths_and_random_keys_survive_routing_and_weight_updates():
    members = [BilinearDesigner(jax.random.key(k), 5, gain) for k, gain in ((39, 1.0), (40, 2.0))]
    contact, prior, native = BinderTargetContact(), SequenceProbe(), NativeProbe()
    inner = OutputCombination((prior, native), (jnp.array(3.0), jnp.array(5.0)))
    terms = OutputCombination((contact, inner), (jnp.array(2.0), jnp.array(4.0)))
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=terms, weights=(0.25, 0.75))
    x, key = jnp.full((5, 20), 0.05), jax.random.key(41)
    SEQUENCE_CALLS.clear()
    _, aux = loss.evaluate_one(x, key=key)
    assert len(SEQUENCE_CALLS) == 1
    assert set(aux["sequence"]["1"]) == {"0"}
    assert set(aux["structure"]["1"]) == {"1"}
    pooled_key = jax.random.fold_in(key, 2)
    prior_key = jax.random.fold_in(pooled_key, 1)
    np.testing.assert_array_equal(aux["sequence"]["1"]["0"]["draw"], jax.random.uniform(prior_key))

    def reference(p, outer_weight):
        outputs = [
            m.output(m.trunk(p, key=None), None, requirements=OutputRequirements(distogram=True)) for m in members
        ]
        pooled, _ = pool_distograms(outputs, (0.25, 0.75))
        result = 2 * contact(p, pooled, key=pooled_key)[0]
        result += outer_weight * 3 * prior(p, pooled, key=prior_key)[0]
        for i, (m, out, w) in enumerate(zip(members, outputs, (0.25, 0.75), strict=True)):
            member_key = m.evaluation.keys(jax.random.fold_in(key, i))[2]
            native_key = jax.random.fold_in(jax.random.fold_in(member_key, 1), 1)
            result += w * outer_weight * 5 * native(p, out, key=native_key)[0]
        return result

    run = eqx.filter_jit(lambda f, p: jax.value_and_grad(lambda q: f.evaluate_one(q, key=key)[0])(p))
    for weight in (4.0, 0.5):
        updated = eqx.tree_at(lambda f: f.output_loss.weights[1], loss, jnp.array(weight))
        for actual, expected in zip(
            jax.tree.leaves(run(updated, x)),
            jax.tree.leaves(jax.value_and_grad(lambda p, weight=weight: reference(p, weight))(x)),
            strict=True,
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("mode", ["distribution", "loss"])
@pytest.mark.parametrize(
    ("structural", "samples", "randomness", "explicit_count"),
    [
        (False, 1, "independent", 1),
        (False, 1, "independent", 2),
        (True, 1, "boltz2_legacy", 2),
        (True, 3, "independent", 2),
    ],
)
def test_routed_and_explicit_member_terms_have_independent_keys(
    monkeypatch, on_cpu, mode, structural, samples, randomness, explicit_count
):
    read: list[tuple[int, ...]] = []

    class KeyProbe(NativeProbe):
        @property
        def requirements(self):
            return OutputRequirements(distogram=True, backbone=structural)

        def __call__(self, sequence, output, *, key):
            jax.debug.callback(lambda data: read.append(tuple(np.asarray(data).tolist())), jax.random.key_data(key))
            return super().__call__(sequence, output, key=key)

    sample_calls = []
    sample = StructureDesigner.sample

    def recorded(self, state, *, key):
        sample_calls.append(self.num_samples)
        return sample(self, state, key=key)

    monkeypatch.setattr(StructureDesigner, "sample", recorded)
    options = EvaluationOptions(num_samples=samples, randomness=randomness, sample_aux="multiple")
    members = [StructureDesigner(jax.random.key(k), 5, 1.0, evaluation=options) for k in (53, 54)]
    probe = KeyProbe()
    nested = OutputCombination((probe, probe), (jnp.array(2.0), jnp.array(3.0)))
    objective = OutputCombination((BinderTargetContact(), nested), (jnp.array(1.0), jnp.array(4.0)))
    explicit = probe if explicit_count == 1 else 5 * probe + 7 * probe
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=objective, member_loss=explicit, mode=mode)
    jitted = eqx.filter_jit(lambda f, x, k: f.evaluate_one(x, key=k))
    x, key = jnp.full((5, 20), 0.05), jax.random.key(55)

    def run(k):
        read.clear()
        result = jitted(loss, x, k)
        jax.effects_barrier()
        return result, list(read)

    (value, aux), seen = run(key)
    assert np.isfinite(value)
    assert sample_calls == ([samples, samples] if structural else [])
    for name in loss.names:
        member = aux["pool"]["members"][name]["structure"]
        assert set(member) == {str(i) for i in range(explicit_count + 1)}
        assert set(member["0"]["1"]) == {"0", "1"}
        assert all(np.ndim(leaf) == 0 for leaf in jax.tree.leaves(member))
    assert len(seen) == len(set(seen)) == 2 * (2 + explicit_count) * (samples if structural else 1)
    again, seen_again = run(key)
    for actual, expected in zip(jax.tree.leaves(again), jax.tree.leaves((value, aux)), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert set(seen_again) == set(seen)
    _, different = run(jax.random.key(56))
    assert set(seen).isdisjoint(different)


@pytest.mark.parametrize("mode", ["distribution", "loss"])
def test_sequence_only_and_empty_objectives_have_no_member_terms(mode):
    members = [BilinearDesigner(jax.random.key(k), 5, 1.0) for k in (42, 43)]
    x, key = jnp.full((5, 20), 0.05), jax.random.key(44)
    prior = SequenceProbe()
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=prior, mode=mode)
    SEQUENCE_CALLS.clear()
    value, aux = loss.evaluate_one(x, key=key)
    assert len(SEQUENCE_CALLS) == 1
    assert set(aux) == {"sequence", "pool"}
    assert aux["pool"]["members"] == {"a": {}, "b": {}}
    expected = prior(x, None, key=jax.random.fold_in(key, 2))[0]
    np.testing.assert_allclose(value, expected)
    empty = PooledDistogramLoss(members, names=("a", "b"), output_loss=OutputCombination((), ()), mode=mode)
    value, gradient = jax.value_and_grad(lambda p: empty.evaluate_one(p, key=key)[0])(x)
    assert value == 0
    np.testing.assert_array_equal(gradient, 0)


def test_member_loss_can_force_an_otherwise_poolable_term_to_use_native_bins():
    members = [BilinearDesigner(jax.random.key(k), 5, 1.0, layout) for k, layout in ((45, "boltz2"), (46, "esmfold2"))]
    contact = BinderTargetContact()
    template = TargetTemplateDistogram(jnp.zeros((7, 3)))
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=template, member_loss=contact)
    x, key = jnp.full((5, 20), 0.05), jax.random.key(47)

    def reference(p):
        outputs = [
            m.output(m.trunk(p, key=None), None, requirements=OutputRequirements(distogram=True)) for m in members
        ]
        return sum((template + contact)(p, out, key=key)[0] for out in outputs) / 2

    actual = jax.value_and_grad(lambda p: loss.evaluate_one(p, key=key)[0])(x)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(jax.value_and_grad(reference)(x)), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    ("count", "kwargs", "message"),
    [
        (1, {"names": ("a",)}, "two or more members"),
        (2, {"names": ("a",)}, "own name"),
        (2, {"names": ("a", "a")}, "own name"),
        (2, {"weights": (1.0,)}, "one weight per member"),
        (2, {"weights": (0.5, 0.25)}, "sum to one"),
        (2, {"weights": (float("nan"), 0.5)}, "positive"),
        (2, {"mode": "unknown"}, "unknown pooling mode"),
        (2, {"edges": GRID_EDGES[:-1]}, "from 0 to FAR"),
        (2, {"output_loss": ESMFoldInterContact(contact_distance=float("nan"))}, "positive finite"),
        (2, {"output_loss": ESMFoldInterContact(contact_distance=-1.0)}, "positive finite"),
        (2, {"output_loss": DistogramCE(jnp.ones(64))}, "81 bins"),
        (2, {"output_loss": DistogramCE(jnp.ones((1, 1, 1, len(GRID_EDGES))))}, "81 bins"),
        (2, {"output_loss": DistogramCE(jnp.zeros((2, 3, len(GRID_EDGES))))}, "pooled binder distogram"),
        (
            2,
            {
                "output_loss": DistogramCE(jnp.zeros((2, len(GRID_EDGES))))
                + DistogramCE(jnp.zeros((3, len(GRID_EDGES))))
            },
            "pooled binder distogram",
        ),
        (2, {"output_loss": DistogramCE(jnp.ones(len(GRID_EDGES)))}, "disagreement bin"),
        (2, {"output_loss": DistogramCE(jnp.array(1.0))}, "disagreement bin"),
    ],
)
def test_invalid_pool_arguments_fail_before_any_factory_runs(count, kwargs, message):
    def forbidden(terms):
        raise AssertionError("invalid pool arguments must not build a member")

    kwargs = {"names": ("a", "b"), "output_loss": BinderTargetContact()} | kwargs
    with pytest.raises(ValueError, match=message):
        PooledDistogramLoss.from_factories([forbidden] * count, **kwargs)


class SampledDistogramDesigner(BilinearDesigner):
    __init__ = BilinearDesigner.__init__

    def _needs_coordinates(self, required: OutputRequirements) -> bool:
        return required.distogram


@pytest.mark.parametrize(
    ("designer", "term", "message"),
    [
        (SampledDistogramDesigner, BinderTargetContact(), r"member 'a'.*sampled coordinates"),
        (BilinearDesigner, DistogramCE(jnp.zeros((2, len(GRID_EDGES)))), "pooled binder distogram"),
        (BilinearDesigner, ActualRadiusOfGyration(4.0), r"member 'a'.*backbone"),
        (StructureDesigner, ActualRadiusOfGyration(4.0), "coordinate_gradients=True"),
    ],
)
def test_an_invalid_member_stops_the_remaining_factories(designer, term, message):
    calls = []

    def first(terms):
        calls.append("a")
        return designer(jax.random.key(52), 5, 1.0)

    def forbidden(terms):
        raise AssertionError("an invalid member must stop construction of later members")

    with pytest.raises(ValueError, match=message):
        PooledDistogramLoss.from_factories([first, forbidden], names=("a", "b"), output_loss=term)
    assert calls == ["a"]


@pytest.mark.parametrize("structural", [False, True])
def test_factories_receive_only_the_member_objective_and_can_set_its_gradient_policy(structural):
    requirements = []

    def factory(terms):
        requirements.append(terms.requirements)
        return StructureDesigner(
            jax.random.key(50),
            5,
            1.0,
            gradients=GradientPolicy(coordinate_gradients=terms.requirements.coordinate_gradients),
        )

    terms = BinderTargetContact() + SequenceProbe()
    if structural:
        terms += 0.2 * ActualRadiusOfGyration(4.0)
    loss = PooledDistogramLoss.from_factories([factory, factory], names=("a", "b"), output_loss=terms)
    expected = ActualRadiusOfGyration(4.0).requirements if structural else OutputRequirements()
    assert requirements == [expected, expected]
    assert all(member.gradients.coordinate_gradients == structural for member in loss.members)
    value, _ = loss.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(51))
    assert np.isfinite(value)


def test_open_bin_never_leaks_below_the_grid_and_short_members_are_refused():
    protenix_bounds = jnp.asarray(LAYOUTS["protenix2"][1], jnp.float32)
    shares = np.asarray(rebinning(protenix_bounds, GRID_EDGES))
    np.testing.assert_array_equal(shares[-1, :-1], 0.0)
    assert shares[-1, -1] == 1.0

    def far_contact_loss(logits_a, logits_b):
        pooled, _ = pool_distograms([output(logits_a, "protenix2", 3), output(logits_b, "boltz2", 3)], [0.5, 0.5])
        return ESMFoldInterContact(contact_distance=20.0)(pooled.full_sequence[:3], pooled, key=jax.random.key(0))[0]

    far = jnp.broadcast_to(jnp.zeros(64).at[-1].set(20.0), (6, 6, 64))
    val, (ga, gb) = jax.value_and_grad(far_contact_loss, argnums=(0, 1))(far, far)
    assert np.isfinite(float(val))
    assert float(ga[3, 0, -1]) > 0
    assert float(gb[3, 0, -1]) > 0

    grid_22 = np.concatenate([[0.0], np.arange(2.0, 22.0 + 1e-6, 0.25), [FAR]])
    with pytest.raises(ValueError, match="short of the grid"):
        rebinning(protenix_bounds, grid_22)
    with pytest.raises(ValueError, match=r"member 'a'.*short of the grid"):
        PooledDistogramLoss(
            [
                BilinearDesigner(jax.random.key(61), 5, 1.0, "protenix2"),
                BilinearDesigner(jax.random.key(62), 5, 1.0, "boltz2"),
            ],
            names=("a", "b"),
            output_loss=BinderTargetContact(),
            edges=grid_22,
        )
    long_members = [
        BilinearDesigner(jax.random.key(63), 5, 1.0, "boltz2"),
        BilinearDesigner(jax.random.key(64), 5, 1.0, "opendde"),
    ]
    pooled_22 = PooledDistogramLoss(
        long_members, names=("a", "b"), output_loss=ESMFoldInterContact(contact_distance=22.0), edges=grid_22
    )
    assert pooled_22.routing["pooled"] is not None
    assert np.isfinite(float(pooled_22.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(65))[0]))


def test_routed_and_member_wrappers_forward_cutoffs_metadata_and_validate_member_reach():
    mixed = BinderTargetContact(14.0) + ESMFoldInterContact(25.0) + SampledBinderTargetContact()
    routed_members = [
        StructureDesigner(jax.random.key(k), 5, 1.0, "opendde", gradients=GradientPolicy(coordinate_gradients=True))
        for k in (68, 69)
    ]
    pool = PooledDistogramLoss(routed_members, names=("a", "b"), output_loss=mixed)
    routed = pool.member_terms
    assert routed is not None
    assert routed.distogram_cutoffs == (25.0,)
    assert routed.requires_structure
    assert not routed.requires_confidence
    assert routed.backbone_atoms == ("CA",)

    combined = PooledDistogramLoss(
        routed_members,
        names=("a", "b"),
        output_loss=BinderTargetContact(14.0) + ActualRadiusOfGyration(4.0),
        member_loss=StrandLoss(min_distance=24.0),
    )
    member_loss = combined.member_terms
    assert member_loss is not None
    assert member_loss.distogram_cutoffs == (24.0,)
    assert member_loss.requires_structure
    assert not member_loss.requires_sequence
    assert member_loss.backbone_atoms == ("CA",)
    seq_combined = PooledDistogramLoss(
        routed_members,
        names=("a", "b"),
        output_loss=BinderTargetContact(14.0) + ActualRadiusOfGyration(4.0),
        member_loss=UnigramExcess(),
    )
    assert seq_combined.member_terms is not None
    assert seq_combined.member_terms.requires_sequence

    short_members = [BilinearDesigner(jax.random.key(k), 5, 1.0, "protenix2") for k in (70, 71)]
    for output_loss, explicit_member in (
        (ESMFoldInterContact(contact_distance=22.0), None),
        (BinderTargetContact(14.0) + ESMFoldInterContact(contact_distance=25.0), None),
        (BinderTargetContact(14.0), StrandLoss(min_distance=22.0)),
    ):
        with pytest.raises(ValueError, match=r"member 'a'.*last finite boundary"):
            PooledDistogramLoss(short_members, names=("a", "b"), output_loss=output_loss, member_loss=explicit_member)

    seen_cutoffs = []

    def checking_factory(terms):
        seen_cutoffs.append(terms.distogram_cutoffs)
        return BilinearDesigner(jax.random.key(72), 5, 1.0, "opendde")

    PooledDistogramLoss.from_factories(
        [checking_factory, checking_factory],
        names=("a", "b"),
        output_loss=BinderTargetContact(14.0) + ESMFoldInterContact(25.0),
        member_loss=StrandLoss(min_distance=24.0),
    )
    assert seen_cutoffs == [(25.0, 24.0), (25.0, 24.0)]


@pytest.mark.parametrize("mode", ["distribution", "loss"])
def test_single_leaf_terms_record_their_own_loss_beside_their_metrics(mode):
    members = [
        StructureDesigner(
            jax.random.key(k),
            5,
            gain,
            layout,
            evaluation=EvaluationOptions(num_samples=samples),
            gradients=GradientPolicy(coordinate_gradients=True),
        )
        for k, gain, layout, samples in ((73, 1.0, "protenix2", 1), (74, 3.0, "esmfold2", 3))
    ]
    x, key = jax.nn.softmax(2 * jax.random.normal(jax.random.key(75), (5, 20)), -1), jax.random.key(76)
    weights = (0.25, 0.75)

    rg = DistogramRadiusOfGyration(target_radius=8.0)
    p_rg = PooledDistogramLoss(members, names=("a", "b"), output_loss=rg, weights=weights, mode=mode)
    val_rg, aux_rg = p_rg.evaluate_one(x, key=key)
    np.testing.assert_allclose(aux_rg["structure"]["loss"], val_rg, rtol=1e-5, atol=1e-6)
    member_rg_losses = [aux_rg["pool"]["members"][n]["structure"]["loss"] for n in p_rg.names]
    np.testing.assert_allclose(val_rg, np.dot(weights, member_rg_losses), rtol=1e-5, atol=1e-6)

    act = ActualRadiusOfGyration(target_radius=5.0)
    p_act = PooledDistogramLoss(
        members, names=("a", "b"), output_loss=BinderTargetContact(), member_loss=act, weights=weights, mode=mode
    )
    _, aux_act = p_act.evaluate_one(x, key=key)
    member_act_losses = [aux_act["pool"]["members"][n]["structure"]["loss"] for n in p_act.names]
    np.testing.assert_allclose(aux_act["structure"]["loss"], np.dot(weights, member_act_losses), rtol=1e-5, atol=1e-6)

    p_helix = PooledDistogramLoss(members, names=("a", "b"), output_loss=HelixLoss(), weights=weights, mode=mode)
    val_h, aux_h = p_helix.evaluate_one(x, key=key)
    np.testing.assert_allclose(aux_h["loss"], val_h, rtol=1e-5, atol=1e-6)
    member_h_losses = [aux_h["pool"]["members"][n]["distogram"]["loss"] for n in p_helix.names]
    if mode == "loss":
        np.testing.assert_allclose(val_h, np.dot(weights, member_h_losses), rtol=1e-5, atol=1e-6)

    p_seq = PooledDistogramLoss(members, names=("a", "b"), output_loss=UnigramExcess(), weights=weights, mode=mode)
    val_s, aux_s = p_seq.evaluate_one(x, key=key)
    np.testing.assert_allclose(aux_s["sequence"]["loss"], val_s, rtol=1e-5, atol=1e-6)


def test_log_space_rebinning_keeps_gradients_on_sharp_and_low_precision_distograms():
    def sharp_loss(logits_a, logits_b):
        pooled, _ = pool_distograms([output(logits_a, "boltz2", 5), output(logits_b, "boltz2", 5)], [0.5, 0.5])
        return BinderTargetContact(contact_distance=8.0)(pooled.full_sequence[:5], pooled, key=jax.random.key(0))[0]

    la = jnp.full((8, 8, 64), -50.0).at[:, :, 5].set(50.0)
    lb = jnp.full((8, 8, 64), -50.0).at[:, :, 63].set(50.0)
    value, (ga, gb) = jax.value_and_grad(sharp_loss, argnums=(0, 1))(la, lb)
    assert np.isfinite(float(value))
    assert np.isfinite(ga).all()
    assert np.isfinite(gb).all()
    assert float(jnp.abs(gb).sum()) > 0.1

    for dtype in (jnp.float16, jnp.bfloat16):
        logits = jax.random.normal(jax.random.key(77), (8, 8, 64), dtype=dtype)
        m = output(logits, "boltz2", 5)
        pooled, dis = pool_distograms([m, m], [0.5, 0.5])
        grid = on_grid(m)
        assert pooled.distogram_logits is not None
        assert grid.distogram_logits is not None
        assert pooled.distogram_logits.dtype == jnp.float32
        assert grid.distogram_logits.dtype == jnp.float32
        assert jnp.isfinite(pooled.distogram_logits).all()
        assert jnp.isfinite(grid.distogram_logits).all()
        assert float(dis.max()) < 1e-5


def test_negatively_weighted_and_unresolved_cutoff_terms_route_to_members():
    members = [BilinearDesigner(jax.random.key(k), 5, 1.0, "boltz2") for k in (78, 79)]
    neg = PooledDistogramLoss(members, names=("a", "b"), output_loss=BinderTargetContact() - 0.1 * HelixLoss())
    assert isinstance(neg.routing["pooled"], OutputLoss)
    assert isinstance(neg.routing["member"], OutputLoss)
    assert neg.routing["member"].distogram_cutoffs == (6.0,)

    double_neg = OutputCombination((OutputCombination((HelixLoss(),), (jnp.array(-1.0),)),), (jnp.array(-1.0),))
    assert PooledDistogramLoss(members, names=("a", "b"), output_loss=double_neg).routing["member"] is None
    assert PooledDistogramLoss(members, names=("a", "b"), output_loss=0.0 * HelixLoss()).routing["member"] is None

    for term in (
        BinderTargetContact(contact_distance=1.0),
        HelixLoss(max_distance=1.0),
        DistogramIPTMProxy(contact_distance=2.0),
    ):
        routed = PooledDistogramLoss(members, names=("a", "b"), output_loss=term)
        assert routed.routing == {"pooled": None, "sequence": None, "member": term}


def test_validate_requirements_checks_every_member_and_evaluate_one_and_nesting():
    s_true = StructureDesigner(jax.random.key(80), 5, 1.0, gradients=GradientPolicy(coordinate_gradients=True))
    s_false = StructureDesigner(jax.random.key(81), 5, 1.0, gradients=GradientPolicy(coordinate_gradients=False))
    pool = PooledDistogramLoss([s_true, s_false], names=("a", "b"), output_loss=BinderTargetContact())

    with pytest.raises(ValueError, match=r"member 'b'.*coordinate_gradients=True"):
        PooledDistogramLoss(
            [s_true, s_false],
            names=("a", "b"),
            output_loss=BinderTargetContact(),
            member_loss=ActualRadiusOfGyration(4.0),
        )
    pool.validate_requirements(OutputRequirements(backbone=True))
    with pytest.raises(ValueError, match=r"member 'b'.*coordinate_gradients=True"):
        pool.validate_requirements(OutputRequirements(distogram=True, coordinate_gradients=True))

    mutated = eqx.tree_at(lambda p: p.member_loss, pool, ActualRadiusOfGyration(4.0), is_leaf=lambda x: x is None)
    with pytest.raises(ValueError, match=r"member 'b'.*coordinate_gradients=True"):
        mutated.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(82))

    other = PooledDistogramLoss([s_true, s_false], names=("c", "d"), output_loss=BinderTargetContact())
    with pytest.raises(ValueError, match="nested pooling"):
        PooledDistogramLoss([pool, other], names=("x", "y"), output_loss=BinderTargetContact())
    with pytest.raises(ValueError, match="nested pooling"):
        PooledDistogramLoss.from_factories(
            [lambda _: pool, lambda _: other], names=("x", "y"), output_loss=BinderTargetContact()
        )


@pytest.mark.parametrize(
    ("structural", "samples", "sample_aux"), [(False, 1, "always"), (True, 1, "multiple"), (True, 2, "always")]
)
def test_member_term_with_a_metric_named_samples_is_not_corrupted(structural, samples, sample_aux):
    class SamplesNamedMetric(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(distogram=True, backbone=structural)

        def __call__(self, sequence, output, *, key):
            value = output.distogram_logits.mean()
            return value, {"samples": value}

    options = EvaluationOptions(num_samples=samples, sample_aux=sample_aux)
    members = [StructureDesigner(jax.random.key(k), 5, 1.0, evaluation=options) for k in (83, 84)]
    pool = PooledDistogramLoss(members, names=("a", "b"), output_loss=SamplesNamedMetric())
    value, aux = pool.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(85))
    assert np.isfinite(float(value))
    np.testing.assert_allclose(aux["structure"]["samples"], value, rtol=1e-5)
    np.testing.assert_allclose(aux["structure"]["loss"], value, rtol=1e-5)


def test_rebinning_and_boundary_and_tracer_and_aux_edge_cases():
    np.testing.assert_allclose(
        rebinning(jnp.array([2, 10, 22]), GRID_EDGES),
        rebinning(jnp.array([2.0, 10.0, 22.0]), GRID_EDGES),
        atol=1e-6,
    )
    for bad_bounds in (jnp.array([0.0, 2.0, 22.0]), jnp.array([2.0, 22.0, FAR]), jnp.array([22.0, 2.0])):
        with pytest.raises(ValueError, match="distogram boundaries"):
            bin_edges(bad_bounds)
        with pytest.raises(ValueError, match="distogram boundaries"):
            rebinning(bad_bounds, GRID_EDGES)

    with pytest.raises(ValueError, match="at least one member"):
        pool_distograms([], [])
    m = output(_logits(86, "boltz2"), "boltz2", 5)
    assert m.distogram_boundaries is not None
    with pytest.raises(ValueError, match="distogram_boundaries"):
        on_grid(eqx.tree_at(lambda o: o.distogram_boundaries, m, m.distogram_boundaries[:-1]))

    members = [BilinearDesigner(jax.random.key(k), 5, 1.0) for k in (87, 88)]
    with pytest.raises(ValueError, match="concrete grid edges"):
        jax.jit(lambda e: PooledDistogramLoss(members, names=("a", "b"), output_loss=BinderTargetContact(), edges=e))(
            jnp.asarray(GRID_EDGES)
        )
    with pytest.raises(ValueError, match="concrete weights"):
        jax.jit(lambda w: PooledDistogramLoss(members, names=("a", "b"), output_loss=w * BinderTargetContact()))(
            jnp.array(1.0)
        )

    valid_target = jnp.concatenate([jnp.full(len(GRID_EDGES) - 1, 1 / (len(GRID_EDGES) - 1)), jnp.zeros(1)])
    for output_loss, explicit_member in (
        (DistogramCE(valid_target, label="pool"), None),
        (DistogramCE(valid_target, label="structure"), DistogramRadiusOfGyration()),
    ):
        clashing = PooledDistogramLoss(members, names=("a", "b"), output_loss=output_loss, member_loss=explicit_member)
        with pytest.raises(ValueError, match="reserved pool metric names"):
            clashing.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(89))

    class NonScalarSequence(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements()

        def __call__(self, sequence, output, *, key):
            return jnp.ones((1,)), {"bad": jnp.array(0.0)}

    bad_seq = PooledDistogramLoss(members, names=("a", "b"), output_loss=NonScalarSequence())
    with pytest.raises(ValueError, match="scalar"):
        bad_seq.evaluate_one(jnp.full((5, 20), 0.05), key=jax.random.key(90))


@pytest.mark.parametrize("mode", ["distribution", "loss"])
@pytest.mark.parametrize("isolate", [False, True])
@pytest.mark.parametrize(("structural", "coordinate_gradients"), [(False, False), (True, False), (True, True)])
def test_member_checkpointing_and_isolation_preserve_values_aux_and_gradients(
    monkeypatch, mode, isolate, structural, coordinate_gradients
):
    monkeypatch.setattr(evaluation, "_isolates", lambda: isolate)
    policy = GradientPolicy(coordinate_gradients=coordinate_gradients)

    def build(remat: bool, terms: OutputLoss) -> PooledDistogramLoss:
        members = [
            StructureDesigner(
                jax.random.key(k),
                5,
                gain,
                layout,
                evaluation=EvaluationOptions(remat=remat, num_samples=2 if structural else 1),
                gradients=policy,
            )
            for k, gain, layout in ((91, 1.0, "protenix2"), (92, 2.5, "boltz2"))
        ]
        return PooledDistogramLoss(members, names=("a", "b"), output_loss=terms, weights=(0.35, 0.65), mode=mode)

    terms: OutputLoss = BinderTargetContact() + 0.2 * UnigramExcess()
    if structural:
        terms = terms + 0.3 * PLDDTLoss()
        if coordinate_gradients:
            terms = terms + 0.1 * ActualRadiusOfGyration(4.0)

    checkpointed, plain = build(True, terms), build(False, terms)
    x = jax.nn.softmax(jax.random.normal(jax.random.key(93), (5, 20)), -1)
    key = jax.random.key(94)

    def objective(loss: PooledDistogramLoss, p: jax.Array) -> tuple:
        value, aux = loss.evaluate_one(p, key=key)
        # Also differentiate an aux leaf alongside value so checkpointing preserves aux VJPs.
        return value + 0.25 * aux["pool"]["disagreement_binder_target"], aux

    got = jax.value_and_grad(lambda p: objective(checkpointed, p), has_aux=True)(x)
    ref = jax.value_and_grad(lambda p: objective(plain, p), has_aux=True)(x)
    assert jax.tree.structure(got) == jax.tree.structure(ref)
    for actual, expected in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    if structural and not coordinate_gradients and mode == "distribution":
        grad_of_jit = jax.grad(jax.jit(lambda p: checkpointed.evaluate_one(p, key=key)[0]))(x)
        ref_grad = jax.grad(lambda p: plain.evaluate_one(p, key=key)[0])(x)
        np.testing.assert_allclose(grad_of_jit, ref_grad, rtol=2e-5, atol=2e-6)


def test_members_evaluate_and_rematerialize_sequentially(monkeypatch):
    trace: list[tuple[str, str]] = []

    class TaggedDesigner(StructureDesigner):
        tag: str = eqx.field(static=True)

        def __init__(self, tag: str, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.tag = tag

        def trunk(self, sequence, /, *, key=None):
            trace.append((self.tag, "trunk"))
            base = super().trunk(sequence, key=key)
            return split_recycling(
                lambda b: 0.05 * jnp.cbrt(b),
                lambda early: base + early + 0.1 * jnp.tanh(base),
                2,
                base,
            )

        def sample(self, state, *, key):
            trace.append((self.tag, "sample"))
            base = super().sample(state, key=key)
            return base + 0.01 * jnp.arcsinh(base)

    def collect_trunk_remats(jaxpr):
        found = []
        for eqn in jaxpr.eqns:
            if (
                eqn.primitive.name == "remat2"
                and eqn.params.get("differentiated")
                and "tanh" in str(eqn.params["jaxpr"])
            ):
                found.append(eqn)
            for sub in jax_core.jaxprs_in_params(eqn.params):
                found.extend(collect_trunk_remats(sub))
        return found

    x = jax.nn.softmax(jax.random.normal(jax.random.key(95), (5, 20)), -1)
    key = jax.random.key(96)

    def make_pool(remats: tuple[bool, bool], terms: OutputLoss | None = None) -> PooledDistogramLoss:
        members = [
            TaggedDesigner(
                name,
                jax.random.key(k),
                5,
                gain,
                layout,
                evaluation=EvaluationOptions(remat=remat, num_samples=2),
            )
            for (name, k, gain, layout), remat in zip(
                (("a", 97, 1.0, "protenix2"), ("b", 98, 2.0, "boltz2")), remats, strict=True
            )
        ]
        return PooledDistogramLoss(
            members, names=("a", "b"), output_loss=BinderTargetContact() + PLDDTLoss() if terms is None else terms
        )

    # Member 'a' finishes trunk + sample before member 'b' starts trunk (states are not held across members).
    monkeypatch.setattr(evaluation, "_isolates", lambda: False)
    pool_remat, pool_no_remat = make_pool((True, True)), make_pool((False, False))
    trace.clear()
    pool_remat.evaluate_one(x, key=key)
    assert trace == [("a", "trunk"), ("a", "sample"), ("b", "trunk"), ("b", "sample")]

    # Per-member backward remat2 rematerializes each member's final trunk ('tanh') independently, while saving
    # detached early-recycle state ('cbrt') and [S, A, 3] coords ('asinh') so backward recomputes neither.
    vg_remat = jax.value_and_grad(lambda p: pool_remat.evaluate_one(p, key=key), has_aux=True)
    jp_remat = jax.make_jaxpr(vg_remat)(x)
    assert sum(1 for eqn in jp_remat.eqns if eqn.primitive.name == "cond") == 0
    assert "asinh" in str(jp_remat.jaxpr)
    assert "cbrt" in str(jp_remat.jaxpr)
    remats = collect_trunk_remats(jp_remat.jaxpr)
    assert len(remats) == 2
    assert all("asinh" not in str(r.params["jaxpr"]) and "cbrt" not in str(r.params["jaxpr"]) for r in remats)

    # End-to-end batched value_and_grad matches both without isolation (CPU/MLX) and with nested GPU isolation.
    for isolate in (False, True):
        monkeypatch.setattr(evaluation, "_isolates", lambda iso=isolate: iso)
        for actual, expected in zip(
            jax.tree.leaves(batch_value_and_grad(pool_remat, x[None], key[None])),
            jax.tree.leaves(batch_value_and_grad(pool_no_remat, x[None], key[None])),
            strict=True,
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    # On GPU (_isolates=True), each checkpointed member's forward and backward live in separate cond / case branches.
    monkeypatch.setattr(evaluation, "_isolates", lambda: True)
    vg_iso = jax.value_and_grad(lambda p: pool_remat.evaluate_one(p, key=key), has_aux=True)
    jp_iso = jax.make_jaxpr(vg_iso)(x)
    assert sum(1 for eqn in jp_iso.eqns if eqn.primitive.name == "cond") == 4
    assert len(collect_trunk_remats(jp_iso.jaxpr)) == 2
    assert "stablehlo.case" in jax.jit(vg_iso).lower(x).as_text()

    # Member-only objective (pooled_loss is None) matches under checkpointing and isolation.
    member_only_got = jax.value_and_grad(
        lambda p: make_pool((True, True), PLDDTLoss()).evaluate_one(p, key=key), has_aux=True
    )(x)
    member_only_ref = jax.value_and_grad(
        lambda p: make_pool((False, False), PLDDTLoss()).evaluate_one(p, key=key), has_aux=True
    )(x)
    for actual, expected in zip(jax.tree.leaves(member_only_got), jax.tree.leaves(member_only_ref), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    # With remat=False, per-member checkpointing and isolation are skipped; mixed remat checkpoints only its member.
    vg_no_remat = jax.value_and_grad(lambda p: pool_no_remat.evaluate_one(p, key=key), has_aux=True)
    jp_no_remat = jax.make_jaxpr(vg_no_remat)(x)
    assert sum(1 for eqn in jp_no_remat.eqns if eqn.primitive.name == "cond") == 0
    assert len(collect_trunk_remats(jp_no_remat.jaxpr)) == 0

    pool_mixed = make_pool((True, False))
    vg_mixed = jax.value_and_grad(lambda p: pool_mixed.evaluate_one(p, key=key), has_aux=True)
    jp_mixed = jax.make_jaxpr(vg_mixed)(x)
    assert sum(1 for eqn in jp_mixed.eqns if eqn.primitive.name == "cond") == 2
    assert len(collect_trunk_remats(jp_mixed.jaxpr)) == 1
    for actual, expected in zip(jax.tree.leaves(vg_mixed(x)), jax.tree.leaves(vg_no_remat(x)), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    # Member binder/target length validation still catches mismatches across checkpointed members.
    mismatched = PooledDistogramLoss(
        [
            BilinearDesigner(jax.random.key(99), 5, 1.0, target_length=7),
            BilinearDesigner(jax.random.key(100), 5, 1.0, target_length=6),
        ],
        names=("a", "b"),
        output_loss=BinderTargetContact(),
    )
    with pytest.raises(ValueError, match="same binder and target lengths"):
        mismatched.evaluate_one(x, key=key)
