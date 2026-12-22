import dataclasses

import jax
import numpy as np
import pytest

from mufold.models.proton_potts import PHDesignCriteria, PottsMPNNPHEngine, from_atom_array
from mufold.models.proton_potts.alphabet import TOKEN_TO_IDX
from mufold.models.proton_potts.design import ExplicitCenter
from mufold.models.proton_potts.tests.fixture_input import atoms
from mufold.models.proton_potts.tests.test_parity import fixture_model


@pytest.mark.parametrize("placement", ["scan_potts", "scan_mpnn", "random"])
def test_redesign_preserves_fixed_target_pins_and_mutation_budget(placement):
    inp = from_atom_array(atoms())
    engine = PottsMPNNPHEngine(model=fixture_model("randomized"))
    criteria = PHDesignCriteria(
        center_types=("HIS-P",),
        placement_by=placement,
        temperature=0.1,
        max_mutations=1,
        block_max_rounds=2,
        record_trajectory=True,
    )
    results = engine.run_ph_redesign(inp, criteria_list=[criteria], seed=5)
    repeated = engine.run_ph_redesign(inp, criteria_list=[criteria], seed=5)
    assert len(results) == 1
    out = results[0]
    assert len(out.designable) == 1
    np.testing.assert_array_equal(out.sequence[3:], inp.features.sequence[3:])
    for pin in out.pins:
        assert int(out.sequence[pin.position]) == TOKEN_TO_IDX[pin.protonation_type]
    mutable = set(out.designable) | {p.position for p in out.pins}
    for position in range(6):
        if position not in mutable:
            assert out.sequence[position] == inp.features.sequence[position]
    assert len(out.binder_sequence) == len(out.binder_tokens) == 3
    assert np.isfinite(out.objective)
    assert out.energy_trajectory
    np.testing.assert_array_equal(out.sequence, repeated[0].sequence)


def test_explicit_insertion_code_and_fixed_binder_seeds():
    resolved = atoms()
    resolved.occupancy[:] = 1
    inp = from_atom_array(resolved, designed_mask=np.array([False, True, True, False, False, False]))
    engine = PottsMPNNPHEngine(model=fixture_model("randomized"))
    criteria = PHDesignCriteria(
        explicit_centers=(ExplicitCenter(res_id=10, insertion_code="A", protonation_type="ASP-P"),),
        temperature=0,
        block_size=1,
    )
    out = engine.run_ph_redesign(inp, criteria_list=[criteria], initial_sequences=["AAA"])[0]
    assert out.pins[0].position == 1
    assert int(out.sequence[0]) == int(inp.features.sequence[0])
    assert int(out.sequence[1]) == TOKEN_TO_IDX["ASP-P"]
    with pytest.raises(ValueError, match="exactly one"):
        engine.run_ph_redesign(
            from_atom_array(resolved),
            criteria_list=[
                dataclasses.replace(
                    criteria,
                    explicit_centers=({"res_id": 10, "protonation_type": "ASP-P"},),
                )
            ],
        )


def test_model_sampling_keeps_fixed_and_incomplete_residues_and_forbids_unknown_states():
    inp = from_atom_array(atoms())
    model = fixture_model("randomized")
    out = model.sample(inp, jax.random.key(3), num_sequences=2)
    kept = [1, 3, 4, 5]
    np.testing.assert_array_equal(out.sequence[:, kept], np.broadcast_to(inp.features.sequence[kept], (2, 4)))
    assert not np.isin(np.asarray(out.sequence[:, [0, 2]]), [20, 23, 26, 29]).any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "two_phase"},
        {"combined_lambda": 2},
        {"block_size": 8},
        {"temperature": float("nan")},
        {"dep_map": {"HIS-P": ["HID"]}},
    ],
)
def test_unsupported_or_invalid_criteria_raise(kwargs):
    with pytest.raises(ValueError, match=r"supports|combined_lambda|block_size|temperature|EV6"):
        PHDesignCriteria(**kwargs)
