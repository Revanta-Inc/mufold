import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import AtomArray
from mufold.models.alphafold2.common import residue_constants as rc
from mufold.models.alphafold2.model import all_atom_multimer
from mufold.models.mpnn import packer
from mufold.models.mpnn.alphabet import RESTYPE_ALPHABET
from mufold.nn.precision import precision_jit


def _complex(sequence="KW"):
    aatype = jnp.array([rc.restype_order[aa] for aa in sequence])
    backbone = jnp.array(
        [
            [[-1.3, 0.3, 0], [0, 0, 0], [0.5, 1.4, 0], [0.2, 2.4, 0]],
            [[2.7, 0.4, 0], [4, 0.1, 0], [4.5, 1.5, 0], [4.2, 2.5, 0]],
        ],
        dtype=jnp.float32,
    )
    angles = jnp.array([[0.3, -0.8, 1.2, -1.5], [-0.4, 0.9, -1.1, 1.6]])
    torsions = jnp.concatenate(
        (packer._backbone_torsions(backbone), jnp.stack((jnp.sin(angles), jnp.cos(angles)), -1)), axis=1
    )
    xyz14 = np.asarray(packer._atom14_from_torsions(aatype, backbone, torsions))
    mask14 = np.asarray(all_atom_multimer.RESTYPE_ATOM14_MASK)[np.asarray(aatype)].astype(bool)
    xyz37 = np.zeros((2, 37, 3), np.float32)
    mask37 = np.zeros((2, 37), bool)
    atoms = AtomArray(int(mask14.sum()))
    cursor = 0
    for row, aa in enumerate(sequence):
        name = rc.restype_1to3[aa]
        for slot, atom_name in enumerate(rc.restype_name_to_atom14_names[name]):
            if not atom_name:
                continue
            index = rc.atom_order[atom_name]
            xyz37[row, index] = xyz14[row, slot]
            mask37[row, index] = True
            atoms.coord[cursor] = xyz14[row, slot]
            atoms.chain_id[cursor] = "A" if row == 0 else "B"
            atoms.res_id[cursor] = row + 1
            atoms.res_name[cursor] = name
            atoms.atom_name[cursor] = atom_name
            atoms.element[cursor] = atom_name[0]
            cursor += 1
    return sequence, xyz14, xyz37, mask37, atoms


@pytest.mark.parametrize("fixed_row", [0, 1])
def test_fixed_residue_sidechain_reaches_every_decoder_step(monkeypatch, fixed_row):
    sequence, xyz14, xyz37, mask37, _ = _complex()
    seen = []

    def encode(_params, inp):
        return jnp.zeros((2, 1)), jnp.zeros((2, 2, 1)), jnp.array([[0, 1], [1, 0]])

    def decode(_params, inp, _encoded):
        seen.append(np.asarray(inp.xyz14))
        shape = (2, 4, 3)
        return jnp.zeros(shape), jnp.ones(shape), jnp.zeros(shape)

    def sample(_key, _mean, _concentration, _logits, _num_samples):
        return jnp.full((2, 4), 2.0), jnp.full((2, 4), -3.0)

    monkeypatch.setattr(packer, "_encode", encode)
    monkeypatch.setattr(packer, "_decode", decode)
    monkeypatch.setattr(packer, "_sample_mixture", sample)
    with jax.disable_jit():
        out = packer.PackerNetwork({}).pack(
            xyz14[:, :4],
            np.array([RESTYPE_ALPHABET.index(aa) for aa in sequence]),
            np.arange(2),
            np.arange(2),
            np.zeros((2, 16, 3)),
            np.zeros((2, 16), int),
            np.zeros((2, 16), bool),
            jax.random.PRNGKey(0),
            num_steps=2,
            num_samples=1,
            fixed_mask=np.arange(2) == fixed_row,
            fixed_xyz37=xyz37,
            fixed_atom37_mask=mask37,
        )

    assert len(seen) == 2
    aa = sequence[fixed_row]
    count = sum(bool(name) for name in rc.restype_name_to_atom14_names[rc.restype_1to3[aa]])
    aatype = jnp.array([rc.restype_order[letter] for letter in sequence])
    expected_network = np.asarray(packer._network_atom14(jnp.asarray(xyz14), aatype))
    np.testing.assert_allclose(seen[0][fixed_row, :count], expected_network[fixed_row, :count], atol=2e-4)
    np.testing.assert_allclose(seen[1][fixed_row, :count], seen[0][fixed_row, :count], atol=2e-5)
    designed_row = 1 - fixed_row
    assert np.linalg.norm(seen[1][designed_row, 5:] - seen[0][designed_row, 5:]) > 0.1
    np.testing.assert_allclose(np.asarray(out.xyz14)[fixed_row, :count], xyz14[fixed_row, :count], atol=2e-4)
    np.testing.assert_array_equal(np.asarray(out.log_prob)[fixed_row], 2.0)
    np.testing.assert_array_equal(np.asarray(out.log_prob)[designed_row], -3.0)
    np.testing.assert_allclose(np.asarray(out.torsion_angles)[designed_row], 2.0)


@pytest.mark.parametrize("sequence", ["KW", "MW"])
def test_fixed_atom_array_rows_pass_full_atoms_and_require_sequence_identity(sequence):
    _, _, xyz37, mask37, atoms = _complex(sequence)
    atoms.res_name[atoms.res_name == "MET"] = "MSE"
    atoms.atom_name[atoms.atom_name == "SD"] = "SE"
    calls = []

    class CaptureModel:
        def pack(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "packed"

    result = packer.pack_side_chains(
        atoms, sequence, jax.random.PRNGKey(0), model=CaptureModel(), repack_mask=np.array([False, True])
    )
    assert result == "packed"
    _args, kwargs = calls[0]
    np.testing.assert_array_equal(kwargs["fixed_mask"], [True, False])
    np.testing.assert_array_equal(kwargs["fixed_atom37_mask"][0], mask37[0])
    np.testing.assert_allclose(kwargs["fixed_xyz37"][0, mask37[0]], xyz37[0, mask37[0]])
    packer.pack_side_chains(
        atoms, f"{sequence[0]}A", jax.random.PRNGKey(0), model=CaptureModel(), repack_mask=np.array([False, True])
    )
    with pytest.raises(ValueError, match=r"(?i)(fixed|sequence)"):
        packer.pack_side_chains(
            atoms, "AW", jax.random.PRNGKey(0), model=CaptureModel(), repack_mask=np.array([False, True])
        )
    with pytest.raises(ValueError, match="one boolean per protein residue"):
        packer.pack_side_chains(
            atoms, sequence, jax.random.PRNGKey(0), model=CaptureModel(), repack_mask=np.array([0, 1])
        )
    packer.pack_side_chains(atoms, sequence, jax.random.PRNGKey(0), model=CaptureModel())
    assert calls[-1][1]["fixed_mask"] is None


def test_fixed_residue_missing_chi_atom_is_rejected():
    sequence, _xyz14, _xyz37, _mask37, atoms = _complex()
    atoms = atoms[~((atoms.chain_id == "A") & (atoms.atom_name == "NZ"))]
    with pytest.raises(ValueError, match=r"(?i)(fixed|missing|chi)"):
        packer.pack_side_chains(
            atoms, sequence, jax.random.PRNGKey(0), model=object(), repack_mask=np.array([False, True])
        )


def test_undefined_fixed_chi_is_sampled_inside_transforms(monkeypatch):
    sequence, xyz14, xyz37, mask37, _ = _complex()
    missing = mask37.copy()
    missing[0, rc.atom_order["NZ"]] = False

    monkeypatch.setattr(
        packer, "_encode", lambda _p, _inp: (jnp.zeros((2, 1)), jnp.zeros((2, 2, 1)), jnp.array([[0, 1], [1, 0]]))
    )
    monkeypatch.setattr(packer, "_decode", lambda _p, _inp, _encoded: (jnp.zeros((2, 4, 3)),) * 3)
    monkeypatch.setattr(packer, "_sample_mixture", lambda *_: (jnp.full((2, 4), 2.0), jnp.full((2, 4), -3.0)))
    monkeypatch.setattr(packer, "_pack_jit", precision_jit(packer._pack))

    def pack(atom_mask):
        return packer.PackerNetwork({}).pack(
            xyz14[:, :4],
            np.array([RESTYPE_ALPHABET.index(aa) for aa in sequence]),
            np.arange(2),
            np.arange(2),
            np.zeros((2, 16, 3)),
            np.zeros((2, 16), int),
            np.zeros((2, 16), bool),
            jax.random.PRNGKey(0),
            num_steps=1,
            num_samples=1,
            fixed_mask=np.array([True, False]),
            fixed_xyz37=xyz37,
            fixed_atom37_mask=atom_mask,
        )

    with pytest.raises(ValueError, match="chi-defining"):
        pack(missing)
    out = jax.jit(pack)(missing)
    angles = np.asarray(out.torsion_angles)[0]
    np.testing.assert_allclose(angles[:3], [0.3, -0.8, 1.2], atol=1e-4)
    np.testing.assert_allclose(angles[3], 2.0)
    np.testing.assert_array_equal(np.asarray(out.log_prob)[0], [2.0, 2.0, 2.0, -3.0])
    assert np.isfinite(np.asarray(out.xyz14)).all()
