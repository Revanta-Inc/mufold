import io

import msgpack
import numpy as np
import pytest

from mufold import bcif
from mufold.atom_array import AtomArray, BondList, BondType
from mufold.cif import BinaryCIFFile, get_structure, write_bcif


@pytest.mark.parametrize(
    "arr",
    [
        np.empty(0, dtype=np.int32),
        np.array([42], dtype=np.int32),
        np.array([7] * 50 + [9] * 50, dtype=np.int32),
        np.arange(1, 500, dtype=np.int32),
        np.array([-300, -128, -127, 0, 127, 128, 40_000, -40_000] * 10, dtype=np.int32),
        np.array([-(1 << 31), (1 << 31) - 1, 0, -1] * 8, dtype=np.int32),
        np.array([0, (1 << 31) + 5, (1 << 32) - 1], dtype=np.uint32),
        np.array([0, 200, 0, 200] * 20, dtype=np.int32),
        np.array([1.0, 1.0, 1.0, 0.5, 0.25] * 20, dtype=np.float32),
        np.array([-0.0, 0.0, 1.0, -1.0] * 10, dtype=np.float32),
        np.array([0.1234567, -99.87654, 1e-6, 42.0], dtype=">f4"),
        np.array([0.123456789012345, -1e12, np.nan, np.inf], dtype=np.float64),
        np.array(["ALA", "ALA", "GLY", ".", "?", "", "αβγ"], dtype="<U3"),
        np.array([".", ".", "?"], dtype="<U1"),
    ],
)
def test_column_round_trip_and_biotite_interop(arr):
    raw = bcif.dumps({"blk": {"cat": {"col": arr}}})
    decoded = bcif.loads(raw)["blk"]["cat"]["col"]

    if arr.dtype.kind == "f":
        expected = arr.astype(np.float32 if arr.dtype.itemsize <= 4 else np.float64)
        bits = np.uint32 if expected.dtype == np.float32 else np.uint64
        np.testing.assert_array_equal(decoded.array.view(bits), expected.view(bits))
    elif arr.dtype.kind == "U":
        np.testing.assert_array_equal(decoded.as_array("U"), arr)
    else:
        np.testing.assert_array_equal(decoded.array.astype(arr.dtype), arr)

    try:
        from biotite.structure.io import pdbx
    except ImportError:
        return
    bt = pdbx.BinaryCIFFile.read(io.BytesIO(raw))["blk"]["cat"]["col"]
    if arr.dtype.kind == "f":
        expected = arr.astype(np.float32 if arr.dtype.itemsize <= 4 else np.float64)
        bits = np.uint32 if expected.dtype == np.float32 else np.uint64
        np.testing.assert_array_equal(bt.as_array(expected.dtype).view(bits), expected.view(bits))
    elif arr.dtype.kind == "U":
        np.testing.assert_array_equal(bt.as_array(str), arr)
    else:
        np.testing.assert_array_equal(bt.as_array(arr.dtype), arr)


def test_fixed_point_and_interval_quantization_match_biotite_above_2_24():
    pdbx = pytest.importorskip("biotite.structure.io.pdbx")
    fp_raw = np.array([16_777_217, 16_777_219], dtype="<i4")
    iq_raw = np.array([16_777_217], dtype="<i4")
    for enc, raw_bytes in (
        ({"kind": "FixedPoint", "factor": 10_000, "srcType": 32}, fp_raw.tobytes()),
        (
            {"kind": "IntervalQuantization", "min": 0.0, "max": 1.0, "numSteps": 100_000_001, "srcType": 32},
            iq_raw.tobytes(),
        ),
    ):
        payload = bytes(
            msgpack.packb(
                {
                    "version": "0.3.0",
                    "encoder": "test",
                    "dataBlocks": [
                        {
                            "header": "b",
                            "categories": [
                                {
                                    "name": "_c",
                                    "rowCount": len(raw_bytes) // 4,
                                    "columns": [
                                        {
                                            "name": "x",
                                            "data": {
                                                "data": raw_bytes,
                                                "encoding": [enc, {"kind": "ByteArray", "type": 3}],
                                            },
                                            "mask": None,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
                use_bin_type=True,
            )
        )
        ours = bcif.loads(payload)["b"]["c"]["x"].array
        theirs = pdbx.BinaryCIFFile.read(io.BytesIO(payload))["b"]["c"]["x"].as_array(np.float32)
        np.testing.assert_array_equal(ours.view(np.uint32), theirs.view(np.uint32))


def test_read_biotite_compressed_file():
    pdbx = pytest.importorskip("biotite.structure.io.pdbx")
    n = 200
    arr = AtomArray(n)
    arr.coord = np.round(np.linspace(-20.0, 20.0, 3 * n, dtype=np.float32).reshape(n, 3), 3)
    arr.chain_id = np.where(np.arange(n) < 100, "A", "B")
    arr.res_id = np.repeat(np.arange(1, 51), 4)
    arr.res_name = np.tile(["ALA", "GLY", "SER", "VAL"], 50)
    arr.atom_name = np.tile(["N", "CA", "C", "O"], 50)
    arr.element = np.tile(["N", "C", "C", "O"], 50)
    arr.hetero = np.zeros(n, dtype=bool)

    block = pdbx.BinaryCIFBlock()
    pdbx.set_structure(block, arr.to_biotite())
    buf = io.BytesIO()
    pdbx.compress(pdbx.BinaryCIFFile({"bt": block})).write(buf)
    buf.seek(0)

    loaded = bcif.read(buf)["bt"]["atom_site"]
    np.testing.assert_allclose(loaded["Cartn_x"].array, arr.coord[:, 0], atol=1e-3)
    np.testing.assert_array_equal(loaded["auth_asym_id"].as_array(str), arr.chain_id)
    np.testing.assert_array_equal(loaded["auth_seq_id"].as_array(int), arr.res_id)


def test_write_bcif_cross_verifies_exact_float32_and_compression_with_biotite():
    n = 4000
    rng = np.random.default_rng(0)
    arr = AtomArray(n)
    arr.coord = rng.normal(0.0, 25.0, (n, 3)).astype(np.float32)
    arr.chain_id = np.full(n, "A")
    arr.res_id = np.repeat(np.arange(1, 1001), 4)
    arr.res_name = np.repeat(np.tile(["ALA", "GLY", "SER", "VAL"], 250), 4)
    arr.atom_name = np.tile(["N", "CA", "C", "O"], 1000)
    arr.element = np.tile(["N", "C", "C", "O"], 1000)
    arr.hetero = np.zeros(n, dtype=bool)
    arr.set_annotation("entity_id", np.full(n, "1"))
    arr.set_annotation("mol_type", np.full(n, "protein"))
    arr.set_annotation("b_factor", np.round(rng.uniform(50.0, 99.0, n), 2).astype(np.float32))
    arr.set_annotation("occupancy", np.ones(n, dtype=np.float32))

    ours_buf = io.BytesIO()
    write_bcif(arr, ours_buf, name="bench")
    ours_size = ours_buf.tell()

    # Always verify our own reader recovers bit-exact float32 coordinates and b_factors.
    ours_buf.seek(0)
    ours_read = get_structure(
        BinaryCIFFile.read(ours_buf), model=1, extra_fields=["b_factor", "occupancy"], use_author_fields=True
    )
    np.testing.assert_array_equal(ours_read.coord.view(np.uint32), arr.coord.view(np.uint32))
    np.testing.assert_array_equal(
        ours_read.b_factor.astype(np.float32).view(np.uint32), arr.get_annotation("b_factor").view(np.uint32)
    )

    try:
        from biotite.structure.io import pdbx
    except ImportError:
        return
    # Compare size against Biotite's uncompressed BinaryCIF and verify Biotite reads exact floats back.
    bt_block = pdbx.BinaryCIFBlock()
    pdbx.set_structure(bt_block, arr.to_biotite())
    bt_uncompressed = io.BytesIO()
    pdbx.BinaryCIFFile({"bench": bt_block}).write(bt_uncompressed)
    assert ours_size < bt_uncompressed.tell() * 0.5

    ours_buf.seek(0)
    read = pdbx.get_structure(
        pdbx.BinaryCIFFile.read(ours_buf), model=1, extra_fields=["b_factor", "occupancy"], use_author_fields=True
    )
    np.testing.assert_array_equal(read.coord.view(np.uint32), arr.coord.view(np.uint32))
    np.testing.assert_array_equal(
        read.b_factor.astype(np.float32).view(np.uint32), arr.get_annotation("b_factor").view(np.uint32)
    )


def test_write_bcif_preserves_custom_ligand_bonds_charges_and_box():
    arr = AtomArray(3)
    arr.coord = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 1.0, 0.0]], dtype=np.float32)
    arr.chain_id = np.full(3, "L")
    arr.res_id = np.ones(3, dtype=np.int32)
    arr.res_name = np.full(3, "LIG")
    arr.atom_name = np.array(["C1", "C2", "O1"])
    arr.element = np.array(["C", "C", "O"])
    arr.hetero = np.ones(3, dtype=bool)
    arr.set_annotation("entity_id", np.full(3, "1"))
    arr.set_annotation("mol_type", np.full(3, "ligand"))
    arr.set_annotation("charge", np.array([1, 0, -1], dtype=np.int32))
    arr.bonds = BondList(3, np.array([[0, 1, BondType.SINGLE], [1, 2, BondType.DOUBLE]]))
    arr.box = np.diag([10.0, 20.0, 30.0])

    buf = io.BytesIO()
    write_bcif(arr, buf, name="lig")
    buf.seek(0)
    read = get_structure(
        BinaryCIFFile.read(buf), model=1, include_bonds=True, extra_fields=["charge"], use_author_fields=True
    )
    assert read.bonds is not None
    assert read.bonds.as_array().tolist() == [[0, 1, BondType.SINGLE], [1, 2, BondType.DOUBLE]]
    np.testing.assert_array_equal(read.charge, [1, 0, -1])
    np.testing.assert_allclose(read.box, arr.box, atol=1e-4)


def test_validation_rejects_bad_shapes_and_masks():
    with pytest.raises(ValueError, match="1D"):
        bcif.dumps({"b": {"c": {"x": np.zeros((2, 2))}}})
    with pytest.raises(ValueError, match="mask shape"):
        bcif.dumps({"b": {"c": {"x": bcif.Column(np.zeros(3), np.zeros(2, dtype=np.uint8))}}})
    with pytest.raises(ValueError, match="empty AtomArray"):
        write_bcif(AtomArray(0), io.BytesIO())
