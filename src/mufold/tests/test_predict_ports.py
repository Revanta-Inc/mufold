import atexit
import dataclasses
import functools
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from safetensors.numpy import save_file
from tensorferry import Pending, exists

from mufold import Assembly, Ligand, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold import cif as pdbx
from mufold.models import bioemu2, boltz2, esmfold2, mol1, opendde, promera, promera2, protenix2, simplefold2
from mufold.models.bioemu2 import config as bioemu2_config
from mufold.models.bioemu2 import data as bioemu2_data
from mufold.models.bioemu2.predict import compilation_cache as bioemu2_cache
from mufold.models.boltz2.tests import _tiny as boltz2_tiny
from mufold.models.esmfold2.tests import _fixtures as esmfold2_fx
from mufold.models.opendde.tests import _tiny as opendde_tiny
from mufold.models.promera.tests import _tiny as promera_tiny
from mufold.models.promera2.tests import _tiny as promera2_tiny
from mufold.models.protenix2.tests import _tiny as protenix2_tiny
from mufold.models.simplefold2.inference import prepare as sf2_prepare
from mufold.models.simplefold2.tests import _tiny as sf2_tiny
from mufold.output import write_prediction
from mufold.prediction import ConfidenceOutputs
from mufold.tests._helpers import ALL_ATOM_FEATURIZERS, one_hot_sequence
from mufold.tests._steering import check_prediction
from mufold.weights import repo_path


@functools.cache
def _available(name: str) -> bool:
    def weight(*parts: str) -> bool:
        try:
            return bool(exists(repo_path(*parts)))
        except Exception:
            return False

    def ef_default_ccd() -> bool:
        import os

        env = os.environ.get("ESMFOLD2_CCD_STORE")
        if env:
            try:
                return bool(exists(env))
            except Exception:
                return False
        return weight("esmfold2", "ccd.npz")

    return {
        "boltz2": boltz2_tiny.store_available,
        "protenix2": protenix2_tiny.store_available,
        "mol1": lambda: weight("mol1", "conformers.npz"),
        "opendde": opendde_tiny.store_available,
        "promera": promera_tiny.store_available,
        "promera2": promera2_tiny.store_available,
        "esmfold2": ef_default_ccd,
        "esmfold2_experimental": ef_default_ccd,
        "simplefold2": lambda: True,
        "bioemu2": lambda: True,
    }[name]()


@functools.cache
def _bioemu2_checkpoint() -> Path:
    td = tempfile.TemporaryDirectory(prefix="mufold-bioemu2-")
    atexit.register(td.cleanup)
    src = Path(__file__).resolve().parents[1] / "models" / "bioemu2" / "tests" / "fixtures" / "model.npz"
    dest = Path(td.name) / "test.safetensors"
    save_file({k.removeprefix("weight."): v for k, v in np.load(src).items() if k.startswith("weight.")}, str(dest))
    return dest


def _load_bioemu2() -> Pending[Any]:
    config = bioemu2_config.tiny_config()
    return bioemu2.load_model(_bioemu2_checkpoint(), config=config, precision="fp32", sampler_precision="fp32")


@functools.cache
def _mol1_model() -> Any:
    from mufold.models.mol1.model import Mol
    from mufold.models.mol1.tests._fixtures import TINY

    shape = eqx.filter_eval_shape(Mol, TINY, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


@functools.cache
def _protenix2_model() -> Any:
    from mufold.models.protenix2.tests._tiny import tiny_model

    return tiny_model()


@functools.cache
def _sf2_models() -> tuple[Any, Any, Any]:
    from mufold.models.esmc.config import EsmcConfig
    from mufold.models.esmc.model import EsmcModel

    fold = sf2_prepare(sf2_tiny.tiny_model(seed=0))
    conf = sf2_tiny.tiny_confidence_model(seed=1)
    e1 = sf2_tiny.tiny_e1_model(seed=4).prestacked()
    esmc = sf2_tiny.spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    soft = eqx.tree_at(
        lambda m: (m.esmc, m.e1), sf2_prepare(sf2_tiny.tiny_model(seed=3)), (esmc, e1), is_leaf=lambda x: x is None
    )
    return fold, conf, soft


def _n_token(target: Any, featurize: Callable[[Assembly], Any]) -> int:
    return featurize(target).n_token if isinstance(target, Assembly) else target.n_token


def _esmfold2_opts(target: Any) -> dict[str, Any]:
    n = _n_token(target, lambda j: esmfold2.features_for_job(j, ccd=esmfold2_fx.CCD_STORE))
    return {"lm_dropout": 0.0, "lm_hidden_states": esmfold2_fx.random_lm_states(n)}


def _promera2_opts(target: Any) -> dict[str, Any]:
    n = _n_token(target, ALL_ATOM_FEATURIZERS["promera2"])
    return {"lm_hidden_states": promera2_tiny.random_lm_states(n)}


def _sf2_opts(target: Any, *, with_conf: bool = True) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "esm_layers": sf2_tiny.random_esm_layers(_n_token(target, simplefold2.features_for_job), seed=2)
    }
    return opts | ({"confidence_model": _sf2_models()[1]} if with_conf else {})


def _af3_opts(_: Any) -> dict[str, Any]:
    return {"msa_sampling": False, "mc_dropout": False}


def _repaired_coords(port_name: str, res: Any) -> np.ndarray:
    if port_name in ("protenix2", "mol1"):
        from mufold.models.protenix2.postprocess import fix_cterminal_carboxyl_oxygens

        raw = np.asarray(res.coords)
        repaired = fix_cterminal_carboxyl_oxygens(raw, res.job.atom_array)
        assert not np.array_equal(repaired, raw)
        return repaired
    if port_name == "opendde":
        from mufold.models.opendde.postprocess import repair_terminal_oxt

        out = []
        for c in np.asarray(res.coords, np.float32):
            atoms = res.job.atom_array.copy()
            atoms.coord = c.copy()
            repair_terminal_oxt(atoms)
            out.append(atoms.coord)
        return np.stack(out)
    if port_name == "esmfold2":
        return np.asarray(res.coords)[:, np.asarray(res.job.features["atom_attention_mask"], bool)]
    return np.asarray(res.coords)


def _raw_coords(res: Any) -> np.ndarray:
    return np.asarray(res.coords if hasattr(res, "coords") else res.coordinates)


@dataclass(frozen=True)
class Port:
    name: str
    mod: Any
    model: Callable[[], Any]
    featurize: Callable[[Assembly], Any]
    extra_options: Callable[[Any], dict[str, Any]] = lambda _: {}
    precompile_options: Callable[[Any], dict[str, Any]] | None = None
    smiles: tuple[str, str, str] | None = ("LIG1", "CCO", "C2 H6 O")
    prepared_reject: dict[str, Any] | None = None
    soft_model: Callable[[], Any] | None = None
    soft_options: Callable[[Any], dict[str, Any]] | None = None
    soft_pad_atoms: int = 128
    has_soft_lm: bool = False
    steer_pad: Callable[[Any], PadTo] | None = None
    pending_model: Callable[[], Any] | None = None

    @property
    def cache(self) -> Any:
        return bioemu2_cache if self.name == "bioemu2" else self.mod.inference.compilation_cache

    @property
    def steered_predict(self) -> Callable[..., Any] | None:
        return getattr(self.mod, "steered_predict", None)

    def require(self) -> None:
        if not _available(self.name):
            pytest.skip(f"no {self.name} conformer store")

    def opts(self, target: Any, *, num_samples: int = 1, for_precompile: bool = False) -> dict[str, Any]:
        fn = self.precompile_options if for_precompile and self.precompile_options is not None else self.extra_options
        return {
            "recycling_steps": 0,
            "sampling_steps": 2,
            "num_samples": num_samples,
            "kernel": "xla",
            "precision": "fp32",
            **fn(target),
        }


PORTS: tuple[Port, ...] = (
    Port(
        "boltz2",
        boltz2,
        boltz2_tiny.tiny_model,
        ALL_ATOM_FEATURIZERS["boltz2"],
        prepared_reject={"method": "xray"},
        steer_pad=lambda p: replace(PadTo.fit([p]), tokens=p.n_token + 3, atoms=p.n_allocated_atom + 32),
    ),
    Port(
        "protenix2",
        protenix2,
        _protenix2_model,
        ALL_ATOM_FEATURIZERS["protenix2"],
        extra_options=_af3_opts,
        smiles=("l01", "CCO", "C2 H6 O"),
        steer_pad=lambda p: PadTo(p.n_token + 3, p.n_atom + 32, len(p.features["msa"])),
    ),
    Port(
        "mol1",
        mol1,
        _mol1_model,
        ALL_ATOM_FEATURIZERS["mol1"],
        extra_options=_af3_opts,
        smiles=("l01", "CCO", "C2 H6 O"),
    ),
    Port("opendde", opendde, opendde_tiny.tiny_model, lambda j: opendde.features_for_job(j, msa_depth=0)),
    Port(
        "promera",
        promera,
        promera_tiny.tiny_model,
        ALL_ATOM_FEATURIZERS["promera"],
        prepared_reject={"epitopes": {"A": [1]}},
    ),
    Port(
        "promera2",
        promera2,
        lambda: promera2_tiny.tiny_model(esmc=False),
        ALL_ATOM_FEATURIZERS["promera2"],
        extra_options=_promera2_opts,
        prepared_reject={"epitopes": {"A": [1]}},
        soft_model=lambda: promera2_tiny.tiny_model(esmc=True),
        soft_options=lambda _: {},
        has_soft_lm=True,
    ),
    Port(
        "esmfold2",
        esmfold2,
        lambda: esmfold2_fx.tiny_model("release"),
        lambda j: esmfold2.features_for_job(j, ccd=esmfold2_fx.CCD_STORE if esmfold2_fx.CCD_STORE.exists() else None),
        extra_options=_esmfold2_opts,
        soft_model=lambda: esmfold2_fx.tiny_model("release", esmc=True),
        soft_options=lambda _: {"lm_dropout": 0.0},
        has_soft_lm=True,
    ),
    Port(
        "simplefold2",
        simplefold2,
        lambda: _sf2_models()[0],
        simplefold2.features_for_job,
        extra_options=_sf2_opts,
        precompile_options=lambda t: _sf2_opts(t, with_conf=False),
        smiles=("LIG1", "CC(=O)O[C@H](C)C(=O)O", "C5 O4"),
        soft_model=lambda: _sf2_models()[2],
        soft_options=lambda _: {"confidence_model": _sf2_models()[1]},
        soft_pad_atoms=64,
        has_soft_lm=True,
        pending_model=lambda: Pending(
            lambda _: _sf2_models()[0], shape=eqx.filter_eval_shape(lambda x: x, _sf2_models()[0])
        ),
    ),
    Port(
        "bioemu2",
        bioemu2,
        functools.cache(lambda: hpf_jax.to_jax(_load_bioemu2().result())),
        lambda j: bioemu2_data.features_for_job(j, window_size=4),
        smiles=None,
        pending_model=_load_bioemu2,
    ),
)

SMILES_PORTS = tuple(p for p in PORTS if p.smiles is not None)
SOFT_PORTS = SMILES_PORTS
STEER_PORTS = (
    *(p for p in PORTS if p.steered_predict is not None),
    replace(
        next(p for p in PORTS if p.name == "esmfold2"),
        name="esmfold2_experimental",
        model=lambda: esmfold2_fx.tiny_model("experimental"),
    ),
)


def _assert_written_chem_comp(prediction: Any, out_dir: Path, expected_code: str, expected_formula: str) -> None:
    samples = prediction.samples()
    assert samples
    assert all(
        s.ranking_score is not None and np.isfinite(s.ranking_score) and expected_code in s.components for s in samples
    )
    manifest = write_prediction(prediction, out_dir, name="test")
    assert (
        json.loads(manifest.samples[0].summary.read_text())["sample_index"] == samples[int(prediction.ranking[0])].index
    )
    chem_comp = pdbx.CIFFile.read(manifest.samples[0].structure).block["chem_comp"]
    assert (
        dict(zip(chem_comp["id"].as_array(), chem_comp["formula"].as_array(), strict=True))[expected_code]
        == expected_formula
    )
    if samples[0].plddt_atom is None and manifest.samples[0].confidence is not None:
        with np.load(manifest.samples[0].confidence) as arrays:
            assert "pae" in arrays.files
            assert "plddt_token" not in arrays.files
            assert "plddt_atom" not in arrays.files


def test_unified_pad_to_validation() -> None:
    pad = PadTo(
        tokens=np.int64(64), atoms=512, msa_rows=16, structural_tokens=128, chains=2, token_atoms=14, lm_length=64
    )  # ty: ignore[invalid-argument-type]
    assert type(pad.tokens) is int
    assert pad.masked_centering is True
    for bad in (
        {"tokens": 0, "atoms": 32},
        {"tokens": 32, "atoms": -1},
        {"tokens": True, "atoms": 32},
        {"tokens": 32, "atoms": 32, "msa_rows": 0},
        {"tokens": 32, "atoms": 32, "structural_tokens": 0},
    ):
        with pytest.raises(ValueError, match="positive integer"):
            PadTo(**bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="at least one job"):
        PadTo.fit([])
    with pytest.raises(TypeError, match="PreparedJob"):
        PadTo.fit([Assembly([Protein("ACDE")])])


@pytest.mark.parametrize("port", SMILES_PORTS, ids=lambda p: p.name)
def test_raw_prepared_smiles_cif_and_options(port: Port, tmp_path: Path) -> None:
    port.require()
    assert port.smiles is not None
    code, smiles, formula = port.smiles
    model = port.model()
    job = Assembly([Protein("ACDE", ids="A"), Ligand(smiles=smiles, ids="B")])
    raw = port.mod.predict(model, job, key=0, **port.opts(job))
    if port.name in ("protenix2", "mol1"):
        assert raw.job.conformer_namespace == port.name
    _assert_written_chem_comp(raw, tmp_path / port.name, code, formula)

    prepared = port.featurize(job)
    prep = port.mod.predict(model, prepared, key=jax.random.key(0), **port.opts(prepared))
    assert prep.coords.shape == raw.coords.shape
    assert np.isfinite(np.asarray(prep.coords)).all()
    if port.prepared_reject is not None:
        with pytest.raises(TypeError, match="JobFeatures"):
            port.mod.predict(model, prepared, key=0, **port.opts(prepared), **port.prepared_reject)


@pytest.mark.parametrize("port", PORTS, ids=lambda p: p.name)
def test_precompile_shape_only_and_cache_reuse(port: Port) -> None:
    port.require()
    prepared = port.featurize(Assembly([Protein("ACDE", ids="A")]))
    opts = port.opts(prepared, for_precompile=True)
    port.cache.clear()
    target = port.pending_model() if port.pending_model is not None else port.model()
    shape_or_pending = target if port.pending_model is not None else eqx.filter_eval_shape(lambda: target)
    port.mod.precompile(shape_or_pending, prepared, key=0, **opts)
    assert len(port.cache) == 1
    res = port.mod.predict(target, prepared, key=0, **opts)
    assert len(port.cache) == 1
    assert res.n_sample == 1


@pytest.mark.parametrize("port", PORTS, ids=lambda p: p.name)
def test_samples_expose_native_coordinates_and_confidences(port: Port) -> None:
    port.require()
    has_conf = port.name != "bioemu2"
    job = (
        Assembly([Protein("MKTAY", ids="A"), Protein("GSHM", ids="B"), Ligand(smiles="OCCO", ids="C")])
        if has_conf
        else Assembly([Protein("GW", ids="B"), Protein("DC", ids="T")])
    )
    result = port.mod.predict(port.model(), job, key=jax.random.key(1), **port.opts(job, num_samples=2))
    samples = result.samples()
    assert (result.n_sample, [s.index for s in samples], sorted(result.ranking.tolist()), result.best) == (
        2,
        [0, 1],
        [0, 1],
        int(result.ranking[0]),
    )
    if not has_conf:
        assert result.confidence is None
        np.testing.assert_array_equal(result.ranking, [0, 1])
        for s in samples:
            assert (s.plddt_atom, s.plddt_token, s.pae, s.iptm) == (None, None, None, None)
            assert "b_factor" not in s.atoms.get_annotation_categories()
            assert np.isfinite(s.atoms.coord).all()
            assert s.chain_ids == ("B", "T")
        return

    conf = result.confidence
    assert conf is not None
    assert conf.plddt_logits is None
    assert conf.pae is not None
    has_plddt = port.name != "promera2"
    expected_coords = _repaired_coords(port.name, result)
    scores = [s.ranking_score for s in samples]
    assert all(sc is not None and np.isfinite(sc) for sc in scores)
    assert [scores[i] for i in result.ranking] == sorted(scores, reverse=True)
    for s in samples:
        assert (s.n_atom, s.n_token) == (result.job.n_atom, result.job.n_token)
        np.testing.assert_array_equal(s.atoms.coord, expected_coords[s.index])
        if has_plddt:
            assert s.plddt_atom is not None
            assert s.plddt_token is not None
            assert (s.plddt_atom >= 0.0).all()
            assert (s.plddt_atom <= 1.0).all()
            np.testing.assert_allclose(s.atoms.b_factor, 100.0 * s.plddt_atom, rtol=1e-5)
            if conf.plddt_atom is not None:
                np.testing.assert_allclose(s.plddt_atom, conf.plddt_atom[s.index], rtol=1e-6)
            if conf.plddt_token is not None:
                np.testing.assert_allclose(s.plddt_token, conf.plddt_token[s.index], rtol=1e-6)
        else:
            assert s.plddt_atom is None
            assert s.plddt_token is None
            assert conf.pde is None
            assert "b_factor" not in s.atoms.get_annotation_categories()
        np.testing.assert_array_equal(s.pae, conf.pae[s.index])
        if conf.ptm is not None:
            assert s.ptm == pytest.approx(float(conf.ptm[s.index]))
        if conf.iptm is not None:
            assert s.iptm == pytest.approx(float(conf.iptm[s.index]))
    assert samples[0].chain_ids == ("A", "B", "C")
    assert samples[0].token_mol_type.tolist() == ["protein"] * 9 + ["ligand"] * (result.job.n_token - 9)
    assert samples[0].token_res_id[:9].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4]
    if port.name in ("protenix2", "mol1", "opendde"):
        assert all(
            s.pae is None for s in dataclasses.replace(result, confidence=dataclasses.replace(conf, pae=None)).samples()
        )
        with pytest.raises(ValueError, match="pLDDT"):
            dataclasses.replace(
                result, confidence=ConfidenceOutputs(plddt_token=None, plddt_atom=None, pae=conf.pae)
            ).samples()
    if port.name in ("protenix2", "mol1", "opendde", "esmfold2"):
        with pytest.raises(ValueError, match="carries no job"):
            dataclasses.replace(result, job=None).samples()


@pytest.mark.parametrize("port", PORTS, ids=lambda p: p.name)
def test_offloading_for_large_inputs_keeps_the_prediction(port: Port, monkeypatch: pytest.MonkeyPatch) -> None:
    port.require()
    model, prepared = port.model(), port.featurize(Assembly([Protein("ACDE", ids="A")]))
    opts = port.opts(prepared, num_samples=2)
    expected = port.mod.predict(model, prepared, key=1, **opts)
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    actual = port.mod.predict(model, prepared, key=1, **opts)
    np.testing.assert_allclose(_raw_coords(actual), _raw_coords(expected), rtol=1e-3, atol=1e-3)
    if expected.confidence is not None:
        np.testing.assert_allclose(actual.confidence.pae, expected.confidence.pae, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("port", PORTS, ids=lambda p: p.name)
def test_key_determinism_and_int_key_equivalence(port: Port, on_cpu: Any) -> None:
    port.require()
    model, prepared = port.model(), port.featurize(Assembly([Protein("ACDE", ids="A")]))
    opts = port.opts(prepared, for_precompile=True)
    a = _raw_coords(port.mod.predict(model, prepared, key=1, **opts))
    b = _raw_coords(port.mod.predict(model, prepared, key=jax.random.key(1), **opts))
    c = _raw_coords(port.mod.predict(model, prepared, key=2, **opts))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("port", SOFT_PORTS, ids=lambda p: p.name)
def test_soft_predict_parity_mixture_and_metadata(port: Port, on_cpu: Any) -> None:
    port.require()
    model = port.soft_model() if port.soft_model is not None else port.model()
    job = Assembly(
        [Protein("ACDE", ids="A", unpaired_msa=">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"), Ligand(smiles="CCO", ids="B")]
    )
    extra = port.soft_options(job) if port.soft_options is not None else port.extra_options(job)
    opts = {"recycling_steps": 0, "sampling_steps": 2, "num_samples": 1, "kernel": "xla", "precision": "fp32", **extra}

    def run(*, pad_to: PadTo | None = None, soft_inputs: SoftInputs | None = None) -> Any:
        return port.mod.predict(model, job, key=0, pad_to=pad_to, soft_inputs=soft_inputs, **opts)

    lm_soft = {"lm_input": "soft"} if port.has_soft_lm else {}
    hard = run()
    oh = run(soft_inputs=SoftInputs(SoftSequence("A", one_hot_sequence("ACDE")), **lm_soft))
    assert hard.distogram_distribution is not None
    assert oh.distogram_distribution is not None
    hard_logits = np.asarray(hard.distogram_distribution.logits)
    np.testing.assert_allclose(np.asarray(oh.distogram_distribution.logits), hard_logits, atol=1e-4)
    if port.name == "simplefold2":
        np.testing.assert_allclose(np.asarray(oh.coords), np.asarray(hard.coords), atol=1e-4)

    pad = PadTo(tokens=16, atoms=port.soft_pad_atoms)
    mix = SoftInputs(SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), **lm_soft)
    if port.name == "boltz2":
        port.cache.clear()
        port.mod.precompile(eqx.filter_eval_shape(lambda: model), job, key=0, pad_to=pad, soft_inputs=mix, **opts)
        assert len(port.cache) == 1
        soft_mix = run(pad_to=pad, soft_inputs=mix)
        assert len(port.cache) == 1
    else:
        soft_mix = run(pad_to=pad, soft_inputs=mix)

    assert soft_mix.distogram_distribution is not None
    soft_logits = np.asarray(soft_mix.distogram_distribution.logits)
    assert np.isfinite(soft_logits).all()
    assert np.isfinite(np.asarray(soft_mix.coords)).all()
    lhs, rhs = (
        (np.asarray(soft_mix.coords), np.asarray(hard.coords))
        if port.name == "simplefold2"
        else (soft_logits, hard_logits)
    )
    assert not np.allclose(lhs, rhs, atol=1e-6)
    expected = (RoundedResidue("A", 1, "A"),)
    assert soft_mix.rounded_residues == expected
    assert soft_mix.metadata["rounded_residues"] == [r.as_dict() for r in expected]

    if port.has_soft_lm:
        mix_hard_lm = run(
            pad_to=pad,
            soft_inputs=SoftInputs(
                SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), lm_input="hard"
            ),
        )
        other = (
            np.asarray(mix_hard_lm.coords)
            if port.name == "simplefold2"
            else np.asarray(mix_hard_lm.distogram_distribution.logits)
        )
        assert not np.allclose(lhs, other, atol=1e-6)


@pytest.mark.parametrize("port", STEER_PORTS, ids=lambda p: p.name)
def test_pair_steering(port: Port) -> None:
    port.require()
    assert port.steered_predict is not None
    job = Assembly([Protein("ACDE", ids="A")])
    target = job if port.name in ("boltz2", "promera", "promera2") else port.featurize(job)
    opts = port.opts(target)
    if port.steer_pad is not None:
        opts["pad_to"] = port.steer_pad(port.featurize(job) if isinstance(target, Assembly) else target)
    check_prediction(port.mod.predict, port.steered_predict, port.model(), target, **opts)
