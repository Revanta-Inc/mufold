import equinox as eqx
import jax
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.heads import (
    DistogramHead,
    ExperimentallyResolvedHead,
    MaskedMsaHead,
    PredictedAlignedErrorHead,
    PredictedLDDTHead,
)
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.parity import build, load_fixture, parity
from mufold.models.alphafold2.tests.test_all_atom import compare
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

TOL = {"atol": 1e-6, "rtol": 1e-6}


@parity("heads_masked_msa")
@parity("heads_masked_msa_multimer")
def _masked_msa(name: str) -> None:
    f = load_fixture(name)
    cfg = f.config.model
    multimer = cfg.global_config.multimer_mode
    module = build(
        lambda key: MaskedMsaHead(
            cfg.heads.masked_msa,
            cfg.embeddings_and_evoformer.msa_channel,
            key=key,
            multimer_mode=multimer,
        ),
        f,
    )
    out = module({"msa": f.inputs["msa"]})
    assert out["logits"].shape[-1] == (22 if multimer else 23)
    compare(out, f.outputs, what=name, **TOL)


def test_masked_msa_head():
    _masked_msa("heads_masked_msa")


def test_masked_msa_head_multimer():
    assert len(residue_constants.restypes_with_x_and_gap) == 22
    assert "num_output" not in model_config("model_1_multimer_v3").model.heads.masked_msa
    _masked_msa("heads_masked_msa_multimer")


@parity("heads_distogram")
def test_distogram_head():
    f = load_fixture("heads_distogram")
    cfg = f.config.model
    module = build(
        lambda key: DistogramHead(cfg.heads.distogram, cfg.embeddings_and_evoformer.pair_channel, key=key),
        f,
    )
    out = module({"pair": f.inputs["pair"]})
    compare(out, f.outputs, what=f.name, **TOL)
    np.testing.assert_array_equal(out["logits"], np.swapaxes(out["logits"], 0, 1))


@parity("heads_predicted_lddt")
def test_predicted_lddt_head():
    f = load_fixture("heads_predicted_lddt")
    cfg = f.config.model
    module = build(
        lambda key: PredictedLDDTHead(cfg.heads.predicted_lddt, cfg.heads.structure_module.num_channel, key=key),
        f,
    )
    compare(module({"structure_module": f.inputs["act"]}), f.outputs, what=f.name, **TOL)


@parity("heads_predicted_aligned_error")
def test_predicted_aligned_error_head():
    f = load_fixture("heads_predicted_aligned_error")
    cfg = f.config.model
    module = build(
        lambda key: PredictedAlignedErrorHead(
            cfg.heads.predicted_aligned_error, cfg.embeddings_and_evoformer.pair_channel, key=key
        ),
        f,
    )
    compare(module({"pair": f.inputs["pair"]}), f.outputs, what=f.name, **TOL)


@parity("heads_experimentally_resolved")
def test_experimentally_resolved_head(on_cpu):
    f = load_fixture("heads_experimentally_resolved")
    cfg = f.config.model
    module = build(
        lambda key: ExperimentallyResolvedHead(
            cfg.heads.experimentally_resolved, cfg.embeddings_and_evoformer.seq_channel, key=key
        ),
        f,
    )
    compare(module({"single": f.inputs["single"]}), f.outputs, what=f.name, **TOL)


WEIGHTS = repo_path("alphafold2")


@pytest.mark.parametrize("preset", ["model_1", "model_2_ptm", "model_1_multimer_v3"])
def test_real_checkpoint_heads_load_strictly(preset: str):
    path = join(WEIGHTS, f"params_{preset}.safetensors")
    if not exists(path):
        pytest.skip("released weights not in weights/alphafold2/")
    cfg = model_config(preset).model
    e, heads = cfg.embeddings_and_evoformer, cfg.heads
    makers = {
        "distogram": lambda key: DistogramHead(heads.distogram, e.pair_channel, key=key),
        "experimentally_resolved": lambda key: ExperimentallyResolvedHead(
            heads.experimentally_resolved, e.seq_channel, key=key
        ),
        "masked_msa": lambda key: MaskedMsaHead(
            heads.masked_msa,
            e.msa_channel,
            key=key,
            multimer_mode=cfg.global_config.multimer_mode,
        ),
        "predicted_aligned_error": lambda key: PredictedAlignedErrorHead(
            heads.predicted_aligned_error, e.pair_channel, key=key
        ),
        "predicted_lddt": lambda key: PredictedLDDTHead(
            heads.predicted_lddt, heads.structure_module.num_channel, key=key
        ),
    }
    built = [name for name in makers if heads[name].weight]
    assert ("predicted_aligned_error" in built) == (preset != "model_1")
    for name in built:
        shaped = eqx.filter_eval_shape(makers[name], jax.random.key(0))
        load_params(shaped, path, scope=f"alphafold/alphafold_iteration/{name}_head", strict=True)
