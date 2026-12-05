from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.genie3.frames import T, quat_to_rot, rot_to_quat
from mufold.models.genie3.model.latent import LatentTransformer, LatentTransformerBlock
from mufold.models.genie3.model.structure import StructureLayer, StructureNet
from mufold.models.genie3.nn import (
    BackboneUpdate,
    InvariantPointAttention,
    PairTransition,
    ReducedInvariantPointAttention,
    RelposEmbedder,
    StructureTransition,
    StructureTransitionLayer,
    sinusoidal_encoding,
)
from mufold.models.genie3.tests._fixtures import load_fixture, names, needs
from mufold.nn.trimul import TriangleMultiplicativeUpdate
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "genie3_modules"
pytestmark = needs(AREA)

KEY = jax.random.key(0)


def _load[M: eqx.Module](module: M, fx: dict[str, np.ndarray]) -> M:
    weights = {k.removeprefix("w."): v for k, v in fx.items() if k.startswith("w.")}
    return load_weights(module, weights)


def _frames(i: dict[str, jnp.ndarray]) -> T:
    return T(rots=i["rots"], trans=i["trans"])


def run_pair_transition(fx, i):
    return _load(PairTransition(16, 4, key=KEY), fx)(i["z"], i["mask"])


def run_structure_transition_layer(fx, i):
    return _load(StructureTransitionLayer(24, key=KEY), fx)(i["s"])


def run_structure_transition(fx, i):
    return _load(StructureTransition(24, 2, key=KEY), fx)(i["s"])


def _trimul(outgoing: bool) -> Callable:
    def run(fx, i):
        m = TriangleMultiplicativeUpdate(16, 16, outgoing=outgoing, use_bias=True, key=KEY)
        return _load(m, fx)(i["z"], i["mask"], kernel="xla")

    return run


def run_relpos_embedder(fx, i):
    m = _load(RelposEmbedder(16, 4, 2, key=KEY), fx)
    return m(i["asym_id"], i["sym_id"], i["entity_id"], i["token_index"], i["residue_index"])


def run_backbone_update(fx, i):
    out = _load(BackboneUpdate(24, key=KEY), fx)(i["s"])
    return {"rots": out.rots, "trans": out.trans}


def run_reduced_ipa(fx, i):
    return _load(ReducedInvariantPointAttention(24, 16, 8, 4, key=KEY), fx)(i["s"], i["z"], i["mask"])


def run_ipa(fx, i):
    m = _load(InvariantPointAttention(24, 16, 8, 4, 4, 8, key=KEY), fx)
    return m(i["s"], i["z"], _frames(i), i["mask"])


def run_latent_transformer_block(fx, i):
    m = _load(LatentTransformerBlock(24, 16, 16, 4, 8, 4, 1, key=KEY), fx)
    s, p = m(i["s"], i["z"], i["mask"])
    return {"s": s, "p": p}


def run_latent_transformer(fx, i):
    m = _load(LatentTransformer(24, 16, 2, 16, 4, 8, 4, 1, 10, key=KEY), fx)
    s, p = m(i["s"], i["z"], i["mask"])
    return {"s": s, "p": p}


def run_structure_layer(fx, i):
    m = _load(StructureLayer(24, 16, 8, 4, 4, 8, 1, key=KEY), fx)
    s, f = m(i["s"], i["z"], _frames(i), i["mask"])
    return {"s": s, "rots": f.rots, "trans": f.trans}


def run_structure_net(fx, i):
    m = _load(StructureNet(24, 16, 3, 1, 8, 4, 4, 8, 1, key=KEY), fx)
    return m(i["mask"], _frames(i), i["s"], i["z"])


def run_sinusoidal_encoding(fx, i):
    return sinusoidal_encoding(i["v"], 256, 16)


def run_quat_to_rot(fx, i):
    return quat_to_rot(i["quat"])


def run_rot_to_quat_canonical(fx, i):
    return rot_to_quat(i["rots"])


RUNNERS: dict[str, Callable] = {
    "pair_transition": run_pair_transition,
    "structure_transition_layer": run_structure_transition_layer,
    "structure_transition": run_structure_transition,
    "trimul_out": _trimul(True),
    "trimul_in": _trimul(False),
    "relpos_embedder": run_relpos_embedder,
    "backbone_update": run_backbone_update,
    "reduced_ipa": run_reduced_ipa,
    "ipa": run_ipa,
    "latent_transformer_block": run_latent_transformer_block,
    "latent_transformer": run_latent_transformer,
    "structure_layer": run_structure_layer,
    "structure_net": run_structure_net,
    "sinusoidal_encoding": run_sinusoidal_encoding,
    "quat_to_rot": run_quat_to_rot,
    "rot_to_quat_canonical": run_rot_to_quat_canonical,
}
NAMES = names(AREA)


@pytest.mark.parametrize("name", NAMES)
def test_module_matches_reference(name):
    fx = load_fixture(AREA, name)
    inputs = {k.removeprefix("in."): jnp.asarray(v) for k, v in fx.items() if k.startswith("in.")}
    out = RUNNERS[name](fx, inputs)
    expected = {k.removeprefix("out."): v for k, v in fx.items() if k.startswith("out.")}
    if "out" in fx:
        expected, out = {"": fx["out"]}, {"": out}
    # Randomize zero-initialized projections to exercise them.
    assert expected
    assert max(float(np.abs(want).max()) for want in expected.values()) > 1e-2
    for key, want in expected.items():
        np.testing.assert_allclose(np.asarray(out[key]), want, atol=1e-5, rtol=1e-5, err_msg=key)
