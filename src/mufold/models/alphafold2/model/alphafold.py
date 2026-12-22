from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model import folding, folding_multimer
from mufold.models.alphafold2.model.embeddings import EmbeddingsAndEvoformer, EmbeddingsAndEvoformerMultimer
from mufold.models.alphafold2.model.heads import (
    DistogramHead,
    ExperimentallyResolvedHead,
    MaskedMsaHead,
    PredictedAlignedErrorHead,
    PredictedLDDTHead,
)
from mufold.models.alphafold2.model.sampling import iteration_key, model_key
from mufold.nn.kernels import TriangleKernel

__all__ = ["AlphaFold", "AlphaFoldIteration", "AlphaFoldIterationMultimer", "AlphaFoldMultimer"]

type Batch = dict[str, Array]


def _head(config: Config, name: str) -> Config | None:
    head = config.heads.get(name)
    return head if head is not None and head.weight else None


class _Heads(eqx.Module):
    distogram_head: DistogramHead
    experimentally_resolved_head: ExperimentallyResolvedHead | None
    masked_msa_head: MaskedMsaHead | None
    predicted_aligned_error_head: PredictedAlignedErrorHead | None
    predicted_lddt_head: PredictedLDDTHead | None

    def _init_heads(self, config: Config, keys: jax.Array, *, multimer: bool) -> None:
        c = config.embeddings_and_evoformer
        heads = config.heads
        self.distogram_head = DistogramHead(heads.distogram, c.pair_channel, key=keys[0])
        er = _head(config, "experimentally_resolved")
        self.experimentally_resolved_head = ExperimentallyResolvedHead(er, c.seq_channel, key=keys[1]) if er else None
        mm = _head(config, "masked_msa")
        self.masked_msa_head = MaskedMsaHead(mm, c.msa_channel, key=keys[2], multimer_mode=multimer) if mm else None
        pae = _head(config, "predicted_aligned_error")
        self.predicted_aligned_error_head = PredictedAlignedErrorHead(pae, c.pair_channel, key=keys[3]) if pae else None
        plddt = _head(config, "predicted_lddt")
        self.predicted_lddt_head = (
            PredictedLDDTHead(plddt, heads.structure_module.num_channel, key=keys[4]) if plddt else None
        )

    def _apply_heads(self, representations: dict[str, Array], ret: dict[str, Any]) -> None:
        ret["distogram"] = self.distogram_head(representations)
        if self.masked_msa_head is not None:
            ret["masked_msa"] = self.masked_msa_head(representations)
        if self.predicted_lddt_head is not None:
            ret["predicted_lddt"] = self.predicted_lddt_head(representations)
        if self.experimentally_resolved_head is not None:
            ret["experimentally_resolved"] = self.experimentally_resolved_head(representations)
        if self.predicted_aligned_error_head is not None:
            ret["predicted_aligned_error"] = self.predicted_aligned_error_head(representations)


class AlphaFoldIteration(_Heads):
    evoformer: EmbeddingsAndEvoformer
    structure_module: folding.StructureModule

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 7)
        c = config.embeddings_and_evoformer
        self.evoformer = EmbeddingsAndEvoformer(c, key=keys[5])
        self.structure_module = folding.StructureModule(
            config.heads.structure_module, c.seq_channel, c.pair_channel, key=keys[6]
        )
        self._init_heads(config, keys, multimer=False)

    def __call__(self, batch: Batch, *, kernel: TriangleKernel = "auto") -> dict[str, Any]:
        representations = self.evoformer(batch, kernel=kernel)
        ret: dict[str, Any] = {"representations": representations}
        structure = self.structure_module(representations, batch)
        representations.update(structure.pop("representations"))
        ret["structure_module"] = structure
        self._apply_heads(representations, ret)
        return ret


def _get_prev(ret: dict[str, Any]) -> dict[str, Array]:
    return jax.lax.stop_gradient(
        {
            "prev_pos": ret["structure_module"]["final_atom_positions"],
            "prev_msa_first_row": ret["representations"]["msa_first_row"],
            "prev_pair": ret["representations"]["pair"],
        }
    )


def _initial_prev(num_res: int, c: Config) -> dict[str, Array]:
    prev = {}
    if c.recycle_pos:
        prev["prev_pos"] = jnp.zeros([num_res, residue_constants.atom_type_num, 3])
    if c.recycle_features:
        prev["prev_msa_first_row"] = jnp.zeros([num_res, c.msa_channel])
        prev["prev_pair"] = jnp.zeros([num_res, num_res, c.pair_channel])
    return prev


class AlphaFold(eqx.Module):
    alphafold_iteration: AlphaFoldIteration
    embeddings_config: Config = eqx.field(static=True)
    num_recycle: int = eqx.field(static=True)
    resample_msa_in_recycling: bool = eqx.field(static=True)

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        self.alphafold_iteration = AlphaFoldIteration(config, key=key)
        self.embeddings_config = config.embeddings_and_evoformer
        self.num_recycle = config.num_recycle
        self.resample_msa_in_recycling = config.resample_msa_in_recycling

    def __call__(
        self,
        batch: Batch,
        *,
        return_representations: bool = False,
        kernel: TriangleKernel = "auto",
        num_recycle: int | None = None,
    ) -> dict[str, Any]:
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        num_res = batch["aatype"].shape[1]
        passes = batch["aatype"].shape[0]
        if self.resample_msa_in_recycling and passes != num_recycle + 1:
            raise ValueError(f"batch has {passes} samplings; num_recycle={num_recycle} needs {num_recycle + 1}")

        def do_call(prev: dict[str, Array], i: Array | int) -> dict[str, Any]:
            index = i if self.resample_msa_in_recycling else 0
            member = jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, index, 0, False), batch)
            return self.alphafold_iteration({**member, **prev}, kernel=kernel)

        prev = _initial_prev(num_res, self.embeddings_config)
        if num_recycle:
            prev = jax.lax.fori_loop(0, num_recycle, lambda i, p: _get_prev(do_call(p, i)), prev)
        ret = do_call(prev, num_recycle)
        if not return_representations:
            del ret["representations"]
        return ret


class AlphaFoldIterationMultimer(_Heads):
    evoformer: EmbeddingsAndEvoformerMultimer
    structure_module: folding_multimer.StructureModule

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 7)
        c = config.embeddings_and_evoformer
        self.evoformer = EmbeddingsAndEvoformerMultimer(c, config.global_config, key=keys[5])
        self.structure_module = folding_multimer.StructureModule(
            config.heads.structure_module, c.seq_channel, c.pair_channel, key=keys[6]
        )
        self._init_heads(config, keys, multimer=True)

    def __call__(self, batch: Batch, key: PRNGKeyArray, *, kernel: TriangleKernel = "auto") -> dict[str, Any]:
        representations = self.evoformer(batch, iteration_key(key), kernel=kernel)
        ret: dict[str, Any] = {"representations": representations}
        structure = self.structure_module(representations, batch)
        representations["structure_module"] = structure.pop("act")
        ret["structure_module"] = structure
        self._apply_heads(representations, ret)
        if "predicted_aligned_error" in ret:
            ret["predicted_aligned_error"]["asym_id"] = batch["asym_id"]
        return ret


def _ca_distances(positions: Float[Array, "r 37 3"]) -> Float[Array, "r r"]:
    ca = positions[:, residue_constants.atom_order["CA"], :]
    return jnp.sqrt(jnp.sum((ca[:, None] - ca[None, :]) ** 2, axis=-1))


class AlphaFoldMultimer(eqx.Module):
    alphafold_iteration: AlphaFoldIterationMultimer
    embeddings_config: Config = eqx.field(static=True)
    num_recycle: int = eqx.field(static=True)
    resample_msa_in_recycling: bool = eqx.field(static=True)
    recycle_early_stop_tolerance: float = eqx.field(static=True)

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        self.alphafold_iteration = AlphaFoldIterationMultimer(config, key=key)
        self.embeddings_config = config.embeddings_and_evoformer
        self.num_recycle = config.num_recycle
        self.resample_msa_in_recycling = config.resample_msa_in_recycling
        self.recycle_early_stop_tolerance = config.recycle_early_stop_tolerance

    def __call__(
        self,
        batch: Batch,
        rng: PRNGKeyArray,
        *,
        return_representations: bool = False,
        kernel: TriangleKernel = "auto",
        num_recycle: int | None = None,
    ) -> dict[str, Any]:
        num_recycle = self.num_recycle if num_recycle is None else num_recycle
        key = model_key(rng)
        num_res = batch["aatype"].shape[0]
        seq_mask = batch["seq_mask"]

        def apply_network(prev: dict[str, Array], key: PRNGKeyArray) -> dict[str, Any]:
            return self.alphafold_iteration({**batch, **prev}, key, kernel=kernel)

        prev = _initial_prev(num_res, self.embeddings_config)
        num_recycles: Array | int = 0
        if num_recycle:

            def body(state: tuple) -> tuple:
                i, _, prev, key = state
                if self.resample_msa_in_recycling:
                    key, subkey = jax.random.split(key)
                else:
                    subkey = key
                ret = apply_network(prev, subkey)
                return i + 1, prev, _get_prev(ret), key

            def cond(state: tuple) -> Array:
                i, prev, next_in, _ = state
                sq_diff = jnp.square(_ca_distances(prev["prev_pos"]) - _ca_distances(next_in["prev_pos"]))
                mask = seq_mask[:, None] * seq_mask[None, :]
                sq_diff = jnp.sum(mask * sq_diff) / (jnp.sum(mask) + 1e-10)
                diff = jnp.sqrt(sq_diff + 1e-8)
                return (i < num_recycle) & ((i == 0) | (diff > self.recycle_early_stop_tolerance))

            num_recycles, _, prev, key = jax.lax.while_loop(cond, body, (0, prev, prev, key))
        ret = apply_network(prev, key)
        if not return_representations:
            del ret["representations"]
        ret["num_recycles"] = num_recycles
        return ret
