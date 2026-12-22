"""Block-level (residue-block) molecular representation, PoseStack, and unified block-pair scoring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._block_scoring import (
    _all_block_pairs_chunked as _all_block_pairs_chunked,
)
from ._block_scoring import (
    _hbond_block_dir as _hbond_block_dir,
)
from ._block_scoring import (
    _score_block_pairs_jax as _score_block_pairs_jax,
)
from ._block_scoring import (
    block_neighbor_pairs as block_neighbor_pairs,
)
from ._block_scoring import (
    build_block_waters as build_block_waters,
)
from ._block_scoring import (
    score_block_pairs as score_block_pairs,
)
from ._block_scoring import (
    score_blocks_whole,
)
from ._block_topology import (
    BlockTopology,
    _pad0,
)
from ._metal import metal_available as metal_available
from ._triton import triton_available as triton_available
from .cartbonded import CartBonded
from .disulfide import DisulfideScore
from .scoring import Beta2016, ScoreFunction
from .statistical import StatisticalScore

if TYPE_CHECKING:
    from ._topology import ProteinTopology
    from .prepare import PreparedSystem


class BlockScorer(eqx.Module):
    """Unified block-level scorer evaluating all 11 (subset) or 21 (beta2016) terms."""

    blocks: BlockTopology
    cartbonded: CartBonded
    disulfide: DisulfideScore
    statistical: StatisticalScore | None
    weights: Array

    @classmethod
    def from_system(
        cls,
        topology: ProteinTopology,
        scorer: ScoreFunction,
        bonds: set[tuple[int, int]] | None = None,
        *,
        block_size: int | None = None,
        heavy_size: int | None = None,
        polar_size: int | None = None,
        coordinates: np.ndarray | Array | None = None,
    ) -> BlockScorer:
        blocks = BlockTopology.from_prepared(
            topology,
            scorer,
            bonds,
            block_size=block_size,
            heavy_size=heavy_size,
            polar_size=polar_size,
            coordinates=coordinates,
        )
        return cls(
            blocks,
            scorer.cartbonded,
            scorer.disulfide,
            scorer.statistical if isinstance(scorer, Beta2016) else None,
            scorer.weights,
        )

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> BlockScorer:
        return eqx.tree_at(
            lambda s: (s.blocks, s.cartbonded, s.disulfide, s.statistical),
            self,
            (
                self.blocks.with_regions(region_a, region_b),
                self.cartbonded.interface(region_a, region_b),
                self.disulfide.interface(region_a, region_b),
                None if self.statistical is None else self.statistical.interface(region_a, region_b),
            ),
        )

    def without_kernels(self) -> BlockScorer:
        """Score in pure JAX, never on Metal or Triton."""
        return replace(self, blocks=replace(self.blocks, platform="jax"))

    def values(self, coordinates: Array) -> Array:
        pair_terms = score_blocks_whole(self.blocks, self.blocks.gather(coordinates))
        cart, dslf = self.cartbonded.values(coordinates), self.disulfide(coordinates)[None]
        if self.statistical is None:
            return jnp.concatenate((pair_terms, cart, dslf))
        return jnp.concatenate((pair_terms[:5], cart, pair_terms[5:], self.statistical.values(coordinates), dslf))

    def __call__(self, coordinates: Array) -> Array:
        return jnp.dot(self.weights, self.values(coordinates))


def _pad_scorer(
    sc: BlockScorer,
    max_res: int,
    max_bonded: int,
    max_atoms: int,
    max_cart: tuple[int, ...],
    max_dslf: int,
    max_bb: int,
    max_dun: int,
) -> BlockScorer:
    topo = sc.blocks
    pr, pk = max_res - topo.n_res, max_bonded - len(topo.bonded_paths)
    blk = eqx.tree_at(
        lambda s: (
            s.atom_indices,
            s.template_order,
            s.atom_mask,
            s.atom_types,
            s.lj_radius,
            s.charges,
            s.water_valid,
            s.region_a,
            s.region_b,
            s.donors,
            s.donor_valid,
            s.acceptors,
            s.acc_valid,
            s.water_donors,
            s.water_donor_mask,
            s.water_acceptors,
            s.water_acc_ring,
            s.water_acc_geom,
            s.water_acc_mask,
            s.pair_path_id,
            s.bonded_paths,
            s.bonded_elec_paths,
            s.bonded_hb_fwd,
            s.bonded_hb_rev,
        ),
        topo,
        (
            _pad0(topo.atom_indices, pr),
            _pad0(topo.template_order, pr),
            _pad0(topo.atom_mask, pr),
            _pad0(topo.atom_types, pr),
            _pad0(topo.lj_radius, pr),
            _pad0(topo.charges, pr),
            _pad0(topo.water_valid, pr),
            _pad0(topo.region_a, pr),
            _pad0(topo.region_b, pr),
            _pad0(topo.donors, pr),
            _pad0(topo.donor_valid, pr),
            _pad0(topo.acceptors, pr),
            _pad0(topo.acc_valid, pr),
            jnp.pad(topo.water_donors, ((0, pr), (0, 0), (0, 0)), constant_values=topo.polar_size),
            _pad0(topo.water_donor_mask, pr),
            jnp.pad(topo.water_acceptors, ((0, pr), (0, 0), (0, 0)), constant_values=topo.polar_size),
            _pad0(topo.water_acc_ring, pr),
            _pad0(topo.water_acc_geom, pr),
            _pad0(topo.water_acc_mask, pr),
            jnp.pad(topo.pair_path_id, ((0, pr), (0, pr))),
            _pad0(topo.bonded_paths, pk, 5),
            _pad0(topo.bonded_elec_paths, pk, 5),
            _pad0(topo.bonded_hb_fwd, pk, True),
            _pad0(topo.bonded_hb_rev, pk, True),
        ),
    )
    object.__setattr__(blk, "n_res", max_res)
    object.__setattr__(blk, "n_atoms", max_atoms)
    object.__setattr__(blk, "pair_capacity", 0)

    cart = eqx.tree_at(
        lambda s: (s.indices, s.parameters, s.active),
        sc.cartbonded,
        tuple(
            tuple(_pad0(arr, cap - len(arr)) for arr, cap in zip(group, max_cart, strict=True))
            for group in (sc.cartbonded.indices, sc.cartbonded.parameters, sc.cartbonded.active)
        ),
    )
    object.__setattr__(cart, "n_atoms", max_atoms)
    dslf = jax.tree.map(lambda x: _pad0(x, max_dslf - len(x)), sc.disulfide)

    stat = sc.statistical
    if stat is not None:
        bb, dun = stat.backbone, stat.dunbrack
        p_bb, p_dun, p_ref = max_bb - len(bb.active), max_dun - len(dun.active), max_res - len(stat.reference_active)
        bb = eqx.tree_at(
            lambda s: (s.indices, s.valid_backbone, s.rama_ids, s.omega_ids, s.owners, s.active),
            bb,
            (
                _pad0(bb.indices, p_bb, -1),
                _pad0(bb.valid_backbone, p_bb),
                _pad0(bb.rama_ids, p_bb, -1),
                _pad0(bb.omega_ids, p_bb),
                _pad0(bb.owners, p_bb),
                _pad0(bb.active, p_bb),
            ),
        )
        object.__setattr__(bb, "n_atoms", max_atoms)
        dun = eqx.tree_at(
            lambda s: (s.indices, s.owners, s.metadata, s.active),
            dun,
            (
                _pad0(dun.indices, p_dun, -1),
                _pad0(dun.owners, p_dun),
                {k: _pad0(v, p_dun) for k, v in dun.metadata.items()},
                _pad0(dun.active, p_dun),
            ),
        )
        stat = eqx.tree_at(
            lambda s: (s.backbone, s.dunbrack, s.reference, s.reference_active, s.owners),
            stat,
            (bb, dun, _pad0(stat.reference, p_ref), _pad0(stat.reference_active, p_ref), _pad0(stat.owners, p_ref)),
        )
    return BlockScorer(blk, cart, dslf, stat, sc.weights)


class PoseStack(eqx.Module):
    """Batched multi-pose container supporting homogeneous or heterogeneous protein stacks."""

    scorers: BlockScorer
    coordinates: Array  # [B, max_atoms, 3]
    atom_mask: Array  # [B, max_atoms]
    n_poses: int = eqx.field(static=True)
    n_atoms_per_pose: tuple[int, ...] = eqx.field(static=True)
    homogeneous: bool = eqx.field(static=True)

    @classmethod
    def from_coordinates(cls, system: PreparedSystem, coordinates: Array) -> PoseStack:
        xyz = jnp.asarray(coordinates)
        if xyz.ndim != 3 or xyz.shape[1:] != system.coordinates.shape:
            raise ValueError(f"coordinates must have shape (B, {system.coordinates.shape[0]}, 3)")
        if system.topology is None or system.blocks is None:
            raise ValueError("PoseStack requires a system returned by prepare")
        b, n = xyz.shape[0], xyz.shape[1]
        return cls(system.blocks, xyz, jnp.ones((b, n), bool), b, (n,) * b, True)

    @classmethod
    def from_systems(cls, systems: Sequence[PreparedSystem]) -> PoseStack:
        if not systems:
            raise ValueError("PoseStack.from_systems requires at least one PreparedSystem")
        block_list, topo_list = [], []
        for s in systems:
            if s.topology is None or s.blocks is None:
                raise ValueError("all systems must be returned by prepare")
            topo_list.append(s.topology)
            block_list.append(s.blocks)
        is_beta = isinstance(systems[0].scorer, Beta2016)
        if any(isinstance(s.scorer, Beta2016) != is_beta for s in systems):
            raise ValueError("all systems in a PoseStack must use the same score_function")

        max_atoms = max(len(s.coordinates) for s in systems)
        max_res = max(len(s.residue_types) for s in systems)
        max_block = max(b.blocks.block_size for b in block_list)
        max_heavy = max(b.blocks.heavy_size for b in block_list)
        max_polar = max(b.blocks.polar_size for b in block_list)

        scorers = [
            BlockScorer.from_system(topo, s.scorer, block_size=max_block, heavy_size=max_heavy, polar_size=max_polar)
            for s, topo in zip(systems, topo_list, strict=True)
        ]
        max_bonded = max(len(sc.blocks.bonded_paths) for sc in scorers)
        max_cart = tuple(max(len(sc.cartbonded.indices[k]) for sc in scorers) for k in range(5))
        max_dslf = max(len(sc.disulfide.active) for sc in scorers)
        max_bb = max((len(sc.statistical.backbone.active) for sc in scorers if sc.statistical is not None), default=0)
        max_dun = max((len(sc.statistical.dunbrack.active) for sc in scorers if sc.statistical is not None), default=0)

        padded = [
            _pad_scorer(sc, max_res, max_bonded, max_atoms, max_cart, max_dslf, max_bb, max_dun) for sc in scorers
        ]
        coords = [_pad0(s.coordinates, max_atoms - len(s.coordinates)) for s in systems]
        masks = [jnp.arange(max_atoms) < len(s.coordinates) for s in systems]
        stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *padded)
        return cls(
            stacked,
            jnp.stack(coords),
            jnp.stack(masks),
            len(systems),
            tuple(len(s.coordinates) for s in systems),
            False,
        )

    def values(self, coordinates: Array | None = None) -> Array:
        xyz = self.coordinates if coordinates is None else coordinates
        return (
            jax.vmap(self.scorers.values)(xyz)
            if self.homogeneous
            else jax.vmap(lambda s, x: s.values(x))(self.scorers, xyz)
        )

    def score(self, coordinates: Array | None = None) -> Array:
        xyz = self.coordinates if coordinates is None else coordinates
        return jax.vmap(self.scorers)(xyz) if self.homogeneous else jax.vmap(lambda s, x: s(x))(self.scorers, xyz)

    def value_and_grad(self, coordinates: Array | None = None) -> tuple[Array, Array]:
        xyz = self.coordinates if coordinates is None else coordinates
        if self.homogeneous:
            return jax.vmap(jax.value_and_grad(self.scorers))(xyz)
        return jax.vmap(lambda s, x: jax.value_and_grad(s)(x))(self.scorers, xyz)
