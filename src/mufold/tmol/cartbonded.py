import json
from collections.abc import Sequence
from functools import cache
from itertools import permutations
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._cystine import add_cystines, cartbonded_record
from ._parameters import parameter_bytes
from .hbond import _angle, _norm
from .nonbonded import REFERENCE_REVISION, database, interface_masks

TERMS = ("cart_lengths", "cart_angles", "cart_torsions", "cart_impropers", "cart_hxltorsions")


@cache
def cartbonded_database() -> dict[str, Any]:
    data = json.loads(parameter_bytes("cartbonded_parameters.json.zst"))
    if data["revision"] != REFERENCE_REVISION:
        raise ValueError("Cartesian bonded parameters do not match the pinned protein database")
    if tuple(data["terms"]) != TERMS:
        raise ValueError("Cartesian bonded score terms do not match")
    add_cystines(data["residues"], database()["residues"], cartbonded_record)
    return data


@jax.custom_jvp
def _dihedral(a: Array, b: Array, c: Array, d: Array) -> Array:
    f, g, h = a - b, b - c, d - c
    normal_a, normal_b = jnp.cross(f, g), jnp.cross(h, g)
    cosine = jnp.sum(normal_a * normal_b, axis=-1) / (_norm(normal_a) * _norm(normal_b))
    sign = jnp.where(jnp.sum(g * jnp.cross(normal_a, normal_b), axis=-1) >= 0, -1, 1)
    return sign * jnp.arccos(jnp.clip(cosine, -1, 1))


@_dihedral.defjvp
def _dihedral_jvp(
    primals: tuple[Array, Array, Array, Array], tangents: tuple[Array, Array, Array, Array]
) -> tuple[Array, Array]:
    a, b, c, d = primals
    f, g, h = a - b, b - c, d - c
    normal_a, normal_b = jnp.cross(f, g), jnp.cross(h, g)
    aa, bb = jnp.sum(normal_a * normal_a, axis=-1), jnp.sum(normal_b * normal_b, axis=-1)
    gn = _norm(g)
    da = -gn[..., None] * normal_a / aa[..., None]
    dd = gn[..., None] * normal_b / bb[..., None]
    correction = (jnp.sum(f * g, axis=-1) / (aa * gn))[..., None] * normal_a - (jnp.sum(h * g, axis=-1) / (bb * gn))[
        ..., None
    ] * normal_b
    db, dc = -da + correction, -dd - correction
    derivative = jnp.sum(
        jnp.stack([jnp.sum(grad * tangent, axis=-1) for grad, tangent in zip((da, db, dc, dd), tangents, strict=True)]),
        axis=0,
    )
    return _dihedral(*primals), derivative


class CartBonded(eqx.Module):
    """Five unweighted terms on a fixed covalent topology, in input atom order."""

    indices: tuple[Array, ...]
    parameters: tuple[Array, ...]
    active: tuple[Array, ...]
    n_atoms: int = eqx.field(static=True)

    def __init__(self, n_atoms: int, indices: Sequence[np.ndarray], parameters: Sequence[np.ndarray]) -> None:
        if n_atoms < 1 or len(indices) != 5 or len(parameters) != 5:
            raise ValueError("Cartesian bonded topology requires atoms and five parameter groups")
        for arity, atoms, params in zip((2, 3, 4, 4, 4), indices, parameters, strict=True):
            if atoms.ndim != 2 or atoms.shape[1] != arity or atoms.dtype.kind not in "iu":
                raise ValueError("Cartesian bonded atom indices have an invalid shape or dtype")
            if np.any(atoms < 0) or np.any(atoms >= n_atoms):
                raise ValueError("Cartesian bonded atom index outside the coordinate layout")
            if params.shape != (len(atoms), 6) or not np.isfinite(params).all():
                raise ValueError("Cartesian bonded parameters require six finite values per subgraph")
        self.n_atoms = n_atoms
        self.indices = tuple(jnp.asarray(x, jnp.int32) for x in indices)
        self.parameters = tuple(jnp.asarray(p, jnp.float32) for p in parameters)
        self.active = tuple(jnp.ones(len(x), bool) for x in indices)

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> "CartBonded":
        a, b = interface_masks(self.n_atoms, region_a, region_b)
        active = tuple(
            mask
            & jnp.all(jnp.asarray(a | b)[atoms], axis=1)
            & jnp.any(jnp.asarray(a)[atoms], axis=1)
            & jnp.any(jnp.asarray(b)[atoms], axis=1)
            for atoms, mask in zip(self.indices, self.active, strict=True)
        )
        return eqx.tree_at(lambda s: s.active, self, active)

    def values(self, coordinates: Array) -> Array:
        if coordinates.shape != (self.n_atoms, 3):
            raise ValueError("coordinates must have shape (n_atoms, 3)")
        # Mask before geometry: disabled subgraphs must not introduce NaN forces.
        dummy = jnp.asarray([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], coordinates.dtype)
        result = []
        for kind, (atoms, p, active) in enumerate(zip(self.indices, self.parameters, self.active, strict=True)):
            xyz = jnp.where(active[:, None, None], coordinates[atoms], dummy[: atoms.shape[1]])
            if kind == 0:
                delta = _norm(xyz[:, 0] - xyz[:, 1]) - p[:, 0]
                energy = 0.5 * p[:, 1] * delta**2
            elif kind == 1:
                delta = _angle(xyz[:, 0] - xyz[:, 1], xyz[:, 2] - xyz[:, 1]) - p[:, 0]
                energy = 0.5 * p[:, 1] * delta**2
            else:
                torsion = _dihedral(*(xyz[:, i] for i in range(4)))
                phases = torsion[:, None] * jnp.arange(1, 4) - p[:, 3:]
                energy = jnp.sum(p[:, :3] * (jnp.cos(phases) + 1), axis=1)
            result.append(jnp.sum(jnp.where(active, energy, 0)))
        return jnp.stack(result)

    def terms(self, coordinates: Array) -> dict[str, Array]:
        values = self.values(coordinates)
        return {name: values[i] for i, name in enumerate(TERMS)}


def prepare_cartbonded(
    n_atoms: int,
    residue_types: Sequence[str],
    atom_maps: Sequence[np.ndarray],
    connections: Sequence[tuple[int, str, int, str]],
) -> CartBonded:
    data = cartbonded_database()
    records = [data["residues"][name] for name in residue_types]
    lookup = {tuple(row[:4]): row[4] for row in data["lookup"]}
    graphs: list[list[list[int]]] = [[] for _ in TERMS]
    parameters: list[list[list[float]]] = [[] for _ in TERMS]

    def append(atoms: list[int], index: int) -> None:
        p = data["parameters"][index]
        kind = int(p[0])
        graphs[kind].append(atoms)
        parameters[kind].append(p[1:])

    for record, mapping in zip(records, atom_maps, strict=True):
        for *local, index in record["intra"]:
            append([int(mapping[a]) for a in local if a >= 0], index)

    for first, port1, second, port2 in connections:
        # Upstream has no nonzero parameters across S-S; dslf_fa13 scores that bond.
        if port1 == "dslf":
            continue
        # Native lookup visits both orientations; retain its multiplicity.
        for a, port_a, b, port_b in ((first, port1, second, port2), (second, port2, first, port1)):
            ra, rb = records[a], records[b]
            paths_a, paths_b = ra["connections"][port_a], rb["connections"][port_b]

            def resolve(local_a: list[int], local_b: list[int], across: list[bool], a: int = a, b: int = b) -> None:
                local = iter(local_a), iter(local_b)
                ordered = [(b if other else a, next(local[int(other)])) for other in across]
                for mode in ("unique", "wildcard"):
                    key = tuple(
                        records[r]["cross" if other else mode][i] for (r, i), other in zip(ordered, across, strict=True)
                    )
                    index = lookup.get((*key, *([-1] * (4 - len(key)))))
                    if index is not None:
                        append([int(atom_maps[r][i]) for r, i in ordered], index)
                        break

            for pa in paths_a:
                for pb in paths_b:
                    size = len(pa) + len(pb)
                    if size > 4:
                        continue
                    ordered = [(a, i) for i in reversed(pa)] + [(b, i) for i in pb]
                    if size == 4 and not all(records[r]["rosetta"][i] for r, i in ordered[1:3]):
                        continue
                    resolve(list(reversed(pa)), pb, [False] * len(pa) + [True] * len(pb))

            neighbors = [path[1] for path in paths_a if len(path) == 2]
            centre, partner = paths_a[0][0], paths_b[0][0]
            if len(neighbors) == 2 and ra["rosetta"][centre]:
                items = [(neighbors[0], False), (neighbors[1], False), (partner, True)]
                for one, two, three in permutations(items):
                    ordered = (one, two, (centre, False), three)
                    resolve(
                        [i for i, other in ordered if not other],
                        [i for i, other in ordered if other],
                        [other for _, other in ordered],
                    )
    return CartBonded(
        n_atoms,
        [np.asarray(rows, np.int32).reshape(-1, arity) for rows, arity in zip(graphs, (2, 3, 4, 4, 4), strict=True)],
        [np.asarray(rows, np.float32).reshape(-1, 6) for rows in parameters],
    )
