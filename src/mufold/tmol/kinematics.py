"""Differentiable O(log N) full-pose torsion-space kinematics and minimization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._kinematics import frames, inverse
from ._metal import mlx_stage_available, run_mlx_stage
from .blocks import BlockScorer
from .nonbonded import database
from .restraints import RestraintSet, _ensure_restraint_fn
from .rotamers import packing_database

if TYPE_CHECKING:
    from .minimization import MinimizationOptions, MinimizationResult
    from .prepare import PreparedSystem

_MAX_CHI = 4


def _build_frame(origin: Array, axis_vec: Array, ref_vec: Array) -> Array:
    """Construct a row-vector 4x4 orthonormal frame matching ``_kinematics.frames``."""
    axis = axis_vec / jnp.maximum(jnp.linalg.norm(axis_vec, axis=-1, keepdims=True), 1e-12)
    normal = jnp.cross(axis, ref_vec)
    fallback = jnp.where(
        (jnp.abs(axis[..., 0]) < 0.99)[..., None],
        jnp.asarray([1.0, 0.0, 0.0], origin.dtype),
        jnp.asarray([0.0, 1.0, 0.0], origin.dtype),
    )
    ref_n = jnp.linalg.norm(ref_vec, axis=-1, keepdims=True)
    norm_n = jnp.linalg.norm(normal, axis=-1, keepdims=True)
    normal = jnp.where((ref_n < 1e-6) | (norm_n < 0.01 * ref_n), jnp.cross(axis, fallback), normal)
    normal = normal / jnp.maximum(jnp.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    tangent = jnp.cross(normal, axis)
    tangent = tangent / jnp.maximum(jnp.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
    eye = jnp.broadcast_to(jnp.eye(4, dtype=origin.dtype), (*origin.shape[:-1], 4, 4))
    return eye.at[..., :3, :3].set(jnp.stack((axis, tangent, normal), axis=-2)).at[..., 3, :3].set(origin)


def _rot_x_left(local: Array, angle: Array) -> Array:
    """Left-multiply row-vector 4x4 transform(s) by right-handed Rot_x(angle)."""
    c, s = jnp.cos(angle)[..., None], jnp.sin(angle)[..., None]
    y, z = local[..., 1, :], local[..., 2, :]
    return local.at[..., 1, :].set(c * y + s * z).at[..., 2, :].set(-s * y + c * z)


def _rodrigues(rotvec: Array) -> Array:
    """Differentiable Rodrigues rotation matrix ``R`` for row vectors (``v @ R``)."""
    theta2 = jnp.sum(rotvec * rotvec, axis=-1, keepdims=True)
    small = theta2 < 1e-8
    theta = jnp.sqrt(jnp.where(small, 1.0, theta2))
    # Taylor expansion near 0 avoids 0/0 in both forward and backward passes.
    a = jnp.where(small, 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0, jnp.sin(theta) / theta)
    b = jnp.where(
        small, 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0, (1.0 - jnp.cos(theta)) / jnp.where(small, 1.0, theta2)
    )
    wx, wy, wz = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    z = jnp.zeros_like(wx)
    # Row-vector skew matrix K^T so v @ (I + a*K^T + b*(K^T)^2) rotates v by +rotvec.
    kt = jnp.stack(
        (
            jnp.stack((z, wz, -wy), axis=-1),
            jnp.stack((-wz, z, wx), axis=-1),
            jnp.stack((wy, -wx, z), axis=-1),
        ),
        axis=-2,
    )
    eye = jnp.broadcast_to(jnp.eye(3, dtype=rotvec.dtype), (*rotvec.shape[:-1], 3, 3))
    return eye + a[..., None] * kt + b[..., None] * (kt @ kt)


def _apply_jump(root_frame: Array, rotvec: Array, trans: Array) -> Array:
    """Apply a 6-DOF rigid-body jump around the chain root origin."""
    rot = _rodrigues(rotvec)
    out = root_frame.at[..., :3, :3].set(root_frame[..., :3, :3] @ rot)
    return out.at[..., 3, :3].set(root_frame[..., 3, :3] + trans)


@dataclass(frozen=True)
class KinematicMoveMap:
    """Controls which internal coordinates are optimized in ``kinematic_relax``."""

    backbone: bool = True
    sidechain: bool = True
    omega: bool = False
    jumps: bool = False
    residue_mask: np.ndarray | None = None


class KinematicTree(eqx.Module):
    """Differentiable two-level full-pose kinematic tree (O(log N) backbone + parallel sidechains).

    At ``delta_dofs == 0``, ``coordinates(zeros)`` reproduces the initial atomic coordinates
    to floating-point machine precision.
    """

    # Backbone chain [3*R, 4, 4] ordered [N_0, CA_0, C_0, N_1, CA_1, C_1, ...]
    bb_local: Array  # [3*R, 4, 4]
    bb_is_root: Array  # [3*R] bool (True at each chain-start N)
    bb_bonded_n: Array  # [R] bool (True when residue r has a peptide bond to r-1)
    bb_phi_allowed: Array  # [R] bool (False on chain-start N or PRO ring)
    bb_psi_allowed: Array  # [R] bool
    bb_chain_id: Array  # [R] int32
    chain_root_res: Array  # [C] int32

    # Per-residue local kinforest [R, K, 4, 4] rooted at (N, CA, C)
    res_local: Array  # [R, K, 4, 4]
    res_parent: Array  # [R, K] int32 (index in 0..K-1)
    res_depth: Array  # [R, K] int32 (0 for N/CA/C roots, 1..max_depth for children)
    res_bb_slot: Array  # [R, K] int32 (0=N, 1=CA, 2=C for depth-0 roots, -1 otherwise)
    res_atom_idx: Array  # [R, K] int32 (global atom index)
    res_valid: Array  # [R, K] bool
    res_chi_nodes: Array  # [R, 4] int32 (local kinforest index for chi_1..4, 0 if unused)
    res_chi_mask: Array  # [R, 4] bool (True for controllable, non-PRO chis)

    # Static dimensions
    n_atoms: int = eqx.field(static=True)
    n_res: int = eqx.field(static=True)
    n_chains: int = eqx.field(static=True)
    max_k: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)

    @property
    def n_dofs(self) -> int:
        """Total packed DOF count: ``3*R (phi,psi,omega) + 4*R (chi) + 6*C (jumps)``."""
        return 7 * self.n_res + 6 * self.n_chains

    def dof_mask(self, move_map: KinematicMoveMap | None = None) -> Array:
        """Return boolean mask ``[n_dofs]`` selecting active internal DOFs."""
        mm = KinematicMoveMap() if move_map is None else move_map
        r_mask = jnp.ones((self.n_res,), bool) if mm.residue_mask is None else jnp.asarray(mm.residue_mask, bool)
        if r_mask.shape != (self.n_res,):
            raise ValueError(f"residue_mask must have shape ({self.n_res},)")
        phi_m = r_mask & self.bb_phi_allowed & jnp.asarray(mm.backbone)
        psi_m = r_mask & self.bb_psi_allowed & jnp.asarray(mm.backbone)
        omg_m = r_mask & self.bb_bonded_n & jnp.asarray(mm.omega)
        chi_m = r_mask[:, None] & self.res_chi_mask & jnp.asarray(mm.sidechain)
        jump_m = jnp.full((self.n_chains, 6), bool(mm.jumps), bool)
        # Keep the first chain anchored when jumps are enabled on multi-chain complexes,
        # or free if single-chain jumps are explicitly requested.
        if self.n_chains > 1 and mm.jumps:
            jump_m = jump_m.at[0].set(False)
        return jnp.concatenate((phi_m, psi_m, omg_m, chi_m.reshape(-1), jump_m.reshape(-1)))

    def unpack_dofs(self, dofs: Array) -> tuple[Array, Array, Array, Array, Array]:
        """Split flat ``[n_dofs]`` vector into ``(d_phi, d_psi, d_omega, d_chi, d_jumps)``."""
        r = self.n_res
        d_phi = dofs[0:r]
        d_psi = dofs[r : 2 * r]
        d_omega = dofs[2 * r : 3 * r]
        d_chi = dofs[3 * r : 7 * r].reshape(r, _MAX_CHI)
        d_jumps = dofs[7 * r :].reshape(self.n_chains, 6)
        return d_phi, d_psi, d_omega, d_chi, d_jumps

    def coordinates(self, delta_dofs: Array) -> Array:
        """Evaluate global atomic coordinates ``[n_atoms, 3]`` from ``delta_dofs``."""
        dtype = delta_dofs.dtype
        d_phi, d_psi, d_omega, d_chi, d_jumps = self.unpack_dofs(delta_dofs)

        # Level 1: O(log N) parallel backbone scan across all chains.
        bb_loc = self.bb_local.astype(dtype).reshape(self.n_res, 3, 4, 4)
        n_loc, ca_loc, c_loc = bb_loc[:, 0], bb_loc[:, 1], bb_loc[:, 2]

        # Apply omega at bonded N, or 6-DOF rigid-body jump at chain-root N.
        n_rot = _rot_x_left(n_loc, jnp.where(self.bb_bonded_n, d_omega, 0.0))
        root_jumps = d_jumps[self.bb_chain_id]
        n_jump = _apply_jump(n_loc, root_jumps[:, :3], root_jumps[:, 3:])
        n_loc = jnp.where(self.bb_bonded_n[:, None, None], n_rot, n_jump)
        ca_loc = _rot_x_left(ca_loc, jnp.where(self.bb_phi_allowed, d_phi, 0.0))
        c_loc = _rot_x_left(c_loc, jnp.where(self.bb_psi_allowed, d_psi, 0.0))

        seq_loc = jnp.stack((n_loc, ca_loc, c_loc), axis=1).reshape(3 * self.n_res, 4, 4)

        def _compose(a: tuple[Array, Array], b: tuple[Array, Array]) -> tuple[Array, Array]:
            ta, ra = a
            tb, rb = b
            return jnp.where(rb[:, None, None], tb, tb @ ta), ra | rb

        bb_global, _ = jax.lax.associative_scan(_compose, (seq_loc, self.bb_is_root))
        bb_global = bb_global.reshape(self.n_res, 3, 4, 4)  # [R, 3, 4, 4] = (N, CA, C)

        # Level 2: Parallel per-residue sidechain + backbone-attached atom reconstruction.
        res_loc = self.res_local.astype(dtype)  # [R, K, 4, 4]
        r_idx = jnp.arange(self.n_res)
        for c in range(_MAX_CHI):
            node = self.res_chi_nodes[:, c]
            angle = jnp.where(self.res_chi_mask[:, c], d_chi[:, c], 0.0)
            rotated = _rot_x_left(res_loc[r_idx, node], angle)
            res_loc = res_loc.at[r_idx, node].set(rotated)

        # Seed depth-0 roots (N, CA, C) from updated global backbone frames.
        slot_safe = jnp.maximum(self.res_bb_slot, 0)
        g = bb_global[r_idx[:, None], slot_safe]  # [R, K, 4, 4]
        for depth in range(1, self.max_depth + 1):
            at_d = (self.res_depth == depth) & self.res_valid
            parent_g = g[r_idx[:, None], self.res_parent]
            g = jnp.where(at_d[:, :, None, None], res_loc @ parent_g, g)

        # Scatter reconstructed [R, K, 3] atom positions back to flat [n_atoms, 3].
        padded = jnp.zeros((self.n_atoms + 1, 3), dtype)
        dest = jnp.where(self.res_valid, self.res_atom_idx, self.n_atoms)
        return padded.at[dest.reshape(-1)].set(g[..., 3, :3].reshape(-1, 3))[: self.n_atoms]

    @classmethod
    def from_system(cls, system: PreparedSystem, *, coordinates: Array | None = None) -> KinematicTree:
        """Build a KinematicTree from a PreparedSystem and initial coordinates."""
        if system.topology is None:
            raise ValueError("KinematicTree.from_system requires system.topology")
        topo = system.topology
        n_res = len(topo.residue_types)
        coords = jnp.asarray(system.coordinates if coordinates is None else coordinates, jnp.float32)
        n_atoms = len(coords)
        db = database()["residues"]
        pdb = packing_database()["residues"]

        # 1. Identify backbone (N, CA, C) global indices & peptide connectivity per residue.
        n_idx = np.empty(n_res, np.int32)
        ca_idx = np.empty(n_res, np.int32)
        c_idx = np.empty(n_res, np.int32)
        bonded_n = np.zeros(n_res, bool)
        phi_allowed = np.ones(n_res, bool)
        psi_allowed = np.ones(n_res, bool)
        chain_id = np.zeros(n_res, np.int32)
        chain_roots: list[int] = []

        for r, (rtype, mapping) in enumerate(zip(topo.residue_types, topo.atom_maps, strict=True)):
            names = {str(n): int(mapping[i]) for i, n in enumerate(db[rtype]["atom_names"])}
            n_idx[r], ca_idx[r], c_idx[r] = names["N"], names["CA"], names["C"]
            peer = topo.peers.get((r, "down"))
            is_bonded = peer is not None and peer[0] == r - 1
            bonded_n[r] = is_bonded
            if not is_bonded:
                chain_roots.append(r)
            chain_id[r] = len(chain_roots) - 1
            if db[rtype]["name3"] == "PRO":
                phi_allowed[r] = False
            if not is_bonded:
                phi_allowed[r] = False

        # 2. Construct exact initial global backbone frames G_N, G_CA, G_C.
        xyz_n, xyz_ca, xyz_c = coords[n_idx], coords[ca_idx], coords[c_idx]
        prev_c = jnp.concatenate((xyz_c[:1], xyz_c[:-1]), axis=0)
        bonded_j = jnp.asarray(bonded_n)
        # At bonded N: axis = N - C_prev (omega rotation axis). At chain root: axis = CA - N.
        n_axis = jnp.where(bonded_j[:, None], xyz_n - prev_c, xyz_ca - xyz_n)
        n_ref = jnp.where(bonded_j[:, None], xyz_ca - xyz_n, xyz_c - xyz_ca)
        g_n = _build_frame(xyz_n, n_axis, n_ref)
        g_ca = _build_frame(xyz_ca, xyz_ca - xyz_n, xyz_c - xyz_ca)
        g_c = _build_frame(xyz_c, xyz_c - xyz_ca, xyz_n - xyz_ca)

        prev_g_c = jnp.concatenate((g_c[:1], g_c[:-1]), axis=0)
        l_n = jnp.where(bonded_j[:, None, None], g_n @ inverse(prev_g_c), g_n)
        l_ca = g_ca @ inverse(g_n)
        l_c = g_c @ inverse(g_ca)
        bb_local = jnp.stack((l_n, l_ca, l_c), axis=1).reshape(3 * n_res, 4, 4)
        bb_is_root = np.zeros(3 * n_res, bool)
        for r in chain_roots:
            bb_is_root[3 * r] = True

        # 3. Build per-residue local kinforest transforms rooted at (G_N, G_CA, G_C).
        max_k = max(len(pdb[rtype]["kinematics"]["id"]) for rtype in topo.residue_types)
        res_local_list = []
        res_parent = np.zeros((n_res, max_k), np.int32)
        res_depth = np.zeros((n_res, max_k), np.int32)
        res_bb_slot = np.full((n_res, max_k), -1, np.int32)
        res_atom_idx = np.zeros((n_res, max_k), np.int32)
        res_valid = np.zeros((n_res, max_k), bool)
        res_chi_nodes = np.zeros((n_res, _MAX_CHI), np.int32)
        res_chi_mask = np.zeros((n_res, _MAX_CHI), bool)
        max_depth = 0

        for r, (rtype, mapping) in enumerate(zip(topo.residue_types, topo.atom_maps, strict=True)):
            rec = pdb[rtype]
            kin = rec["kinematics"]
            ids = np.asarray(kin["id"], np.int32)
            parents = np.asarray(kin["parent"], np.int32)
            fx = np.asarray(kin["frame_x"], np.int32)
            fy = np.asarray(kin["frame_y"], np.int32)
            fz = np.asarray(kin["frame_z"], np.int32)
            k_len = len(ids)
            anames = [str(db[rtype]["atom_names"][i]) for i in ids]
            g_atom = mapping[ids]

            # Build native kinforest global frames for all non-root atoms in residue r.
            g_kin = frames(coords[g_atom], jnp.asarray(fx), jnp.asarray(fy), jnp.asarray(fz))
            # Override N, CA, C frames with exact Level-1 backbone frames so depth-0 roots match seamlessly!
            bb_map = {"N": 0, "CA": 1, "C": 2}
            bb_frames_r = (g_n[r], g_ca[r], g_c[r])
            root_k = {}
            for k, an in enumerate(anames):
                if an in bb_map:
                    slot = bb_map[an]
                    root_k[k] = slot
                    g_kin = g_kin.at[k].set(bb_frames_r[slot])

            # Recompute depths relative to the 3 depth-0 roots (N, CA, C).
            depths = np.zeros(k_len, np.int32)
            eff_parents = np.maximum(parents, 0)
            for k in range(k_len):
                if k in root_k:
                    depths[k] = 0
                    eff_parents[k] = k
                    res_bb_slot[r, k] = root_k[k]
                else:
                    depths[k] = depths[eff_parents[k]] + 1
            max_depth = max(max_depth, int(depths.max()))

            loc_r = g_kin @ inverse(g_kin[jnp.asarray(eff_parents)])
            pad_k = max_k - k_len
            if pad_k > 0:
                eye_pad = jnp.broadcast_to(jnp.eye(4, dtype=coords.dtype), (pad_k, 4, 4))
                loc_r = jnp.concatenate((loc_r, eye_pad), axis=0)
            res_local_list.append(loc_r)
            res_parent[r, :k_len] = eff_parents
            res_depth[r, :k_len] = depths
            res_atom_idx[r, :k_len] = g_atom
            res_valid[r, :k_len] = True

            # Record controllable sidechain chi nodes (freeze PRO ring chis by default).
            is_pro = db[rtype]["name3"] == "PRO"
            kfo = np.asarray(kin["kinforest_idx"], np.int32)
            chi_slot = 0
            for ch in rec["chis"]:
                if ch["controllable"] and not is_pro and chi_slot < _MAX_CHI:
                    res_chi_nodes[r, chi_slot] = int(kfo[ch["atoms"][2]])
                    res_chi_mask[r, chi_slot] = True
                    chi_slot += 1

        return cls(
            bb_local=bb_local,
            bb_is_root=jnp.asarray(bb_is_root),
            bb_bonded_n=jnp.asarray(bonded_n),
            bb_phi_allowed=jnp.asarray(phi_allowed),
            bb_psi_allowed=jnp.asarray(psi_allowed),
            bb_chain_id=jnp.asarray(chain_id, jnp.int32),
            chain_root_res=jnp.asarray(chain_roots, jnp.int32),
            res_local=jnp.stack(res_local_list, axis=0),
            res_parent=jnp.asarray(res_parent, jnp.int32),
            res_depth=jnp.asarray(res_depth, jnp.int32),
            res_bb_slot=jnp.asarray(res_bb_slot, jnp.int32),
            res_atom_idx=jnp.asarray(res_atom_idx, jnp.int32),
            res_valid=jnp.asarray(res_valid),
            res_chi_nodes=jnp.asarray(res_chi_nodes, jnp.int32),
            res_chi_mask=jnp.asarray(res_chi_mask),
            n_atoms=n_atoms,
            n_res=n_res,
            n_chains=len(chain_roots),
            max_k=max_k,
            max_depth=max_depth,
        )


def _kinematic_relax_impl(
    tree: KinematicTree,
    scorer: BlockScorer,
    weights: Array,
    restraints: Callable[[Array], Array] | None,
    dof_mask: Array,
    x0: Array,
    *,
    max_iter: int,
    history_size: int,
    lr: float,
    atol: float | None,
    rtol: float | None,
    gradtol: float | None,
    patience: int,
    minstep: float,
    fixed_iterations: bool,
    record_trajectory: bool,
    use_x64_gram: bool,
) -> tuple[Array, object]:
    from .minimization import _run_lbfgs_armijo

    def eval_fn(dofs: Array) -> tuple[Array, Array, Array, Array]:
        def objective(d: Array) -> tuple[Array, Array]:
            xyz = tree.coordinates(jnp.where(dof_mask, d, 0.0))
            terms = scorer.values(xyz)
            val = jnp.dot(weights, terms)
            if restraints is not None:
                val = val + restraints(xyz)
            return val, terms

        (val, terms), grad = jax.value_and_grad(objective, has_aux=True)(dofs)
        grad = jnp.where(dof_mask, grad, 0.0)
        finite = jnp.isfinite(val) & jnp.all(jnp.isfinite(grad)) & jnp.all(jnp.isfinite(dofs))
        return val, grad, finite, terms

    final = _run_lbfgs_armijo(
        eval_fn,
        x0,
        max_iter=max_iter,
        history_size=history_size,
        lr=lr,
        atol=atol,
        rtol=rtol,
        gradtol=gradtol,
        patience=patience,
        minstep=minstep,
        fixed_iterations=fixed_iterations,
        record_trajectory=record_trajectory,
        use_x64_gram=use_x64_gram,
    )
    final_dofs = jnp.where(dof_mask, final.x, 0.0)
    return tree.coordinates(final_dofs), final


_run_kinematic_relax = partial(
    jax.jit,
    static_argnames=(
        "max_iter",
        "history_size",
        "lr",
        "atol",
        "rtol",
        "gradtol",
        "patience",
        "minstep",
        "fixed_iterations",
        "record_trajectory",
        "use_x64_gram",
    ),
)(_kinematic_relax_impl)


def kinematic_relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    move_map: KinematicMoveMap | None = None,
    restraints: RestraintSet | Callable[[Array], Array] | None = None,
    options: MinimizationOptions | None = None,
    execution_device: Literal["auto", "input", "cpu"] = "auto",
) -> MinimizationResult:
    """Minimize a prepared protein in internal torsion space (``phi, psi, omega, chi, jumps``)."""
    from dataclasses import replace

    from .minimization import MinimizationOptions, _maybe_x64, _result_on_device, _unpack_result

    if execution_device not in ("auto", "input", "cpu"):
        raise ValueError("execution_device must be 'auto', 'input', or 'cpu'")
    options = MinimizationOptions() if options is None else options
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates, jnp.float32)
    if xyz.shape != system.coordinates.shape:
        raise ValueError("coordinates must match the prepared system shape")
    if not np.isfinite(np.asarray(xyz)).all():
        raise ValueError("coordinates must be finite")

    input_device = xyz.device
    target_device = jax.devices("cpu")[0] if execution_device == "cpu" else input_device
    if system.blocks is not None:
        blocks = system.blocks
    else:
        if system.topology is None:
            raise ValueError("kinematic_relax requires a system returned by prepare")
        blocks = BlockScorer.from_system(system.topology, system.scorer)
    rest_fn = _ensure_restraint_fn(restraints)

    with jax.default_device(target_device):
        xyz_dev = jax.device_put(xyz, target_device)
        blocks_dev = jax.device_put(blocks, target_device)
        weights_dev = jax.device_put(system.scorer.weights, target_device)
        rest_dev = None if rest_fn is None else jax.device_put(rest_fn, target_device)
        tree = KinematicTree.from_system(system, coordinates=xyz_dev)
        mask = tree.dof_mask(move_map)
        x0 = jnp.zeros((tree.n_dofs,), jnp.float32)
        use_mlx_stage = (
            isinstance(target_device, jax.Device)
            and target_device.platform == "cpu"
            and execution_device != "cpu"
            and mlx_stage_available()
        )
        use_x64 = isinstance(target_device, jax.Device) and target_device.platform != "mps" and not use_mlx_stage
        kw = {
            "max_iter": options.max_iter,
            "history_size": options.history_size,
            "lr": options.lr,
            "atol": options.atol,
            "rtol": options.rtol,
            "gradtol": options.gradtol,
            "patience": options.patience,
            "minstep": options.minstep,
            "fixed_iterations": options.fixed_iterations,
            "record_trajectory": options.record_trajectory,
            "use_x64_gram": use_x64,
        }
        if use_mlx_stage:
            final_xyz, final_state = run_mlx_stage(
                ("kinematic_relax", tuple(kw.items())),
                partial(_kinematic_relax_impl, **kw),
                tree,
                blocks_dev,
                weights_dev,
                rest_dev,
                mask,
                x0,
            )
        else:
            with _maybe_x64(use_x64):
                final_xyz, final_state = _run_kinematic_relax(tree, blocks_dev, weights_dev, rest_dev, mask, x0, **kw)

        res = _unpack_result(
            final_state,  # type: ignore[arg-type]
            (tree.n_dofs,),
            options.record_trajectory,
            has_terms=True,
            device=str(target_device),
        )
        coord_hist = (
            None
            if res.coordinate_history is None
            else jax.vmap(lambda d: tree.coordinates(jnp.where(mask, d, 0.0)))(res.coordinate_history)
        )
        res = replace(res, coordinates=final_xyz.astype(xyz.dtype), coordinate_history=coord_hist)
        return res if target_device == input_device else _result_on_device(res, input_device)
