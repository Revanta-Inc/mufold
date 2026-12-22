# mufold.tmol

Differentiable all-atom protein scoring (`beta2016`), leaf-atom completion,
rotamer packing, and Cartesian or torsion-space FastRelax in pure JAX, based on
[Tmol](https://github.com/RosettaCommons/tmol).

## Capabilities

| Capability | Support |
| --- | --- |
| Canonical proteins (monomers & multimers) | Yes (84 templates, incl. `HIS`/`HIS_D` and termini) |
| DNA / RNA / ligands / metals / non-canonical residues | No |
| Leaf-atom completion (`H`, `O`, `OXT`) | Yes (differentiable via `AtomCompletion`) |
| `beta2016` energy & gradients | Yes (20 active terms + `dslf_fa13`) |
| Interface scoring | Yes (`scorer.interface`) |
| Rotamer packing | Yes (fixed-identity simulated annealing) |
| Cartesian & torsion minimization | Yes (`relax`, `relax_batch`, `kinematic_relax`) |
| FastRelax | Yes (`cartesian` and `torsion` space) |
| Restraints (coordinate, distance, dihedral) | Yes (`RestraintSet`) |
| GPU acceleration (CUDA Triton / Apple Silicon MLX) | Yes (zero-toolchain, pure-JAX fallback) |

`mufold.tmol` runs on JAX, NumPy, and SciPy with **no C++/CUDA build step** and
no PyTorch dependency. It also supports **batched `PoseStack` scoring and
minimization** (homogeneous or heterogeneous protein stacks) and **full-pose
`O(log N)` torsion kinematics** (`KinematicTree`).

## Quick start

Structure predictors output heavy atoms only, so complete hydrogens and terminal
oxygens first with `complete_atoms`, prepare a `beta2016` system, and run
`fast_relax`:

```python
from mufold.atom_array import get_residue_starts
from mufold.tmol import complete_atoms, fast_relax, prepare

# Disambiguate neutral histidines ("HIS" vs "HIS_D") explicitly when present.
res_types = [
    "HIS" if r == "HIS" else None
    for r in heavy_atoms.res_name[get_residue_starts(heavy_atoms)]
]
completed = complete_atoms(heavy_atoms, residue_types=res_types)
system = prepare(completed.atoms)

relaxed = fast_relax(system)
print(f"beta2016: {relaxed.initial_energy:.2f} -> {relaxed.energy:.2f}")
print(system.scorer.terms(relaxed.coordinates))  # unweighted per-term scores
```

Defaults: `prepare(..., score_function="beta2016")` (all 20 terms; pass
`score_function="subset"` for the 10-term nonbonded/hbond/cartbonded subset),
`FastRelaxOptions(repeats=2)` with the 4-stage MonomerRelax2019
ramp, `MinimizationOptions(max_iter=200, atol=1e-2)`.

## Usage

### Score functions, residue templates, and gradients

`prepare` supports two score functions, both returning Tmol score units (an
interface score is not a binding free energy or affinity):

- `"beta2016"` (default) — all 20 active terms in `BETA2016_TERMS` order,
  combining `TERMS` with `lk_ball_iso`, `lk_ball`, `lk_bridge`,
  `lk_bridge_uncpl`, `omega`, `rama`, `dunbrack_rot`, `dunbrack_rotdev`,
  `dunbrack_semirot`, and `ref`.
- `"subset"` — 10 terms in `TERMS` order (`fa_ljatr`, `fa_ljrep`,
  `fa_lk`, `fa_elec`, `hbond`, and the five `cart_*` bonded terms).

Pass `weights=` to override term weights, or call `system.scorer.interface(region_a, region_b)`
with disjoint per-atom boolean masks to score cross-interface interactions only.

`prepare` requires a complete all-atom `AtomArray` (every template atom,
including hydrogens and termini, at finite coordinates with positive occupancy).
`complete_atoms` reconstructs missing hydrogens and backbone `O`/`OXT` from
observed heavy atoms without moving them; all side-chain heavy atoms must be
present, and ambiguous protonation states (such as neutral `HIS` vs `HIS_D`)
must be named via `residue_types=` or a per-residue `tmol_residue_type`
annotation.

Because `completed.builder` is a differentiable `AtomCompletion` map, you can
differentiate `beta2016` directly back to the original heavy-atom coordinates:

```python
import equinox as eqx
import jax
import jax.numpy as jnp

energy_and_grad = eqx.filter_jit(
    lambda scorer, builder, xyz: jax.value_and_grad(lambda x: scorer(builder(x)))(xyz)
)
energy, grad = energy_and_grad(
    system.scorer, completed.builder, jnp.asarray(heavy_atoms.coord)
)
```

### Rotamer packing and FastRelax

Run fixed-identity side-chain repacking on its own with `pack_rotamers`, or
combine ramped packing and minimization with `fast_relax`:

```python
from mufold.tmol import FastRelaxOptions, PackingOptions, fast_relax, pack_rotamers

packed = pack_rotamers(system, options=PackingOptions(seed=0, n_trajectories=4))

relaxed = fast_relax(
    system,
    coordinate_space="torsion",  # or "cartesian" (default)
    options=FastRelaxOptions(repeats=2, packing=PackingOptions(seed=0)),
)
```

Pass `packable=` (per-residue boolean mask) to restrict which side chains repack.
To freeze atoms, pass `movable=` (per-atom boolean mask) in Cartesian space or
`move_map=` (a `KinematicMoveMap`) in torsion space.

### Cartesian, torsion, and batched minimization

Use `relax` for single-pose Cartesian L-BFGS + Armijo minimization,
`kinematic_relax` for internal-coordinate minimization over `phi`, `psi`,
`omega`, `chi`, and 6-DOF multi-chain rigid-body jumps, or `PoseStack` with
`relax_batch` to score and minimize a batch of poses in parallel:

```python
import jax.numpy as jnp
from mufold.tmol import KinematicMoveMap, PoseStack, kinematic_relax, relax, relax_batch

cart = relax(system)
tors = kinematic_relax(
    system,
    move_map=KinematicMoveMap(backbone=True, sidechain=True, omega=False, jumps=True),
)

# Homogeneous stack (same topology, B conformations) or PoseStack.from_systems([s1, s2])
stack = PoseStack.from_coordinates(system, jnp.stack([system.coordinates, cart.coordinates]))
energies, grads = stack.value_and_grad()
batched = relax_batch(stack)
```

For arbitrary scalar JAX objectives over a fixed coordinate layout, call
`minimize(objective, coordinates, options=...)`.

### Restraints and disulfides

Compose differentiable coordinate, distance, dihedral, and full-atom disulfide
(`dslf_fa13`) terms in a `RestraintSet` and pass it via `restraints=` to
`relax`, `relax_batch`, `kinematic_relax`, or `fast_relax`:

```python
from mufold.tmol import (
    CoordinateRestraint,
    DihedralRestraint,
    DistanceRestraint,
    DisulfideScore,
    RestraintSet,
    relax,
)

restraints = RestraintSet((
    CoordinateRestraint.ca(system, weight=1.0, tolerance=0.5),
    DistanceRestraint.from_pairs([(0, 10)], target=4.0, weight=2.0, upper_only=True),
    DihedralRestraint.from_quads([(0, 1, 2, 3)], target=-1.05, weight=1.0),
    DisulfideScore.from_system(system, cutoff=2.8),  # auto-detects CYS SG-SG pairs
))
restrained = relax(system, restraints=restraints)
```

`CoordinateRestraint` also provides `.backbone(...)`, `.heavy(...)`, and
`.from_mask(...)`; `DisulfideScore.from_system` also accepts explicit `pairs=`
as 0-based residue-index pairs.

In `fast_relax`, restraints act on minimization and on accepting a repeat, not on
rotamer packing; use `packable=` to hold side chains.

`prepare` rejects an explicit SG-SG bond. Without one, the pair is scored as two
free cysteines, so `fa_ljrep` outweighs `dslf_fa13` and minimization pulls the
sulfurs apart; freeze both residues with `movable=` to keep a disulfide.

### Hardware backends and parameter tables

Fused residue-block kernels dispatch automatically with zero native build step:

- **NVIDIA CUDA**: native `@triton.jit` + `jax_triton` forward/backward and
  rotamer-pair kernels for scoring and packing (`MUFOLD_TMOL_TRITON=0` to
  disable). Minimization runs in pure JAX on the GPU.
- **Apple Silicon**: embedded Metal Shading Language (MSL) kernels via MLX for
  scoring, packing, and minimization, with `relax_batch` running as one MLX
  stage, when `mufold[mlx]` is installed (`MUFOLD_TMOL_METAL=0` or
  `MUFOLD_TMOL_MLX_STAGE=0` to disable).
- **Pure JAX fallback**: set `MUFOLD_TMOL_KERNELS=0` or pass
  `execution_device="cpu"` to `relax`, `kinematic_relax`, or `fast_relax`.

Exported scoring, completion, statistical, and packing tables stream on demand
from the shared weights root (`MUFOLD_WEIGHTS`, cached in `~/.cache/tensorferry`).
See [NOTICE](NOTICE) and [LICENSE](LICENSE) for upstream provenance and
licensing.
