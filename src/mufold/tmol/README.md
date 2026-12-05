# Tmol protein scoring and FastRelax

A torch-free JAX port of canonical-protein Tmol 0.2.0 scoring, rotamer packing,
and Cartesian FastRelax. Runtime execution uses JAX, NumPy, and SciPy, without
a custom C/C++ extension or native build step.
`prepare(..., score_function="beta2016")` enables these
twenty active score terms:

| Term | Meaning | Default weight |
| --- | --- | --- |
| `fa_ljatr` | Lennard–Jones attraction | 1.0 |
| `fa_ljrep` | Lennard–Jones repulsion | 0.55 |
| `fa_lk` | Isotropic Lazaridis–Karplus solvation | 1.0 |
| `fa_elec` | Electrostatics with distance-dependent dielectric | 1.0 |
| `hbond` | Directional donor–hydrogen–acceptor interactions | 1.0 |
| `cart_lengths` | Harmonic covalent bond lengths | 0.5 |
| `cart_angles` | Harmonic covalent bond angles | 0.5 |
| `cart_torsions` | Sinusoidal proper torsions | 0.5 |
| `cart_impropers` | Sinusoidal improper/planarity restraints | 0.5 |
| `cart_hxltorsions` | Sinusoidal hydroxyl torsions | 1.0 |
| `lk_ball_iso` | Directed polar-atom solvation | -0.38 |
| `lk_ball` | Virtual-water occlusion | 0.92 |
| `lk_bridge` | Solvation-weighted water bridges | -0.33 |
| `lk_bridge_uncpl` | Uncoupled water bridges | -0.33 |
| `omega` | Peptide torsion preference | 0.48 |
| `rama` | Backbone/pre-proline statistics | 1.0 |
| `dunbrack_rot` | Rotamer probability | 0.76 |
| `dunbrack_rotdev` | Rotamer chi deviation | 0.69 |
| `dunbrack_semirot` | Semi-rotameric chi statistics | 0.78 |
| `ref` | Amino-acid reference energies | 1.0 |

The remaining native beta2016 terms (`disulfide`, `metal_coordination`,
`gen_torsions`, `na_torsion`, and `na_torsion_well`) are verified zero on all
84 supported templates. Their chemistry is rejected during preparation.
The original ten-term `prepare(atoms)` default and `TERMS` order remain available;
the opt-in beta2016 path uses `BETA2016_TERMS` and accepts twenty weights.
Scores are Tmol score
units; an interface interaction score is not a binding free energy or affinity.

The reference source is pinned in [`scripts/vendor.txt`](../../../scripts/vendor.txt).
The runtime loads exported nonbonded, hydrogen-bond, Cartesian bonded,
atom-construction, statistical, and packing tables without Tmol or torch.
The eight published scoring assets live under
`tmol/33fd3e9eed8b497638d8a7bf32955dcde0c181fd/` in the shared
[weights root](../weights.py), defaulting to `https://mufold.revanta.bio/v1/weights/`.
The loader uses the [pinned upstream revision](_parameters.py); generated tables
are excluded from Git and the wheel. Load the repository's environment for
authenticated S3 access, or set `MUFOLD_WEIGHTS=weights` to use locally exported
tables. `TENSORFERRY_CACHE=1` retains downloaded bytes for subsequent offline use.
The six metadata databases use `.json.zst`. Zstandard and NPZ readers validate
their archive integrity.
TensorFerry decodes the large statistical and rotamer NPZ tables into NumPy
arrays without changing their dtypes. JSON holds the structured residue
metadata. The small LKBall water geometry constants are inlined in
[`lkball.py`](lkball.py) with their pinned upstream provenance.
The database contains 84 resolved protein templates: the canonical
amino acids, both neutral histidine tautomers, and their terminal variants. See
[NOTICE](NOTICE) and [LICENSE](LICENSE) for provenance and licensing.

## Complete protein structures

`prepare` accepts an in-memory Biotite `AtomArray` with **every template atom,
including hydrogens and terminal atoms**, at finite coordinates. Atom identities
select the residue/protonation variant. The optional `tmol_residue_type`
annotation selects a template explicitly and must be uniform within a residue.
Atom names follow the exported Tmol templates; aliases are not expanded.

```python
import jax
from mufold.tmol import prepare

# atoms is a complete all-atom protein AtomArray, with explicit hydrogens.
system = prepare(atoms)
score = jax.jit(lambda x: system.scorer(x))
energy = score(system.coordinates)
terms = system.scorer.terms(system.coordinates)  # Unweighted named terms.

value_and_grad = jax.jit(jax.value_and_grad(lambda x: system.scorer(x)))
energy, gradient = value_and_grad(system.coordinates)
# gradient has one [dx, dy, dz] row per input atom, in score units / angstrom.
```

Capturing the immutable scorer lets the compiler specialize its physical
parameters and masks. Recreate these callables after changing the scorer.
For dynamically supplied scorer parameters, use
`jax.jit(lambda scorer, xyz: scorer(xyz))` instead. The model's non-array
metadata is already registered as static pytree data.

`prepare` returns a `ScoreFunction` combining all ten terms. `values` and
`weights` follow exported `TERMS` order, and `terms` returns unweighted named
contributions. An optional `weights` argument to `prepare` accepts ten finite
values in that order. The individual evaluators remain accessible as
`system.scorer.nonbonded`, `system.scorer.hbond`, and `system.scorer.cartbonded`.
The five Cartesian terms follow `hbond` in the table's order. Callers supplying
the previous five-element weight vector must append the five desired bonded
weights; appending zeros preserves the previous scoring objective.

Preparation preserves input atom order and coordinates and leaves the source
array unchanged. Standard intra-residue bonds come from the selected template;
an explicit bond list supplies peptide connectivity independently of input order.
Without one, compatible consecutive residues within a chain receive peptide
bonds; numbering gaps require explicit bonds. Supplied bonds must agree with
the selected templates. Chain boundaries and terminal atom sets
must be consistent. Missing atoms, duplicate identities, ambiguous templates,
unfulfilled connections, disulfides, other crosslinks, and nonprotein components
raise before scoring. No atoms are silently dropped or protonation states guessed.

Typical folding/generation outputs contain only heavy atoms. Use the native
completion stage below before scoring them.

## Hydrogen and oxygen completion

`complete_atoms` adds missing hydrogens and backbone `O`/`OXT` atoms using the
pinned Tmol construction frames. All side-chain heavy atoms must already be
present. Observed atoms, including existing hydrogens, keep their coordinates
exactly. This stage uses fixed internal-coordinate placement. Follow it with
`relax(..., movable=completed.atoms.element == "H")` to optimize hydrogen
positions while holding heavy atoms fixed. Missing side-chain reconstruction,
pH-dependent protonation assignment, ligands, and disulfides remain outside this API.

```python
import equinox as eqx
from mufold.tmol import complete_atoms, prepare

# heavy_atoms is an all-side-chain-heavy-atom protein AtomArray.
# Select an explicit tautomer if it contains unprotonated histidines.
completed = complete_atoms(heavy_atoms)
system = prepare(completed.atoms)

# Differentiate all ten score terms back to the original observed coordinates.
objective = eqx.filter_jit(lambda scorer, builder, x: jax.value_and_grad(lambda y: scorer(builder(y)))(x))
energy, observed_gradient = objective(system.scorer, completed.builder, jax.numpy.asarray(heavy_atoms.coord))
```

Peptide connections determine terminal variants. Explicit bonds are authoritative
and allow reordered residues and numbering gaps; without a BondList, compatible
consecutive residue IDs within a chain are connected. Chain breaks must be
represented by distinct chain labels or explicit connectivity. Ambiguous
histidines raise: supply a `tmol_residue_type` annotation or `residue_types`, a
sequence with one full template name or `None` per residue. For example,
`residue_types=[None, "HIS_D", None]` selects the middle residue's delta tautomer
in a three-residue chain; `None` requires an otherwise unambiguous template.
Other protonation states follow the exported standard protein templates.

The result contains an independent AtomArray, an `AtomCompletion` pytree in
`builder`, the original-to-complete index map `input_to_output`, a complete-array
boolean mask `added`, and the selected `residue_types`. New atoms follow existing
atoms within each residue. Existing annotations and bonds are retained; missing
template bonds are supplied. Added atoms inherit their parent's metadata, with
new names/elements/atom IDs, zero B-factors, and unit occupancy where those fields
exist. Scoring partial charges always come from the selected Tmol templates.
Use the index map when expanding external per-atom data; token/confidence arrays
are not expanded automatically.

The prepared coordinate map is JIT- and vmap-compatible and distributes gradients
on added atoms to their observed anchors. It uses the native backup frame when
an anchor is missing and preserves the reference's arbitrary perpendicular frame
and parent-only derivative for exactly collinear anchors. Coincident parent and
grandparent coordinates raise during preparation. Rebuild the plan after changing
atom identities, protonation, missing-atom masks, or connectivity.

## Cartesian relaxation

`relax` minimizes a prepared protein complex with its existing score weights,
including beta2016 when selected during preparation. It ports Tmol's single-pose
Cartesian L-BFGS/Armijo minimizer. Use `fast_relax` below to alternate packing and
minimization while ramping the repulsive weight.

```python
import numpy as np
from mufold.tmol import MinimizationOptions, complete_atoms, prepare, relax

completed = complete_atoms(heavy_atoms)  # Select ambiguous histidines explicitly.
system = prepare(completed.atoms)
result = relax(
    system,
    movable=completed.atoms.chain_id == "B",  # Keep every other chain exactly fixed.
    options=MinimizationOptions(max_iter=200),
)
refined_atoms = completed.atoms.copy()
refined_atoms.coord = np.asarray(result.coordinates)
print(result.status, result.iterations, result.energy)
```

`movable` is a boolean mask in the complete structure's atom order. Its default
allows every atom, including hydrogens, to move independently. For hydrogen-only
optimization, use `movable=completed.atoms.element == "H"`. Use the completion
index map to expand a mask defined on the original observed atoms. An all-false
mask returns unchanged coordinates with `status="no_movable_atoms"`.
Input structures, coordinates, and scorer weights are never mutated.

Results contain accepted `coordinates`, the final weighted `energy`, the
projected `gradient` (exactly zero on fixed atoms), `iterations`, `evaluations`,
`energies`, accepted `step_sizes`, and `max_gradients`. Energy/gradient histories
include the initial state. Set `record_trajectory=True` in `MinimizationOptions`
to additionally retain every accepted full coordinate array in
`coordinate_history`; otherwise that field is `None`. The evaluation count
includes all value/gradient calls, including restored accepted points.
`score_terms` contains the unweighted final terms in scorer order; generic
`minimize` objectives return `None` for this field.

Native defaults are `max_iter=200`, `history_size=128`, `lr=1`, `atol=0.01`,
`patience=5`, `rtol=None`, `gradtol=None`, and `minstep=1e-12`. Energy convergence
requires five consecutive small changes; `rtol` uses the native symmetric
relative change. `gradtol`, when enabled, can independently stop once the
maximum absolute derivative on movable coordinates is small enough. To require
gradient convergence alone, disable both energy tolerances. `None` disables a
tolerance; `fixed_iterations=True` disables convergence stopping.

The reported status is `converged`, `max_iter`, `stalled`, or `no_movable_atoms`.
Reaching the iteration limit is not reported as convergence. A failed search
gets one steepest-descent restart; a second failure reports `stalled` and retains
the last accepted coordinates. Nonfinite initial energies/gradients raise;
nonfinite trials are rejected. An unusable history is cleared; an unrepresentable
steepest-descent directional derivative raises instead of accepting NaN coordinates.

The port preserves Tmol's unit initial inverse Hessian, positive-curvature cutoff,
circular history, directional repairs, doubling of the previous step (capped at
one), one trial of a longer step, and quarter-step backtracking. As in Tmol,
compact history algebra runs on CPU in float64, scoped locally without changing
the caller's global JAX precision. The history product is cached: replacing one
circular slot updates only its row and column, instead of multiplying both full
history matrices each iteration. Private history buffers are reused between
iterations. Evaluations normally use float32; for double
precision, supply float64 coordinates under `jax.enable_x64()`.
Float32 planar-torsion rounding still limits trajectory agreement, as detailed
below; neither energy convergence nor local minimization establishes design quality.

`minimize(objective, coordinates, options=...)` exposes the same optimizer for
a deterministic scalar JAX objective. The host driver compiles score/gradient
evaluations and the history solve, but its line-search and convergence control
flow are not JIT/vmap-compatible or differentiable through optimization. Run
independent ensemble members in a loop, reusing the prepared scorer and passing
`coordinates=...` to `relax`. Each call starts a fresh optimization history.

## Rotamer packing and FastRelax

```python
import numpy as np
from mufold.tmol import FastRelaxOptions, PackingOptions, fast_relax, prepare

system = prepare(completed.atoms, score_function="beta2016")
result = fast_relax(
    system,
    movable=completed.atoms.chain_id == "B",  # Hold the target fixed.
    options=FastRelaxOptions(packing=PackingOptions(seed=42)),
)
refined_atoms = completed.atoms.copy()
refined_atoms.coord = np.asarray(result.coordinates)
```

The default protocol repeats the pinned MonomerRelax2019 ramp twice. Each stage
packs at one fraction of the original `fa_ljrep` weight, then minimizes at another:

| Stage | Packing fraction | Minimization fraction |
| --- | --- | --- |
| 1 | 0.040 | 0.051 |
| 2 | 0.265 | 0.280 |
| 3 | 0.559 | 0.581 |
| 4 | 1.000 | 1.000 |

Every minimization starts a fresh L-BFGS history and uses `MinimizationOptions`.
At each repeat's end, the protocol compares the full original score against the
best previous repeat, including the initial coordinates, and restores the best
before continuing. `FastRelaxResult` contains `coordinates`, `energy`,
`initial_energy`, all stage packing/minimization diagnostics, `repeat_energies`,
and `accepted_repeats`. Neither coordinates nor scorer weights are mutated.

`movable` has one boolean per complete atom; `packable` has one per residue in
`system.residue_types` order. Both default to all true. A fixed atom additionally
disables packing of a residue when that operation could move the atom. A
hydrogen-only movement mask therefore preserves every heavy atom exactly.
Sequence, protonation, histidine tautomer, and input atom order remain fixed.
Native repacking palettes can exchange histidine tautomers; this port deliberately
retains the explicitly prepared tautomer and validates native fixtures with the
same identity restriction.

`build_rotamers(system, coordinates=..., packable=...)` exposes the conformers.
Dunbrack sampling uses native backbone-dependent probabilities and means, 0.98
cumulative coverage, terminal defaults, buried proton grids, native proline
ring handling, and measured input mainchain geometry. Fixed ALA/GLY conformers
and the exact current coordinates are included. The current conformer is last
within each residue. `RotamerSet.atom_maps` maps template-order conformer atoms
back to the prepared coordinate array. `pack_rotamers` exposes packing alone.

`relax` and `fast_relax` accept `execution_device="auto"` (default), `"input"`,
`"cpu"`, or `"hybrid"`. The automatic policy runs Metal inputs of at most 256 atoms on CPU,
then returns coordinate, gradient, and trajectory arrays to the input device.
`result.execution_device` reports where the optimization actually ran. The
policy avoids Metal launch overhead on these small scalar-potential graphs;
it is CPU execution, not GPU acceleration. Use `execution_device="input"` to
force scoring on Metal, or `"cpu"` to select CPU for a larger system explicitly.
For larger Metal inputs, `fast_relax(..., execution_device="hybrid")` runs sparse
two-body physics on Metal and rotamer generation, residual table terms, whole-pose
scores, and minimization on CPU. Its execution diagnostics report each phase.
`fast_relax` selects this hybrid schedule automatically above 256 atoms on Metal.
`relax(..., execution_device="hybrid")` selects CPU minimization.
Set `JAX_PLATFORMS=mps,cpu` when using Metal: every policy retains the native
float64 history algebra and serial annealing on CPU. Metal cannot preserve
float64 history calculations. Larger-system Metal scoring measurements below
also favor CPU; this cutoff is a heuristic, not a measured performance crossover.

Packing evaluates native intra-residue and frozen-environment one-body energies
and sparse two-body tables directly. A full score at the current state supplies
the constant background. Absolute local energy origins are retained
because the native Metropolis normalization depends on them. It reuses the
existing nonbonded, hydrogen-bond, bonded, backbone, and LKBall
kernels, prunes distant residue pairs using bounds covering every candidate, and
fuses candidate construction with batched scoring. Weight-independent scorers
are cached across stages and repeated calls; candidate coordinates and pair
tables are rebuilt after backbone movement. `PackingOptions.score_batch_size`
defaults to 256, with a smaller adaptive bound on expanded pair work.
Large-system candidate kernels use shared
parameterized graphs, padded local topology, and fixed batches; changing rotamer
counts within the padded input capacity do not create another physics executable.
The lightweight sparse-vector assembly can specialize on the chunk count.
Above 256 atoms, a stage-level table builder groups compatible residue pairs,
interleaves their candidate windows, and assembles the requested one-/two-body
energies from device-resident batches. A launch scores up to 16 pair windows
of up to 32 candidates, subject to the expanded-work bound and a total candidate
count no greater than `score_batch_size`. Large physical
parameter tables and prepared topology are shared across the pair models.
Candidate coordinates are packed once during host layout preparation; energy
tables are fetched together after all scoring launches for that stage. The
small-system path retains its direct candidate scorers.
For canonical rotamers with retained backbone coordinates, the builder factors
each pair into coupled side-chain terms, dependent rows/columns, and the current
pair energy. This preserves absolute energy origins. Virtual waters and radial
parameters are prepared once; shared sparse contact batches reuse the existing
JAX potentials. Bounded NumPy/SciPy contact jobs run on four host threads.
Pair contact indices use guarded 0.125-angstrom shells, with up to eight
references per compatible layout and a 768-MiB array budget per builder. Reuse
requires the sum of both residues' maximum displacements to fit inside the skin,
with a rounding margin; common translation cancels in this check. Larger pairs
stream directly, and the cache rebuilds after invalidating motion or chemistry
changes. Every energy is recomputed with current coordinates and weights.
Matching layouts consume immutable cached indices directly; other layouts rebase
their point and table offsets before scoring.
Packing and minimization skip the identically zero LK solvation calculation
for hydrogen-containing pairs
while retaining Lennard–Jones and electrostatics. Contact diagnostics count
conservative candidates, including shell points beyond the physical cutoff.
CPU minimization uses 0.5-angstrom neighbor shells refreshed from accepted
line-search origins. Trials outside the shell issue fresh spatial queries,
without replacing the accepted-state reference. Shape buckets grow as needed;
they reset per minimization so earlier requests cannot change reduction shapes.
Neighbors are never truncated. Nonfinite trials retain the complete scoring
path. When all atoms are movable, the gradient kernel uses their coordinates
directly. Device minimization retains a guarded 4-angstrom shell with complete
scoring after invalidating motion. Final unweighted `score_terms`
are reused for the next weight ramp; repeat acceptance still checks a complete
full-weight score.
Frozen-environment bounds retain
chemical connections. Local scorers gather candidate atoms without copying the
whole structure, construct only the virtual waters used by their pairs, and
evaluate water bridges only between polar atoms. `PackingOptions.max_pair_entries`
defaults to 2,000,000 and raises before allocating larger pair tables. Each stage
retains the same native candidate coverage and annealing schedule.

The annealer follows the native CPU cooling/Metropolis rules: 20 outer rounds,
five proposals per candidate rotamer per round, cooling from 100 toward 0.3,
and a shuffled final quench. Float64 incremental energies are recomputed after
1,001 accepted moves and at each quench, following upstream's drift correction.
It uses an explicit reproducible JAX random stream;
its seed does not reproduce Torch's random draws. The actual whole-structure
score is checked before accepting the packed coordinates. This first path
targets individual small proteins. Native CUDA batch annealing, design,
coordinate restraints, kinematic relaxation, crosslinks, and nonprotein
chemistry remain outside the API. Packing and the host protocol are not
JIT/vmap-compatible or differentiable through their discrete decisions.

## Anisotropic solvation and statistical energies

LKBall reuses the directed isotropic LK potential and the atom-completion frame
builder. Donor hydrogens and acceptor bases define virtual waters; derivatives
flow through those anchors. Compact heavy-atom pairs avoid evaluating unused
water combinations, and the occlusion fraction has an analytic JVP. LKBall preserves its own physical count-pair
rules, including 1–5 weighting and unweighted bridge overlap.
For systems of at most 256 atoms, nonbonded, hydrogen-bond, and LKBall evaluators
use compact eligible-pair arrays to eliminate tile-loop overhead. Larger systems
compact current spatial neighbors into fixed-capacity buffers before evaluating
the potentials. Buffer overflow takes the exact tiled path; no pair is silently
dropped. Tests compare values and coordinate derivatives against native fixtures,
including dense overflow, changing coordinates, and forward-mode derivatives.

Backbone and Dunbrack terms use the native periodic cubic B-spline coefficient
tables, with one shared interpolator for scoring and sampling. The backbone term
selects pre-proline tables by the connected next residue. Dunbrack retains native
chi classification, periodic deviations, and semi-rotameric lookup. Reference
energies are constant with respect to coordinates. Interface scoring retains
backbone terms owned by a residue/next-residue pair crossing the boundary;
one-body Dunbrack and reference energies contribute zero.

Native signed-acos float32 rounding can choose different discrete rotamer wells
at ideal chi angles of 0 or ±120 degrees. Unlike smooth torsional rounding, this
can produce a large energy jump. Tests compare all ideal structures in native
and JAX float64 and compare float32 on perturbed structures. For precise analysis
near those boundaries, evaluate float64 coordinates under `jax.enable_x64()`.
The port preserves the native classification rules rather than smoothing the
discrete wells. Matching individual components does not imply identical
stochastic packing choices or long relaxation trajectories.

## Interface scores and batching

Select explicit, disjoint atom masks on the same complete complex:

```python
interface = system.scorer.interface(atoms.chain_id == "A", atoms.chain_id != "A")
interface_energy = score(interface, system.coordinates)
interface_terms = interface.terms(system.coordinates)
```

Nonbonded and hydrogen-bond interactions count each selected cross-region pair
once. Bonded scoring retains subgraphs contained within the selected union and
spanning both regions. Separate chains have zero bonded interface contribution;
a peptide connection crossing the boundary retains its geometry terms.
It retains the complete bond
graph and coordinates; it does not create separated or relaxed reference states.
The original scorer is unchanged. Multiple chains can belong to either region.

For an ensemble with identical atom order, chemistry, protonation, and topology,
reuse the scorer with `jax.vmap(lambda x: score(system.scorer, x))(coordinates)`.
Changing residue identity, connectivity, or atom layout requires preparation
again. Energies and coordinate gradients are ordinary JAX operations and can be
used in compiled objectives. Amino-acid identity itself is discrete.

`Nonbonded(atom_types, charges, paths, elec_paths)` is the lower-level constructor
for already prepared numeric inputs. Atom-type indices address the exported
table; bond distances are symmetric integer matrices clipped to 5. Electrostatic
distances use the reference's charge-group representative atoms, not necessarily
the physical atom's own bond distance. `weights` accepts four finite values in
`("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")` order. Its API remains four-term;
the combined `ScoreFunction` and package-level `TERMS` additionally include
`hbond` and the five Cartesian bonded terms.

The evaluator retains eligible pair lists for local and small-system scores.
Larger scores use spatial compaction with potential buffers proportional to atom
count. `prepare` also builds a 4-angstrom Verlet shell: each evaluation checks
the maximum atom displacement and current cutoff before reusing that candidate
set. If the shell is no longer conservative, it searches the full eligible list.
An overflowing buffer uses upper-triangular tiles (`tile_size=32` by default),
reduced immediately. The bond-distance matrices and eligible-pair topology still
require quadratic storage. Padding is masked before norms and divisions,
retaining finite derivatives for inactive pairs. The lower-level `Nonbonded`
constructor accepts optional `coordinates=` to enable guarded shell reuse.

## Directional hydrogen bonds

`HBond` reproduces the reference's acceptor–hydrogen distance polynomial,
donor angle, acceptor-base angle, sp2 torsional preference, sp3 soft maximum,
ring acceptor midpoint, donor/acceptor weights, and smooth energy truncation.
Autodiff includes donor heavy atoms and both acceptor bases. Preparation selects
bases in the reference's bond traversal order and preserves their indices through
input reordering. Supported templates have local bases; broader chemistry that
needs bases in neighboring residues is not covered yet.

Tmol evaluates degree-10 power polynomials in double precision. The offline
export also converts those exact polynomials to a Chebyshev basis, retaining
their degree and original coefficients. Stable float32 evaluation then avoids
power-basis cancellation without changing JAX's global precision settings.
Directed rounding of interval limits preserves the reference's double-precision
boundary comparisons for float32 coordinates.

Hydrogen bonds exclude count-pair separations below five bonds, with an important
v0.2.0 compatibility quirk: inter-residue exclusions use donor/acceptor list
ordinals within the reference's 32-atom tiles as bond-distance lookup indices.
Intra-residue exclusions use actual atom indices. The port preserves this
behavior, independently of its own evaluation tile size; a named regression
test covers an excluded Lys–Asp pair whose physical distance exceeds four bonds.
The lower-level `HBond` constructor accepts the already resolved
`[n_donors,n_acceptors]` count-pair matrix, donor rows `[H,D,type]`, and acceptor
rows `[A,B,B0,type,hybridization]`. `prepare` builds these inputs automatically.

## Cartesian bonded geometry

`CartBonded.values` returns the five unweighted Cartesian terms. Lengths and
angles use `0.5 * K * (x - x0)**2`; all three torsion categories use the native
three-frequency sum `sum(k[n] * (cos((n+1)*torsion - phi[n]) + 1))`.
Parameters come from the pinned Tmol database. These are separate from the
flat-bottom UFF restraints used by other models in this repository.

The offline export resolves intra-residue subgraphs with Tmol's own parameter
lookup. Preparation resolves peptide-spanning paths in both native orientations,
including unique/wildcard atom-name precedence, connection-centered impropers,
and native multiplicity. Missing native parameter rows remain unscored, matching
the reference. All 84 supported templates retain their terminal variants.
Topology preparation runs on the host; coordinate evaluation gathers only the
resolved local subgraphs, with linear work/storage in the number of subgraphs.
Bonded scoring reuses the existing Tmol distance and angle primitives.

The torsion primitive preserves Tmol's signed-acos value and analytic coordinate
derivative, including `-pi` for exactly planar trans geometry. This avoids
autodiff through acos's endpoint singularity. Truly undefined dihedrals retain
native singular derivatives; this port does not invent a restoring direction
for coincident atoms or collinear planes. Disabled interface subgraphs use
finite dummy geometry before evaluation so they cannot contaminate gradients.

Float32 acos is sensitive to rounding near planar torsions: one ULP in a plane
normal's cosine can shift the angle by about 0.0005 radians. Native/JAX forces
therefore have a larger absolute discrepancy on ideal planar proper torsions.
The validation below isolates that case and also checks native float64 scoring
with JAX x64 enabled locally. Normal operation remains float32.

## Reference validation

Following [`HOWTO.md`](../../../HOWTO.md), torch is confined to a separate reference
environment. Captures use the unmodified Tmol score function and autograd,
restricted to the named terms. Reference fixtures are ignored local captures,
following the repository convention.
Tests skip missing captures with the command needed to regenerate them; numerical
tests that need no captures still run. Once captured, parity tests require
neither Tmol nor the reference environment:

```bash
JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest \
  uv run --env-file .env --no-sync pytest -q src/mufold/tmol/tests
```

The charged `AKD:SG` and aromatic `FH:CPT` fixtures contain 68 and 82 atoms,
including hydrogens and termini, with four interchain separations each. Tests
compare every term, every atom's per-term coordinate derivative, and interface
scores/derivatives against the reference block-pair scorer. They also compare
protein typing, partial charges, and both count-pair matrices, verify parameter
hashes and nonzero fixtures, exercise tile padding, and run load/scoring in a
fresh interpreter while torch is installed to check that it is never imported.

Measured maximum absolute deviations in float32 on CPU:

| Quantity | `fa_ljatr` | `fa_ljrep` | `fa_lk` | `fa_elec` |
| --- | --- | --- | --- | --- |
| Whole-pose term | 1.91e-6 | 4.88e-4 | 4.77e-7 | 8.83e-6 |
| Coordinate derivative | 1.50e-7 | 3.67e-4 | 6.56e-7 | 1.03e-5 |

The charged fixture has strong steric clashes: its unweighted repulsive energy
is about 3555, so its largest absolute error is approximately 1.4e-7 relative.
Whole-pose checks use `atol=2e-4, rtol=2e-5`; the absolute and relative allowances
combine. Interface deviations are at most 2.09e-7 on terms and 4.92e-7 on the
weighted gradient; those checks use `atol=rtol=2e-5`. These cases establish a
numerical baseline, not coverage of every protein or experimental design quality.

Four additional hydrogen-bond fixtures (`K:D`, `K:S`, `K:H`, and `AKD:SG`) each
contain 23 orientations and distances. They cover sp2, sp3, ring, and backbone
interactions, zero interactions beyond the cutoff, full and interface scores,
all five terms together, weighted gradients, and native base-atom indices.
Polynomial tests additionally compare values and derivatives against the original
double-precision power coefficients across every parameter pair, including
endpoints and their adjacent float32 values. They exercise 35,784 polynomial inputs.

Across these 92 frames, hydrogen-bond term errors are at most 1.73e-6 and
coordinate derivative errors are at most 1.51e-5, for both full and interface
scoring. The corresponding tolerances are `atol=rtol=2e-5` for energies and
`atol=rtol=3e-5` for derivatives. The combined fixtures have unweighted steric
repulsion as high as 11,413; their per-term energies use `atol=2e-4, rtol=2e-5`,
and summed coordinate gradients use `atol=1e-3, rtol=2e-5` to allow cancellation
between large repulsive forces. These allowances do not relax the isolated
hydrogen-bond checks.

Completion fixtures cover all 84 protein templates (708 observed atoms completed
to 1490), partially protonated inputs, missing `O`/`OXT` requiring backup frames,
and exactly collinear anchors. Across ten frames, the largest coordinate error
is 3.06e-5 angstrom and the largest reverse-mode coordinate derivative error is
1.67e-6. Placement checks use `atol=2e-5, rtol=2e-6`; the maximum occurs in the
spatially separated catalog, where coordinates reach hundreds of angstroms.
Derivative checks use `atol=rtol=2e-5`. End-to-end completion followed by five-term
scoring matches native energies to 1.10e-3 and gradients on observed atoms to
3.06e-4, with `atol=2e-4, rtol=2e-5` for scores and
`atol=1e-3, rtol=3e-5` for these clashing structures' gradients.

Cartesian bonded fixtures add three frames each of the full 84-template catalog
(1490 atoms), a connected `AKP` peptide split across interface regions (49 atoms),
and an `ASTYPX[HIS_D]G:KD` complex (134 atoms). They cover distorted bonds/angles,
proper/improper/hydroxyl torsions, termini, proline connections, all ten terms
together, input reordering, and completion followed by native ten-term scoring.

Maximum absolute float32 deviations across these bonded fixtures:

| Quantity | Lengths | Angles | Proper torsions | Impropers | Hydroxyl torsions |
| --- | --- | --- | --- | --- | --- |
| Energy | 3.06e-5 | 4.89e-4 | 1.23e-4 | 3.06e-5 | 3.82e-6 |
| Coordinate derivative | 1.13e-4 | 1.68e-4 | 4.85e-2 | 4.96e-5 | 3.62e-3 |

The large proper/hydroxyl derivative deviations occur near planar torsions.
Tests identify atoms in torsions within 0.01 radians of either plane, allowing
`atol=5e-2` for proper and `5e-3` for hydroxyl derivatives only there. Other
torsional derivatives use `atol=1e-3`; lengths, angles, and impropers use
`atol=3e-4`, all with `rtol=3e-5`. Away from those planes, the measured proper
derivative error is at most 5.07e-4. Native float64 captures of the catalog and
connected peptide agree with JAX to 2.73e-12 in energy and 5.88e-7 in coordinate
derivatives, confirming the geometry formulas independently of float32 endpoint
rounding. This precision limitation also applies during relaxation.
For the mixed complex, completion followed by all ten weighted terms matches
native energies to 9.77e-4 and gradients on observed heavy atoms to 1.86e-2.
Those checks use `atol=2e-3, rtol=2e-5` for energies and
`atol=4e-2, rtol=3e-5` for derivatives, including the same planar sensitivity.

Minimization fixtures capture native compact directions (including circular and
empty history slots), line-search state transitions, a quadratic trajectory
through history wraparound, and three 12-iteration protein trajectories.
The protein cases are all-atom `AKP`, hydrogen-only `AST`, and `K:D` with its
first chain fixed. All accepted step sizes match the native runs.
These checks use `atol=4e-4, rtol=2e-5` for coordinates and
`atol=3e-3, rtol=2e-5` for energies. Fixed atoms remain bitwise unchanged.
Native and JAX hydrogen-only convergence runs both stop after 37 iterations,
reducing energy from 17.2162 to about 7.644. Their endpoint coordinates and energy
histories agree within `atol=3e-3, rtol=2e-5`.
Changing pair reduction order shifts pointwise energies by about 2e-6, but that
roundoff accumulates along the 37-step trajectory. A separate comparison at
identical native coordinates retains `atol=5e-4, rtol=2e-5` for energy.
Longer trajectories can choose different steps as float32 score/force differences
accumulate, so this is a measured comparison rather than a bitwise trajectory guarantee.
Additional checks cover convergence patience, exact iteration counts, nonfinite
trials, failed-search recovery, all-fixed inputs, scorer reuse, and torch-free execution.

Regenerate tables and fixtures with the following commands, in order. Parameter
exports go to `weights/tmol/33fd3e9eed8b497638d8a7bf32955dcde0c181fd/`; native
captures go to the ignored `tests/fixtures/` directory. Set
`MUFOLD_WEIGHTS=weights` when testing or running the port with these local exports.

```bash
zsh scripts/tmol/reference_env.sh
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_hbond_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_completion_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_cartbonded_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_minimization_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_statistical_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_lkball_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_packing_reference.py
TMOL_MPS_OFFLOAD=0 uv run --env-file .env --no-sync \
  .venv-tmol-reference/bin/python scripts/tmol/capture_fast_relax_reference.py
```

The new fixtures compare LKBall scores/coordinate derivatives on all 84 templates,
including nonzero water bridges; backbone and Dunbrack scores/derivatives in
float32 and float64; and statistical interfaces crossing intact peptide bonds.
Native rotamer counts and coordinates are captured after perturbing the input
backbone. Every template agrees in count, including expanded hydroxyl grids;
coordinates agree within 0.0002 angstrom. Exhaustive small assignment tests
reconstruct the whole beta2016 score from the interaction graph.

The FastRelax fixture records two native four-stage repeats for a 40-atom `ASV`
peptide, including every packing input/output and minimization endpoint. Tests
compare the full score at every captured endpoint and replay early/final native
minimization stages from identical packed coordinates. Separate complete JAX runs
test the schedule, immutable inputs, fixed atoms, and best-repeat retention.
The five chemistry-specific beta2016 terms omitted here are checked zero using
the native full score on the entire template catalog. A fresh interpreter checks
completion, beta2016 scoring, conformer generation, and FastRelax without
importing Torch or Tmol.

## CPU and MPS performance

### Small-peptide FastRelax

Complete FastRelax on Apple M1 Max, macOS 27.2 arm64, float32, seed 88, two
four-stage repeats, and eight fixed minimization iterations per stage:

| Input | Atoms | Native CPU (s) | JAX CPU (s) | MPS input, automatic CPU execution (s) |
| --- | --- | --- | --- | --- |
| `ASV` | 40 | 0.256 | 0.161 | 0.163 |
| `AKD:SG` | 68 | 0.401 | 0.371 | 0.356 |

These are medians of seven synchronized calls for `ASV` and three for `AKD:SG`,
after one warm invocation. Imports and input preparation are excluded; the MPS
automatic path includes transferring results back to Metal. Native uses Tmol
0.2.0 / Torch 2.14.1 with one PyTorch CPU thread; JAX/jaxlib 0.12.0 uses the
default XLA CPU pool. CPU execution is 1.08–1.59 times faster than native on
these two cases. The original JAX `ASV` baseline was 2.012 seconds; tuning reduced
it by about 12.5 times without reducing the protocol's work budget.

First invocation and process memory for `ASV`:

| Backend | Median warm time (s) | First invocation (s) | Final full score | Process peak RSS (MiB) |
| --- | --- | --- | --- | --- |
| Native CPU | 0.256 | 1.528 | 1.60027 | 734 |
| JAX CPU | 0.161 | 14.872 | 1.59941 | 1446 |
| MPS input, automatic CPU execution | 0.163 | 14.652 | 1.59941 | 1350 |
| Forced Metal scoring | 2.008 | 13.681 | 1.59916–1.59960 | 1865 |

The first JAX invocation includes compilation and sampler loading; cold execution
and peak RSS remain higher than native. RSS includes imports, tables, compiled
executables, and the full protocol. Initial `ASV` energy is 99.6506. CPU runs are
deterministic within each backend's own random stream; the streams differ.
The `AKD:SG` final scores are -0.14451 native and -0.15918 JAX.

Forced Metal scoring is still slower on these small systems. Its three samples
take 1.972–2.080 seconds, with small float32 trajectory differences between
seeded runs. The pinned native runtime has CPU/CUDA implementations and cannot
construct an MPS pose. The automatic Metal-input timings above are CPU execution,
not GPU acceleration. CUDA throughput remains unmeasured.

Apple M1 Max, float32, identical fixture coordinates and four weighted terms;
median of five batches of 20 calls. Tmol uses one PyTorch CPU thread; JAX uses
its default XLA CPU pool. Imports and structure preparation are excluded, and
each JAX result is synchronized. Warm timings in milliseconds:

| Atoms | Tmol score | JAX score | Tmol value + gradient | JAX value + gradient |
| --- | --- | --- | --- | --- |
| 68 | 0.091 | 0.085 | 0.155 | 0.142 |
| 82 | 0.098 | 0.088 | 0.161 | 0.173 |

JAX's first score takes 182–206 ms including compilation; its first value/gradient
call takes 287–335 ms. The 82-atom nonbonded gradient remains slightly slower
than native. These timings capture immutable physical parameters in compiled
callables, matching the native rendered scorer.

With all ten terms enabled, using the second frame of each hydrogen-bond
fixture (a nonzero hydrogen bond), the same CPU methodology gives:

| Fixture | Atoms | Tmol score | JAX score | Tmol value + gradient | JAX value + gradient |
| --- | --- | --- | --- | --- | --- |
| sp2 | 40 | 0.139 | 0.059 | 0.214 | 0.150 |
| sp3 | 39 | 0.136 | 0.071 | 0.209 | 0.142 |
| ring | 45 | 0.147 | 0.070 | 0.227 | 0.141 |
| peptide | 68 | 0.211 | 0.142 | 0.300 | 0.233 |

JAX's first calls take 449–569 ms for scores and 940–1123 ms for values and
gradients, including compilation. These constructed geometries also contain
steric clashes; this measures numerical evaluation, not relaxed protein quality.

For the five Cartesian bonded terms alone, on the second (distorted) frame of
the 134-atom mixed complex:

| Atoms | Tmol score | JAX score | Tmol value + gradient | JAX value + gradient |
| --- | --- | --- | --- | --- |
| 134 | 0.100 | 0.077 | 0.169 | 0.073 |

JAX's first calls take 244 ms for scores and 351 ms for values and gradients,
including compilation. The local bonded evaluator is faster on this case.
Larger-system GPU performance remains unmeasured.

Cartesian minimization, using the three captured 12-iteration protocols with
all ten terms, reuses prepared scorers in both backends. Median warm times are
from five batches of three complete minimizations, with trajectory recording off:

| Case | Atoms / movable | Tmol minimization (ms) | JAX minimization (ms) |
| --- | --- | --- | --- |
| Peptide | 49 / 49 | 8.36 | 6.99 |
| Hydrogens only | 38 / 19 | 7.48 | 7.69 |
| Fixed target | 40 / 15 | 7.63 | 6.93 |

JAX first calls take 1480–1753 ms including compilation. The reference reuses
its Cartesian scorer and optimizer storage; JAX reuses compiled evaluations
and history solves while starting a fresh history each call. These timings
include the optimizer's host control flow and synchronization and exclude input
typing. The hydrogen-only case is within about 3% of native; the other two are
faster. These are CPU executions; forced Metal minimization remains slower on
these small systems.

Completion alone, on the same CPU with the same warm timing methodology:

| Observed → complete atoms | Tmol placement | JAX placement | Tmol value + VJP | JAX value + VJP |
| --- | --- | --- | --- | --- |
| 708 → 1490 | 0.517 | 0.203 | 0.923 | 0.494 |
| 56 → 87 | 0.239 | 0.081 | 0.355 | 0.129 |
| 27 → 68 | 0.242 | 0.064 | 0.390 | 0.133 |

Here a VJP differentiates a fixed weighted sum of completed coordinates back to
the observed atoms. The reference uses the unmodified `build_missing_leaf_atoms`
wrapper with cached template annotations; JAX uses preselected construction
frames in a compiled `AtomCompletion`. Structure preparation and imports are
excluded. JAX first calls take 64–117 ms for placement and 244–293 ms for the
weighted value and VJP, including compilation.
