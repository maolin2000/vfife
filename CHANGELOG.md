# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the project uses
[Semantic Versioning](https://semver.org/) from 0.1.0 on, with the usual
0.x caveat that minor versions may change the case-file schema.

## [Unreleased]

## [1.27.2] - 2026-12-01

### Changed
- Comments and documentation rewritten for clarity; no change in behavior.
- The reference cases are textbook benchmarks and published laboratory tests; the tests and benchmarks are the finite element checks and the scripts the cases and verification use.
- The changelog gives a few one-sentence items per release.

## [1.27.0] - 2026-12-01

### Added
- `rotary_inertia: scaled | physical` on a shell section beside line sections sets the rotary inertia of a frame model's plates in explicit dynamics.

### Changed
- A material whose law refuses its parameters is named in the message (`materials.<name> (<type>)`, code `MATERIAL_PARAMETER`).
- The mass of a plate set off its nodes is placed on its mid-surface, as for an offset member.
- A pressure kept from an earlier step comes on over the step in which its plates are born, as their weight does.
- A dynamic run with plates takes a larger stable step; static and relaxation results are unchanged.

## [1.26.0] - 2026-11-30

### Added
- `api.read_field` returns any field of a result as NumPy arrays by node or element number, mesh tag or region, at a frame or at the end of an analysis step.
- `run_case(..., stop_after=...)` and `vfife run --stop-after` stop a run at the end of a named analysis step.
- `study(..., workers=n)` runs the cases of a study in n processes.
- A region can name nodes by the mesh file's own numbers (`node_tags`), and results record the mesh tags, the named regions and the step names.

### Changed
- The Midas converter writes each node under its Midas number, so `node_tags` are Midas node numbers.

## [1.25.0] - 2026-11-30

### Added
- Shell sections beside line sections give a frame model with plates, which takes analysis steps, offsets and the Newton static solver.
- Connectors in parallel: a `type: composite` connector section whose parts act together.
- The shell4 element uses the MITC4 formulation by default.

### Changed
- shell4 is no longer experimental, and shell resultants are written in axes that do not depend on the node order.
- A staged relaxation level that moves no support takes no load ramp.
- Cases 11, 17 and 28d are solved by the Newton static solver, and cases 10 and 17 use MITC4.

## [1.24.0] - 2026-11-29

### Added
- A Midas section set off its nodes sideways is translated and followed in the analysis.
- Sections built in stages (`type: composite` with `parts`), for example concrete-filled steel tubes filled pour by pour.
- Pressure on plates, and shells under the Newton static solver.

## [1.23.4] - 2026-11-29

### Added
- Releases are published to PyPI, and the repository has issue forms and a contributing guide.

### Changed
- `vfife view` pages are in English, and a misspelt key or region in a case file is reported with the name it probably meant.

### Fixed
- `linear_elastic` refuses a zero or negative `E`.

## [1.23.3] - 2026-11-28

### Changed
- The drivers use only public solver methods and fields; results are unchanged bit for bit.

## [1.23.2] - 2026-11-27

### Added
- CI runs on Windows and macOS and on the oldest supported dependency versions, and the README carries the Zenodo DOI.

### Changed
- Dependencies have upper bounds at their next major version.

### Fixed
- `vfife.testing.materials` works with NumPy older than 2.0.

## [1.23.1] - 2026-11-27

### Changed
- One set of documentation, in English.

## [1.23.0] - 2026-11-27

### Added
- A stabilized Newton method (pseudo-time continuation) for static steps that the plain method cannot converge.
- Midas translation of imposed support displacements and of load-case temperatures.
- A reference solution for buckling of a section set off sideways.

### Fixed
- The Midas translation reads the cement type of the CEB-FIP 2010 modulus growth.

## [1.22.0] - 2026-11-26

### Added
- Fibre-beam models creep, shrink and relax in static steps, and take connectors born in a later step.
- Rayleigh damping by region.
- The Midas translation follows creep and shrinkage.
- The Bouc-Wen hysteretic law.

### Changed
- The Newton static solver factors its tangent about ten times faster.
- One table lists which models each element takes, and `vfife.assemble` and `vfife.base` are public.

## [1.21.0] - 2026-11-26

### Added
- Master-slave rigid links (`rigid_links`) and `end_offsets` on beams.
- Composite one-dimensional materials `parallel` and `series`, and a `gap` material.
- A connector component can take a law from the material table.
- The model page (`vfife view case.yaml`) draws sections at their size.

### Changed
- Rigid links and rigid diaphragms are one constraint layer taken by every procedure.
- The Midas converter translates cable pretension as the construction-stage control says and writes sections set off their nodes as end offsets.

### Fixed
- A line-loaded fibre member can be removed in an analysis step.

## [1.20.1] - 2026-11-24

### Added
- `fy` is the yield strength in every law that has one.

### Changed
- `steel02`, `concrete01` and `concrete02` are written from their papers.

## [1.20.0] - 2026-11-23

### Added
- High-level blocks in the input format, which the Midas converter writes and which are expanded on reading.
- Results record each tendon, and `vfife view case.yaml` shows a model before it is run.

### Changed
- Converted Midas tendons are expanded by the same code as written tendons, which changes the results of such models.
- The shell-line solver rebuilds its relaxation mass at each staged level.

## [1.19.0] - 2026-11-21

### Changed
- The frame, fibre-beam and mixed solvers share one relaxation-mass refresh, which changes staged relaxation results.
- The frame solvers book the damping work of a step in the energy ledger on the step it is done.

### Fixed
- Checkpoints of the frame and fibre-beam solvers hold all the state needed to resume a staged run.

## [1.18.0] - 2026-11-17

### Changed
- A fibre member that fractures with `split: true` separates through the fractured section.

### Removed
- The environment switches `VFIFE_COMPILED_BARS` and `VFIFE_COMPILED_CONNECTORS`.

## [1.17.0] - 2026-11-15

### Fixed
- Debris after a progressive collapse no longer gains energy once it comes to rest on the ground.

## [1.16.0] - 2026-11-15

### Added
- The implicit static solver runs the concrete clock on frame models.
- Each prestressed or jacked bar relaxes on its own clock.
- `vfife.codes` gives design-code formulas as curves the solver reads.

### Fixed
- The Midas translation of tendon arms and of tendons jacked at both ends.

## [1.15.0] - 2026-11-14

### Changed
- The implicit static solver's tangent costs an eighth of the member evaluations.
- In the Midas translation a stub is a joint and a rigid link's arm is rigid whatever its length, which changes the results of translated models.

### Added
- More of a Midas model is translated.

## [1.14.0] - 2026-11-13

### Fixed
- A support added under a node that has already moved holds the node where it stands.
- A new member's end at a clamped support is born unrotated.
- The Midas conversion's node map for a node that is in no element.

## [1.13.0] - 2026-11-12

### Added
- A Midas Civil model (`.mct`) is converted into a case with its construction stages as analysis steps.
- A cable can be jacked to a force (`jack`) in the step that builds it.
- A connector can be born in a later analysis step.

### Fixed
- A step that activates a group of lines takes that group's members only.

## [1.12.1] - 2026-11-11

### Added
- Fibre fracture with contact between members runs in the compiled step.

### Fixed
- A dynamic run in which a member breaks no longer depends on where its output frames fall.

## [1.12.0] - 2026-11-11

### Changed
- Contact between members runs in the compiled step.

## [1.11.0] - 2026-11-11

### Added
- Contact between line members, each a capsule about its axis.

## [1.10.0] - 2026-11-10

### Added
- A nonlinear viscous damper and a friction pendulum bearing as connector laws.

### Changed
- Embedded reinforcement in solids is compiled.

### Fixed
- A stale numba cache could run old kernel code after an update.

## [1.9.0] - 2026-11-10

### Changed
- The staged relaxation of frame models is compiled.

### Fixed
- A relaxation with rigid diaphragms converges.

## [1.8.0] - 2026-11-10

### Added
- A fibre model with creep or shrinkage may change in analysis steps, each segment on its own concrete clock.

## [1.7.0] - 2026-11-07

This release also contains the changes planned for 1.6, which was not released separately.

### Added
- The implicit static solver takes rigid diaphragms and member failure, and can fall back to relaxation.
- The cracking shear law in the fused fibre kernel.

### Changed
- The compiled step takes prescribed motions, plastic hinges, breaking, moving loads and vehicles.

## [1.5.0] - 2026-11-06

### Added
- Lateral-torsional and torsional buckling in `vfife buckling`.

### Changed
- Six shipped static cases use the implicit solver.

## [1.4.1] - 2026-11-06

### Fixed
- `vfife modal` and `vfife spectrum` on a model far from the origin.

## [1.4.0] - 2026-11-06

### Added
- The compiled step takes fibre beams, connectors and bearings.

## [1.3.0] - 2026-11-06

### Added
- The compiled whole step for frame models.
- Displacement control in the arc-length method.

## [1.2.1] - 2026-11-06

### Fixed
- The package imports on Python 3.10 and 3.11.

## [1.2.0] - 2026-11-05

### Added
- `vfife new <template>` writes a case from a bridge template.
- Box and T girders defined by their drawing's dimensions.
- Analysis steps.

### Changed
- Soil springs on piles.

## [1.1.0] - 2026-11-05

### Added
- A `line_load` that carries its mass, and a line mesh written in the case.
- `vfife summary` and `vfife buckling`.

### Changed
- The default `output.fields` follow the model.

## [1.0.0] - 2026-11-04

### Added
- The first stable release, identical to 1.0.0rc1; case format 1, result format 3, checkpoint format 1 and Python API version 1 are frozen for 1.x.

## [1.0.0rc1] - 2026-10-13

### Added
- Response-spectrum analysis, multiple-support excitation, added mass and vehicles with mass.
- Cracked shear for fibre sections, the implicit static solver and the arc-length method.
- Threads for the frame and fibre kernels.
- Case format 1, result format 3 and Python API version 1.

### Changed
- Shells are experimental and not covered by 1.0.
- `steel02` follows the Menegotto-Pinto law with isotropic hardening.

### Fixed
- Material parameters, section keys and monitor points are checked, and conflicting parameter names are refused.
- A restart refuses a changed model, and Ctrl-C or SIGTERM stops a run at a step boundary.

## Before 1.0

Versions 0.1.0 (2026-09-11) to 0.5.0 (2026-09-27) built the explicit
co-rotational core driven by YAML case files: continuum, truss, beam, fibre
beam, connector and shell elements; steel, concrete and bond material laws;
dynamic relaxation and explicit dynamics with NumPy, Numba and Warp/CUDA
backends; member and fibre fracture; mesh input from Gmsh; HDF5 results with
checkpoints; and the `vfife` command-line interface and Python API.
