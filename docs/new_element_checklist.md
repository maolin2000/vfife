# Adding an element to the frame model: the checklist

The plates (`vfife/core/plates.py`) are the template: an
element that is not a two-node line member joins the frame solver
(`MixedStructuralSolver`) as a **family** of its own over its own numbering,
and the drivers -- Newton, the analysis steps, the writer -- reach it through
the few calls listed here. Nothing below asks a driver to know what the
element is.

## 1. The element itself (`vfife/elements/`)

* A function that freezes everything the element needs into arrays at the
  reference: the local stiffness, the resultant (or stress-recovery)
  operator, the reference frame and local coordinates. MITC4 is
  `shell.precompute`: a 24x24 `stiffness`, an 8x24 `resultant`.
* Its verification first, before any solver sees it: patch tests, the
  benchmark set of its kind (`tests/test_mitc4.py`, `docs/shell4.md`).
* A compiled kernel only once the NumPy batch is the readable reference and
  the kernel is pinned to it (`kernels/numba_shell4.shell4_forces`: one
  element at a time, assembled straight into the force vector, a birth
  offset subtracted from the local deformation).

## 2. The family (`vfife/core/<family>.py`)

| call | what it does | used by |
|---|---|---|
| constructor | gathers the cells of its mesh block, each owned by exactly one group; the groups' materials; the precomputed arrays | `_assemble_reference` |
| `reference_blocks()` / `assemble_reference` | its blocks of the reference K | relaxation mass, explicit step, Rayleigh beta |
| `mass(nn)` | lumped (nn, 6) | `_setup_mass_and_time` (gravity is mass times g) |
| `forces(s, out)` | the internal force of the cells standing, numpy and numba | `_member_forces` |
| `turned_blocks(s)` | each standing cell's block turned into its current frame | `refresh_fictitious_mass` |
| `surface_load(s, nodes, ld)` | the loads that act on its cells | `step_data` via `_surface_load` |
| `ids_of(s, region)` | its cells of a region (a recorded group, else the node rule; a group of lines holds none) | `analysis_steps.plan` |
| `set_built(s, ids, flag)`, `born(s, ids)` | out of / into K and the mass; born with its local deformation as its reference | `analysis_steps` install, `begin_step`, removal |
| `weight(s, ids, g, inside)` | the weight of some cells | a removal's force, a newborn's weight ramp |
| `built_nodes()`, `standing()` | which nodes and cells stand | dormant nodes, debris |
| `checkpoint()` / `restore(s, ck)` | its state, fixed shapes | a restart |
| `picks(colour, g)` / `force_of(s, args, out)` | the cells with a node of colour g, and their force alone | Newton's tangent from the members (`tangent_picks`) |
| `version` | counts the changes of what stands | the tangent's cache |
| fields | its output, one value per cell | `_nodal_fields`, `_output_fields` |

## 3. The places that are not the family's

* **Input**: the section type it lowers from (`io/model.py`), the internal
  key on `element` (`io/schema.ElementSpec`), and the mesh block the reader
  keeps (`io/gmsh.read`, `line_regions`).
* **Preflight**: its cells' own mesh checks; orphan nodes and rigid-body
  modes over every block (`preflight._solid_blocks`).
* **The compiled step**: refused by name until it is in it
  (`core/capabilities.py`, `compiled_step.refusal`).
* **Buckling and other analyses** that build their own matrices: refused by
  name, not silently partial (`buckling._family`).
* **Results**: a group of its own (`plates/`, `plate_steps/`,
  `<result>_plates.xdmf`) written by `io/writer`, read by `verification`
  (`source: field`), `post/view` (a part group of its own).
* **Converters**: `io/midas_case/convert.py` (`plates: shell`).

## 4. The tests every family has (`tests/test_plates.py`)

* lowering: the input form gives the internal one;
* the old path's answer, if there was one (shell_line: 1e-15);
* numpy and numba to 1e-10;
* its weight and its surface loads, closed form;
* several groups, each its own properties;
* born and removed in steps (stress-free birth, weight over the step, the
  removed cell's force, weight and loads handed on);
* a restart through a birth and a removal, to the bit;
* Newton's tangent from the members and the family, against the whole
  force's, at every tangent of a staged run (1e-10);
* every refusal it adds.
