# E03 Four-node co-rotational Mindlin–Reissner shell

`shell4` is a homogeneous linear elastic quadrilateral shell with nodal degrees of freedom `[ux, uy, uz, rx, ry, rz]`. The element removes the rigid translation and the finite rigid rotation in its current local frame, then computes the membrane, bending and transverse shear deformation, keeping VFIFE's separation of motion. Its formulation decides one thing only, the 24×24 local stiffness (and the resultants read from it): the co-rotational frame, the solvers and the three backends are the same for both.

## Input

```yaml
materials:
  steel: {type: linear_elastic, E: 2.0e11, nu: 0.3, rho: 7850}
sections:
  plate:
    type: shell
    material: steel
    thickness: 0.01
    # formulation: mitc4          # the default; `selective` is the older element
    shear_correction: 0.8333333333333333
    drilling_factor: 1.0
    warpage_tolerance: 0.05
```

### `formulation: mitc4` (the default)

- Bending: 2×2 integration.
- Transverse shear: MITC4 (Dvorkin and Bathe 1984). The covariant shear strains are sampled at the four edge midpoints and interpolated linearly across the element, so there is no zero-energy shear mode and no hourglass term. `hourglass_coeff` is refused.
- Membrane: 2×2 integration enhanced by Simo and Rifai's four assumed-strain modes (EAS), condensed inside the element. The enhanced strains are turned to Cartesian by the centroid's Jacobian and integrate to zero, so the constant-strain patch test holds.
- Drilling: Hughes and Brezzi's penalty on the nodal normal rotation minus the in-plane continuum spin, at the centroid, with 1/1000 of the fully integrated penalty added so that the rotations about the normal have no zero-energy pattern. `drilling_factor` scales it (G·t times the factor).
- A warped face: the element is flat, on the mean plane of its four corners; each corner drives the point of the plane below it as a rigid arm (Taylor's correction). A flat face is unaffected.

What it gives (`tests/test_mitc4.py`, the assembled linear stiffness):

| Problem | `mitc4` | `selective` |
|---|---|---|
| MacNeal–Harder patch, membrane / bending | exact / exact | exact / 73% error |
| Strip in pure bending, aspect ratio 1 / 5 / 10 | 1.000 / 1.000 / 1.000 | 0.960 / 0.828 / 0.706 |
| Clamped plate a/t = 1000, 16×16, regular / interior nodes moved ±0.2 h | 1.001 / 0.997 | 0.979 / 0.523 |
| MacNeal–Harder cantilever, in plane: rectangles / parallelograms / trapezoids | 0.991 / 0.594 / 0.050 | 0.076 / 0.028 / 0.023 |
| MacNeal–Harder cantilever, out of plane: rectangles / trapezoids / parallelograms | 0.980 / 0.963 / 0.977 | 0.846 / 0.223 / 0.617 |
| Scordelis–Lo roof, quarter, 4 / 8 / 16 | 1.045 / 1.005 / 0.997 | 0.910 / 0.956 / 0.978 |
| Pinched cylinder with diaphragms, eighth, 8 / 16 / 32 | 0.754 / 0.932 / 0.989 | 0.719 / 0.913 / 0.974 |
| Pinched hemisphere (18° hole), quarter, 8 / 16 / 32 | 0.988 / 0.990 / 0.994 | 0.655 / 0.941 / 0.972 |
| Twisted beam (warped faces), load across / along the root's plane | 1.001 / 0.997 | 0.312 / 0.218 |

An in-plane trapezoid stiffens every four-node membrane element, MITC4 included; Abaqus' S4 manual says the same. Mesh a plate in bending in its plane with rectangles or parallelograms.

### `formulation: selective` (the older element, experimental)

- Membrane and bending: 2×2 integration;
- transverse shear: selective one-point integration;
- the zero-energy shear modes are controlled by a full-minus-reduced energy scaled by `t²/A` (`hourglass_coeff`, default 0.1);
- the drilling penalty is fully integrated.

Its hourglass term makes bending too stiff, and refining the mesh does not remove it; distorted quadrilaterals lock in thin plates and fail the bending patch test (the table above). It is kept so that the cases written for it give what they gave; preflight says `SHELL_EXPERIMENTAL` on a model that writes it. The triangle `shell3` locks in shear: do not use it.

### Both

- A reference surface warped beyond `warpage_tolerance` of the element's in-plane size is refused: refine or rebuild the mesh.
- The resultants and the top and bottom stresses are written in axes that do not depend on the order of an element's nodes: x is global X projected on the element's plane (global Y where the plate is within about 6° of facing X), y is the normal crossed with x.

Nodal forces and moments, uniform pressure, tractions, self-weight, added nodal masses, base excitation, dynamic, relaxation and Newton statics (`mode: static`, also on `shell_line`), and checkpoints are supported. The only material is `linear_elastic`.

## Backends

`solver.backend` is `numpy | numba | warp`:

- `numpy`: all elements in one batch (einsum), the readable reference;
- `numba`: a serial fused kernel per element, about 2500 iterations/s on a 256-element roof (numpy about 900). On two cores `prange` was 20 times slower than serial -- each element is a few microseconds of work, less than the thread scheduling -- so it is serial;
- `warp`: the whole staged relaxation stays on the device. The six-dof state is treated as a (2·nodes, 3) array, so the solid backend's nodal integrator, boundary conditions and reduction kernels are reused unchanged; each iteration returns six scalars to the host (kinetic energy, the four norms of the convergence test, the number of faces refused for warpage). `precision: mixed` stores the 24×24 local stiffness in fp32 with all geometry in fp64; `fp64` is for checking. Only displacement constraints and loads under `mode: relaxation` are taken; base motion, velocity and acceleration constraints and `mode: dynamic` go through `numba`.

A node's local rotation is its orientation relative to the face frame, log(R·T_n·R₀ᵀ), with the orientation updated by a spin multiplication each step. The three are pinned to each other (`tests/test_shell_at_scale.py`): numba and warp-fp64 internal forces agree with numpy within 1e-9, warp-mixed within 1e-6; the staged relaxation on the device converges at the same iteration as on the host, with the same curve. `shell3` stays on the per-element reference loop.

Case 17 (the hinged cylindrical roof of Sze, Liu & Lo 2004, 256 elements, displacement control through the whole snap-through) is the first benchmark that needs this speed. With MITC4 the limit load is 0.7390 P_max against 0.7420 in the paper and the load minimum 0.1703 against 0.1729, the whole path within 1.5%; the selective element gave 0.7485 and 0.1910 (10% stiff there).

## Output and ParaView

XDMF uses the `Quadrilateral` topology. Nodal output: `displacement`, `rotation`, reactions and reaction moments; element output: membrane forces, moments, shear forces, top and bottom `Tensor6` stresses and top and bottom von Mises. The engineering Voigt order is `[xx, yy, zz, xy, yz, xz]`.

Open `results/case_10_clamped_square_shell.xdmf` for the history (`_last.xdmf` for old ParaView versions). Show the displacement with `Warp By Vector`; the top and bottom stresses are components in the shell's local axes, not in global directions.

## Shells with beams

`shell_line` reads the Quad4 shells and the Physical Curves named by `members` from one Gmsh file. They share all six nodal degrees of freedom, with no interpolation or penalty coupling. Boundary Line2 elements no member group names are not built as beams. The mixed path takes equivalent nodal loads on beams, bars and connectors; a beam's distributed `line_load` is not yet taken there and must be converted to nodal loads first.

## What is verified

The tests cover the membrane and bending patches, finite rigid motion, exactly six rigid zero-energy modes, distorted quadrilaterals, the balance of surface loads, thin-plate locking, 4×4 and 8×8 mesh convergence, the free vibration of a simply supported square plate and shell-beam shared assembly. Case 10's centre deflection is within 2.73% of the classical solution for a clamped square plate. The qualification level is `verified`; it is not a laminated, nonlinear, buckling-eigenvalue or contact shell.
