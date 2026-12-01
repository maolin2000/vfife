"""Plates in a frame model.

The frame solver (`MixedStructuralSolver`) holds beams, bars and connectors
as member families (core/families). In a model with shells beside them (a
deck slab on a grillage, the plates of a steel box, a wall in a frame) the
plates are a fourth family of the frame solver, on its nodes: the model is
the frame model, with everything it has (analysis steps, jacking, creep,
composite sections, ...), and its plates add their force, stiffness and
mass.

    element: {type: mixed_line, plates: [{region, thickness, material?,
              formulation, shear_correction, drilling_factor,
              hourglass_coeff, warpage_tolerance}, ...]}

The element is `elements/shell` (MITC4 by default, `selective` kept), frozen
into its 24x24 local stiffness and its resultant operator at the reference,
co-rotational in its current face frame: the arithmetic of the shell solver's
batched path and of its numba kernel, over the plates' own numbering (a plate
is not a line member: it has four nodes and a 24x24 block, so it does not
take a place in the members' numbering, and the members' arrays are those of
a model without plates).
"""
from __future__ import annotations

import numpy as np

from ..base.dof import SparseAssembler, TRANSLATION, repeated_rotation
from ..base.rotations import log_map
from ..elements import shell

#: the keys a plate group takes, with the internal schema's defaults (io/schema.ElementSpec)
DEFAULTS = {"formulation": "mitc4", "shear_correction": 5.0 / 6.0, "drilling_factor": 1.0,
            "hourglass_coeff": 0.1, "warpage_tolerance": 0.05, "offset": 0.0,
            "rotary_inertia": "scaled"}
KEYS = {"region", "thickness", "material"} | set(DEFAULTS)


def specs_of(problem):
    """The plate groups of a problem's element, or []."""
    return list(problem.case.element.plates or [])


class PlateMembers:
    """The plates (`shell4` cells) of a frame model: one family over every
    quad of the mesh, each owned by exactly one plate group."""

    #: the compiled kernel's arrays, gathered at its first call
    _nb = None
    #: counts the changes of which plates stand (a tangent's picks are kept for one)
    version = 0

    def __init__(self, s, specs, model_material):
        from ..materials.factory import create_material
        mesh = s.mesh
        conn = np.asarray(mesh.cell_blocks.get("shell4", np.zeros((0, 4), np.int64)), dtype=np.int64)
        n = len(conn)
        if not n:
            raise ValueError("element.plates names plate groups, but the mesh has no quadrilaterals (Quad4)")
        owner = np.full(n, -1, dtype=int)
        for g, spec in enumerate(specs):
            bad = sorted(set(spec) - KEYS)
            if bad:
                raise ValueError(f"plate group {spec.get('region')!r}: unknown key(s) {', '.join(bad)}")
            region = spec["region"]
            ids = (mesh.element_regions.get(region) or {}).get("shell4") if region != "all" else np.arange(n)
            if ids is None:
                # a region of nodes (a box): every quad whose corners are all in it
                inside = np.zeros(mesh.n_nodes, bool); inside[s.region_nodes(region)] = True
                ids = np.flatnonzero(inside[conn].all(axis=1))
            ids = np.asarray(ids, dtype=np.int64)
            if not len(ids):
                raise ValueError(f"plate group {region!r} contains no quadrilaterals")
            twice = ids[owner[ids] >= 0]
            if len(twice):
                raise ValueError(f"quadrilaterals {twice[:8].tolist()} belong to two plate groups "
                                 f"({specs[owner[twice[0]]]['region']!r} and {region!r})")
            owner[ids] = g
        if (owner < 0).any():
            missing = np.flatnonzero(owner < 0)
            raise ValueError(f"{len(missing)} quadrilaterals belong to no plate group; first ids: "
                             f"{missing[:8].tolist()}")
        made = {}
        mats = []
        for spec in specs:
            props = spec.get("material")
            if props is None:
                m = model_material
            else:
                key = repr(sorted(dict(props).items()))
                m = made.get(key) or made.setdefault(key, create_material(dict(props)))
            if m.name != "linear_elastic":
                raise ValueError(f"plate group {spec['region']!r} names material {m.name!r}; a plate is "
                                 "linear_elastic")
            mats.append(m)
        self.specs, self.owner, self.conn = specs, owner, conn
        self.n = n
        self.dofs = np.array([s.dofs.element_dofs(c) for c in conn], dtype=np.int64).reshape(n, 24)
        data = []
        for e in range(n):
            spec = dict(DEFAULTS, **specs[owner[e]]); m = mats[owner[e]]
            data.append(shell.precompute(mesh.nodes[conn[e]], m.E, m.nu, spec["thickness"],
                                         spec["shear_correction"], spec["drilling_factor"],
                                         spec["hourglass_coeff"], spec["warpage_tolerance"],
                                         formulation=spec["formulation"], offset=spec["offset"]))
        self.data = data
        self.frame0 = np.ascontiguousarray([d.frame for d in data], dtype=float)
        self.local0 = np.ascontiguousarray([d.local_nodes for d in data], dtype=float)
        self.keep_z = np.array([dict(DEFAULTS, **specs[g])["formulation"] == "mitc4" for g in owner])
        if self.keep_z.any():
            self.local0[self.keep_z, :, 2] = np.array([data[e].offplane for e in np.flatnonzero(self.keep_z)])
        self.K = np.ascontiguousarray([d.stiffness for d in data], dtype=float)
        self.Bres = np.ascontiguousarray([d.resultant for d in data], dtype=float)
        self.area = np.array([d.area for d in data])
        self.thickness = np.array([float(specs[g]["thickness"]) for g in owner])
        self.rho = np.array([float(getattr(mats[g], "rho", 0.0)) for g in owner])
        #: each plate's mid-surface off its nodes along its normal (its
        #: mass is there, `carried`)
        self.offset = np.array([float(dict(DEFAULTS, **specs[g])["offset"]) for g in owner])
        #: whose rotations' step inertia is scaled (`rotary_inertia`)
        self.scaled = np.array([dict(DEFAULTS, **specs[g])["rotary_inertia"] == "scaled" for g in owner])
        self.warp = np.array([float(dict(DEFAULTS, **specs[g])["warpage_tolerance"]) * 4 for g in owner])
        # the kernel takes one warpage tolerance and one keep_z: the plates by both
        self.subsets = []
        for kz in (False, True):
            for w in np.unique(self.warp):
                ids = np.flatnonzero((self.keep_z == kz) & (self.warp == w))
                if len(ids):
                    self.subsets.append((np.ascontiguousarray(ids, dtype=np.int64), bool(kz), float(w)))
        self.result = np.zeros((n, 8))
        #: the plates standing now, and the local deformation each was born with
        self.built = np.ones(n, bool)
        self.birth = np.zeros((n, 24))

    # ------------------------------------------------------------------ #
    def reference_blocks(self):
        """(dofs, T^T k T) of each plate at the reference: its block of K."""
        for e, d in enumerate(self.data):
            T = repeated_rotation(d.frame, 8)
            yield self.dofs[e], T.T @ d.stiffness @ T

    def mass(self, nn, physical=False):
        """(nn, 6) lumped: rho t A / 4 on each corner's translations; on its
        rotations rho t^3 A / 48 (the true inertia, `physical`) or, for the
        explicit step of a plate whose `rotary_inertia` is scaled, the
        corner's mass times A / 12, so that a thin plate's rotations do not
        set the step (1.4e-7 s on case 40's 20 mm deck otherwise).
        The motion and the modes take the true one (`true_rotary` floors it
        where that step needs more)."""
        m = np.zeros((nn, 6))
        mt = self.rho * self.thickness * self.area / 4
        mr = self.rho * self.thickness ** 3 * self.area / 48
        if not physical:
            mr = np.where(self.scaled, np.maximum(mr, mt * self.area / 12), mr)
        np.add.at(m, (self.conn, slice(0, 3)), np.repeat(mt[:, None], 4, axis=1)[:, :, None])
        np.add.at(m, (self.conn, slice(3, 6)), np.repeat(mr[:, None], 4, axis=1)[:, :, None])
        return m

    def carried(self):
        """{node: (m e, m (|e|^2 I - e e^T))} of the standing plates set off
        their nodes: each corner's quarter of the mass at its point of
        the mid-surface, offset along the plate's normal at the reference --
        the first and second moments `CarriedMass` turns with the node."""
        out = {}
        mt = self.rho * self.thickness * self.area / 4
        for e in np.flatnonzero(self.built & (self.offset != 0.0) & (mt > 0.0)):
            c = self.offset[e] * np.asarray(self.data[e].frame[2], float)
            P = mt[e] * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
            for n in self.conn[e]:
                s0, P0 = out.get(int(n), (0.0, 0.0))
                out[int(n)] = (s0 + mt[e] * c, P0 + P)
        return out

    # ------------------------------------------------------------------ #
    def _frames(self, s, ids):
        """(R, current local coordinates, q) of plates `ids` -- `shell.frame`
        over an element axis, as the shell solver's `_current_frames`."""
        q = s.q[self.dofs[ids]].reshape(-1, 4, 6)
        x = s.mesh.nodes[self.conn[ids]] + q[:, :, :3]
        c = x.mean(axis=1)
        ex = (x[:, 1] - x[:, 0]) + (x[:, 2] - x[:, 3])
        normal = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
        nx = np.linalg.norm(ex, axis=1); nn = np.linalg.norm(normal, axis=1)
        if np.any(nx <= 1e-14) or np.any(nn <= 1e-14):
            raise ValueError("a plate (shell4) has a degenerate midsurface")
        ex = ex / nx[:, None]; ez = normal / nn[:, None]
        ey = np.cross(ez, ex); ey /= np.linalg.norm(ey, axis=1)[:, None]
        R = np.stack((ex, ey, ez), axis=1)
        local = np.einsum("eij,enj->eni", R, x - c[:, None, :])
        span = np.maximum(np.maximum(np.ptp(local[:, :, 0], axis=1), np.ptp(local[:, :, 1], axis=1)), 1e-30)
        if np.any(np.ptp(local[:, :, 2], axis=1) > self.warp[ids] * span):
            raise ValueError("a plate's (shell4) reference face is too warped; refine the surface mesh")
        local[~self.keep_z[ids], :, 2] = 0.0
        return R, local, q

    def raw_local(self, s, ids):
        """(len(ids), 24) the local deformation of plates `ids` now, against
        their reference (no birth offset): what a plate born now is born with."""
        ids = np.asarray(ids, dtype=np.int64)
        R, local, q = self._frames(s, ids)
        Tn = s.orient[self.conn[ids]]
        rel = np.einsum("eij,enjk,elk->enil", R, Tn, self.frame0[ids])
        lq = np.zeros((len(ids), 4, 6))
        lq[:, :, :3] = local - self.local0[ids]
        lq[:, :, 3:] = log_map(rel)
        return R, lq.reshape(len(ids), 24)

    def forces(self, s, out):
        """Add the standing plates' internal force to `out` (ndof,); their
        centroid resultants [N; M; Q] in each plate's own frame are
        `self.result` (zero for a plate not standing)."""
        if getattr(s, "backend", "numpy") == "numba":
            from ..kernels.numba_shell4 import shell4_forces
            if self._nb is None:
                self._nb = []
                for ids, kz, w in self.subsets:
                    ids = ids[self.built[ids]]
                    if len(ids):
                        self._nb.append((ids, kz, w, np.ascontiguousarray(self.conn[ids]),
                                         np.ascontiguousarray(self.frame0[ids]),
                                         np.ascontiguousarray(self.local0[ids]),
                                         np.ascontiguousarray(self.K[ids]), np.ascontiguousarray(self.Bres[ids]),
                                         np.zeros((len(ids), 8)), np.zeros(len(ids), np.int8),
                                         np.ascontiguousarray(self.birth[ids])))
                self.result[:] = 0.0
            qv = s.q.reshape(-1, 6)
            for ids, kz, w, conn, f0, l0, K, B, res, warped, off in self._nb:
                shell4_forces(s.mesh.nodes, conn, qv, s.orient, f0, l0, K, B, w, kz, out, res, warped, off)
                if warped.any():
                    if (warped == 2).any():
                        raise ValueError("a plate (shell4) has a degenerate midsurface")
                    raise ValueError("a plate's (shell4) reference face is too warped; refine the surface mesh")
                self.result[ids] = res
            return
        ids = np.flatnonzero(self.built) if not self.built.all() else np.arange(self.n)
        if not len(ids):
            return
        R, lq = self.raw_local(s, ids)
        lq = lq - self.birth[ids]
        fl = np.einsum("eij,ej->ei", self.K[ids], lq)
        contrib = np.einsum("eji,ebj->ebi", R, fl.reshape(len(ids), 8, 3)).reshape(len(ids), 24)
        np.add.at(out, self.dofs[ids], contrib)
        self.result[:] = 0.0
        self.result[ids] = np.einsum("eij,ej->ei", self.Bres[ids], lq)

    def picks(self, colour, gi):
        """The kernel's arrays for the standing plates with a corner of colour
        `gi` (the implicit solver's tangent, `MixedStructuralSolver.tangent_picks`)."""
        out = []
        c = np.ascontiguousarray
        for ids, kz, w in self.subsets:
            ids = ids[self.built[ids]]
            ids = ids[(colour[self.conn[ids]] == gi).any(axis=1)]
            if len(ids):
                out.append((ids, kz, w, c(self.conn[ids]), c(self.frame0[ids]), c(self.local0[ids]),
                            c(self.K[ids]), c(self.Bres[ids]), np.zeros((len(ids), 8)),
                            np.zeros(len(ids), np.int8), c(self.birth[ids])))
        return out

    def force_of(self, s, args, out):
        """The forces of one pick's plates added into `out`: the kernel
        `forces` runs, plate for plate the same arithmetic."""
        from ..kernels.numba_shell4 import shell4_forces
        _ids, kz, w, conn, f0, l0, K, B, res, warped, off = args
        shell4_forces(s.mesh.nodes, conn, s.q.reshape(-1, 6), s.orient, f0, l0, K, B, w, kz, out, res, warped, off)
        if warped.any():
            raise ValueError("a plate (shell4) has a degenerate midsurface" if (warped == 2).any()
                             else "a plate's (shell4) reference face is too warped; refine the surface mesh")

    def turned_blocks(self, s):
        """(dofs, block turned into the current frame, dofs, reference block)
        of each standing plate, for the relaxation mass
        (`BeamFamily._turned_delta`)."""
        ids = np.flatnonzero(self.built)
        if not len(ids):
            return
        R, _local, _q = self._frames(s, ids)
        T = np.zeros((len(ids), 24, 24))
        for blk in range(8):
            T[:, 3*blk:3*blk+3, 3*blk:3*blk+3] = R
        kg = np.einsum("eji,ejk,ekl->eil", T, self.K[ids], T)
        for i, e in enumerate(ids):
            dof, ref = self.dofs[e], self._reference_block(e)
            yield dof, kg[i], dof, ref

    def _reference_block(self, e):
        T = repeated_rotation(self.data[e].frame, 8)
        return T.T @ self.data[e].stiffness @ T

    # ------------------------------------------------------------------ #
    #  analysis steps: a plate born or removed in a step
    # ------------------------------------------------------------------ #
    def ids_of(self, s, region):
        """The plates of a region: its own quads where the mesh recorded
        them, else every quad whose corners are all in it."""
        recorded = s.mesh.element_regions.get(region)
        if recorded is not None:
            # a group of the mesh's elements: its quads, none when it holds lines only
            return np.asarray(recorded.get("shell4", np.zeros(0)), dtype=np.int64)
        if region not in s.mesh.regions:
            return np.zeros(0, np.int64)
        inside = np.zeros(s.nn, bool); inside[s.region_nodes(region)] = True
        return np.flatnonzero(inside[self.conn].all(axis=1)).astype(np.int64)

    def set_built(self, s, ids, flag):
        """Plates `ids` standing (True) or not (False): their stiffness in or
        out of the reference K, their mass on or off their nodes."""
        ids = np.asarray(ids, dtype=np.int64)
        ids = ids[self.built[ids] != flag]
        if not len(ids):
            return
        sign = 1.0 if flag else -1.0
        from ..base.dof import SparseAssembler
        a = SparseAssembler(s.ndof)
        for e in ids:
            a.add_matrix(self.dofs[e], sign * self._reference_block(e))
        s.K = (s.K + a.csr()).tocsr()
        pm = s.physical_mass.reshape(s.nn, -1)
        mt = self.rho[ids] * self.thickness[ids] * self.area[ids] / 4
        mr = self.rho[ids] * self.thickness[ids] ** 3 * self.area[ids] / 48
        for i, e in enumerate(ids):
            for n in self.conn[e]:
                pm[n, :3] = np.maximum(pm[n, :3] + sign * mt[i], 0.0)
                pm[n, 3:6] = np.maximum(pm[n, 3:6] + sign * mr[i], 0.0)
        s.physical_mass = pm.reshape(-1)
        if s.mode != "relaxation":
            s.mass = np.maximum(s.physical_mass, 1e-20)
        self.built[ids] = flag
        self._nb = None
        self.version += 1

    def born(self, s, ids):
        """Plates `ids` built now, free of stress where they stand: their
        local deformation now is their reference (as a member's birth offset,
        core/analysis_steps)."""
        ids = np.asarray(ids, dtype=np.int64)
        self.set_built(s, ids, True)
        if len(ids):
            self.birth[ids] = self.raw_local(s, ids)[1]
            self._nb = None
            self.version += 1

    def weight(self, s, ids, g, inside=None):
        """(ndof,) the weight of plates `ids` under gravity g on their nodes
        (those `inside`, when given)."""
        out = np.zeros(s.ndof)
        mt = self.rho * self.thickness * self.area / 4
        for e in np.asarray(ids, dtype=np.int64):
            for n in self.conn[e]:
                if inside is None or inside[n]:
                    s.dofs.add_nodal(out, np.array([n]), mt[e] * np.asarray(g, float), TRANSLATION)
        return out

    def checkpoint(self):
        return {"plate_built": self.built.astype(np.int8), "plate_birth": self.birth.copy()}

    def restore(self, s, ck):
        if "plate_built" not in ck:
            return
        built = np.asarray(ck["plate_built"]).astype(bool)
        # the stiffness to match; the mass comes back whole with the checkpoint's
        pm = s.physical_mass.copy()
        self.set_built(s, np.flatnonzero(built), True)
        self.set_built(s, np.flatnonzero(~built), False)
        s.physical_mass = pm
        if s.mode != "relaxation":
            s.mass = np.maximum(s.physical_mass, 1e-20)
        self.birth = np.asarray(ck["plate_birth"], float).copy()
        self._nb = None

    def surface_load(self, s, nodes, ld, only=None):
        """A pressure or traction on the plates of a region: the region's own
        quads where the mesh recorded them, else every quad whose corners are
        all in it; a quarter of each plate's share on each corner. `only`:
        the plates among `only` alone (those born this step, whose
        share an inherited load brings on over the step)."""
        rec = None
        if ld.get("region") is not None:
            rec = (s.mesh.element_regions.get(ld["region"]) or {}).get("shell4")
        if rec is not None:
            ids = np.asarray(rec, dtype=np.int64)
        else:
            inside = np.zeros(s.nn, bool); inside[np.asarray(nodes, int)] = True
            ids = np.flatnonzero(inside[self.conn].all(axis=1))
        if not len(ids):
            raise ValueError("a surface load's region contains no complete plates (Quad4)")
        ids = ids[self.built[ids]]           # a plate not standing carries no load
        if only is not None:
            ids = ids[np.isin(ids, np.asarray(only, dtype=np.int64))]
        F = np.zeros(s.ndof)
        for e in ids:
            if ld.get("pressure") is not None:
                value = -float(ld["pressure"]) * self.data[e].frame[2]
            else:
                value = np.asarray(ld["traction"], float)
            s.dofs.add_nodal(F, self.conn[e], value * self.area[e] / 4, TRANSLATION)
        return F

    def standing(self):
        """(n,) bool: the plates standing now."""
        return self.built

    def built_nodes(self):
        """The nodes the plates standing now hold."""
        return np.unique(self.conn[self.standing()])


#: the plates' fields in a result: a value per plate, in `plate_steps` (io/writer)
FIELDS = ("plate_membrane_x", "plate_membrane_y", "plate_membrane_xy", "plate_moment_x", "plate_moment_y",
          "plate_moment_xy", "plate_shear_x", "plate_shear_y", "plate_von_mises_top", "plate_von_mises_bottom",
          "plate_built")


def fields(family, s):
    """The plates' fields: the centroid resultants [N; M; Q] in axes that do
    not depend on the order of a plate's nodes (x global X projected on the
    plate, global Y where it faces X -- the shell solver's), the von
    Mises stress of the top and bottom faces, and whether it stands."""
    n = family.n
    out = {name: np.zeros(n) for name in FIELDS}
    ids = np.flatnonzero(family.built)
    out["plate_built"] = family.built.astype(float)
    if not len(ids):
        return out
    R, _l, _q = family._frames(s, ids)
    a = family.result[ids]
    ex, ey, nrm = R[:, 0], R[:, 1], R[:, 2]
    X = np.array([1.0, 0.0, 0.0]); Y = np.array([0.0, 1.0, 0.0])
    v = X[None] - (nrm @ X)[:, None] * nrm
    weak = np.linalg.norm(v, axis=1) < 0.1
    if weak.any():
        v[weak] = Y[None] - (nrm[weak] @ Y)[:, None] * nrm[weak]
    v /= np.linalg.norm(v, axis=1)[:, None]
    c = np.einsum("ei,ei->e", v, ex); s_ = np.einsum("ei,ei->e", v, ey)
    r = np.array(a, dtype=float, copy=True)
    for k in (0, 3):
        a_, b_, xy = a[:, k], a[:, k + 1], a[:, k + 2]
        r[:, k] = c * c * a_ + s_ * s_ * b_ + 2 * c * s_ * xy
        r[:, k + 1] = s_ * s_ * a_ + c * c * b_ - 2 * c * s_ * xy
        r[:, k + 2] = c * s_ * (b_ - a_) + (c * c - s_ * s_) * xy
    r[:, 6] = c * a[:, 6] + s_ * a[:, 7]
    r[:, 7] = -s_ * a[:, 6] + c * a[:, 7]
    for i, name in enumerate(FIELDS[:8]):
        out[name][ids] = r[:, i]
    t = family.thickness[ids]
    for face, sign in (("top", 1.0), ("bottom", -1.0)):
        sx = r[:, 0] / t + sign * 6 * r[:, 3] / t ** 2
        sy = r[:, 1] / t + sign * 6 * r[:, 4] / t ** 2
        sxy = r[:, 2] / t + sign * 6 * r[:, 5] / t ** 2
        out[f"plate_von_mises_{face}"][ids] = np.sqrt(sx ** 2 - sx * sy + sy ** 2 + 3 * sxy ** 2)
    return out


def assemble_reference(family, assembly: SparseAssembler):
    """The plates' reference blocks into the frame solver's K."""
    for dof, kg in family.reference_blocks():
        assembly.add_matrix(dof, kg)
