"""What the frame solver and the fibre-beam solver share.

`BeamSolver` (beam2, beam2_timoshenko, and through it the shell, mixed and
coupled solvers) and `FiberBeamSolver` (beam2_fiber) share the parts kept
here, so that a fix reaches both; the parts the two do differently stay in
each solver.

What a host class provides: `nn`, `mesh`, `p`, `dofs`, `q`, `mode`, `length`,
`R0`, `orient`, `K`, `ndof`, `total_time`, `dt`, `plan`, `staging`, `_turned_k`
(the relaxation mass's blocks), and the class attributes below.
"""
from __future__ import annotations

import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Dict

import numpy as np

from . import added_mass
from . import damping
from . import member_geometry
from . import amplitude as amp
from . import ground as ground_motion
from . import monitors as monitor_records
from . import resume
from .resume import resume_position, check_resumed
from . import selectors
from .diagnostics import NonFiniteFailure, StopAnalysis, first_nonfinite
from .diagnostics import finish as finish_diagnostics
from .diagnostics import start as start_diagnostics, ConvergenceFailure, worst_residual
from ..base.dof import DofLayout, ROTATION, TRANSLATION, SparseAssembler, repeated_rotation
from .orientation import OrientedPoints
from ..base.rotations import beam_frames_from_triads


def level_ramp(ramp, prescribed, progress, start):
    """The iterations a level of a staged relaxation blends its prescribed
    displacements in over, when no `stage_ramp_iterations` is written:
    the default `ramp` where some displacement's target at this level differs
    from where the level finds it, one where none moves.

    The ramp is what keeps a support that jumps from re-exciting a slender
    frame's stiffest local modes, and a level may not declare itself converged
    inside it. A level that moves no support has nothing to blend, so it
    does not wait out a fifth of its budget (8000 to 40 000 iterations) at a
    residual long under its tolerance. A support holding its node where it
    found it (`_hold_in_place`) moves nothing."""
    for i, (dofs, value, a, motion) in enumerate(prescribed):
        if motion != "displacement" or a is amp.IN_PLACE:
            continue
        target = np.asarray(value, float) * a(progress)
        here = np.asarray(start[i], float) if start is not None and i < len(start) else 0.0
        if np.any(np.abs(target - here) > 1e-14 * np.maximum(1.0, np.abs(target))):
            return ramp
    return 1


class BeamFamily(OrientedPoints):
    #: state set where it is first needed: class defaults, read directly
    _ages_step = None
    _closing = False
    _creep_who = None

    #: the element type the solver's messages name
    ELEMENT_NAME = "beam2"
    #: the monitor kinds the solver records; None: it does not check them here
    MONITOR_KINDS = None
    #: massless members carried rigidly by one particle (the frame solvers'
    #: `_make_appendage`); none until one is made
    _appendages = ()
    #: particles that are no body, held where they stopped: {node: q (6,)}
    #: (`_park_bodiless`)
    _parked = None
    #: whether `step_data` holds the parked particles where they stopped:
    #: the fibre solver's way (the frame solvers carry theirs)
    HOLD_PARKED = False
    #: the graph the splits move bonds on, and the failure table (none
    #: until the solver builds them)
    bonds = None
    breaking = None
    #: mass gravity does not weigh (a stability floor, `added_mass`)
    weightless_mass = None
    #: the fibre solver's element dof table (`_restore_split`)
    _edofs = None
    #: what the dynamic loop's failure message calls the integration
    DYNAMIC_WHAT = "beam dynamic integration"
    #: the convergence measures' floors, the largest force and displacement
    #: the analysis has had (`_convergence_measures`), and the load scales
    #: that join the force scale: a thermal field's restraint force, the
    #: tendons' force (the fibre solver's)
    force_scale = 0.0
    motion_scale = 0.0
    _thermal_scale = 0.0
    _tendon_force_scale = 0.0
    #: What each line solver writes for itself, and why: a frame member is
    #: one elastic block, a fibre member a section integrated fibre by fibre
    #: (with connectors among its members). The parts the two did the same
    #: way are here once (`_line_mesh` ... `_ends_less_member_loads`); the
    #: boundary test holds the methods both solvers define to this table,
    #: so a new one is either shared or added here with its reason.
    MEMBER_HOOKS = {
        "__init__": "the setup order: a fibre model lays out its sections before its reference stiffness",
        "_assemble_reference": "elastic blocks; the sections' tangents and the connectors' springs",
        "_turned_k": "a connector keeps its reference rows",
        "element_mass_share": "one density and section; each fibre at its own density",
        "_setup_mass_and_time": "the step: the frame's Gershgorin bound, then the damping's cut; the fibre "
                                "solver's bound with the damping in it and the connector dashpots' floor",
        "applied_force": "imposed member deformations (temperature, creep, jacks, stacked load groups); "
                  "imposed fibre strains",
        "_member_forces": "k d; the sections' resultants",
        "_nodal_fields": "the fibre stresses, the connectors' and the fracture fields",
        "_thermal_load": "a deformation on the member; a strain on its fibres",
        "_setup_time_dependence": "creep and shrinkage of the member; of each concrete fibre",
        "record_time_station": "the member's elastic deformation; each fibre's elastic strain",
        "hold_time_strain": "the creep held as a member deformation; as a fibre strain",
        "time_dependent": "what makes each solver's model age",
        "_setup_breaking": "a capacity from the section's properties; the fibres' own strength",
        "_check_failure": "the capacity ratio; the fibres' fracture",
        "_deactivate": "a zero stiffness; the kernel's mask",
        "_reserve_split_particles": "where a broken member can split",
        "apply_pending_splits": "a frame member splits at its capacity; a fibre member where it fractured",
        "compiled_pending": "the work each kernel leaves for the end of a step",
        "reading": "the state a probe puts back: the frame's; the fibres' too",
        "summary": "what each solver reports",
    }

    @property
    def u(self):
        return self.dofs.field(self.q, TRANSLATION)

    # ------------------------------------------------------------------ #
    #  Regions and monitors
    # ------------------------------------------------------------------ #

    def region_nodes(self, name):
        try:
            return self.mesh.regions[name]
        except KeyError:
            raise ValueError(f"unknown region {name!r}. Available: "
                             + ", ".join(sorted(self.mesh.regions))) from None

    def _setup_regions(self):
        self.amplitudes = amp.build(self.p.case.amplitudes)
        predefined = dict(self.mesh.regions)
        predefined.setdefault("all", np.arange(self.nn, dtype=np.int64))
        predefined.setdefault("surface", np.arange(self.nn, dtype=np.int64))
        self.mesh.regions = selectors.resolve_all(self.mesh.nodes,
                                                  self.p.get("regions") or {}, predefined,
                                                  tags=getattr(self.mesh, "node_tags", None))
        self.steps = self.p.get("steps") or [{"name": "step1"}]
        self.monitors = {name: monitor_records.from_spec(spec)
                         for name, spec in self.p.get("output", {}).get("monitors", {}).items()}
        if self.MONITOR_KINDS is not None:
            for name, mon in self.monitors.items():
                if mon.kind not in self.MONITOR_KINDS:
                    raise ValueError(f"monitor {name!r}: {self.ELEMENT_NAME} records "
                                     + ", ".join(self.MONITOR_KINDS[:-1]) + f" and {self.MONITOR_KINDS[-1]} "
                                     f"monitors, not {mon.kind!r}")
        # the members an element monitor reads, on the connectivity as read:
        # a member that later splits stays in its monitor
        self.monitor_members = {}
        if any(m.kind == "element" for m in self.monitors.values()):
            from . import member_actions
            e0 = np.asarray(self.mesh.elements[:, :2], dtype=np.int64).copy()
            self.monitor_members = {name: member_actions.region_members(self.mesh, m.regions, e0)
                                     for name, m in self.monitors.items() if m.kind == "element"}
        # the members of `damping.regions`, resolved the same way (core/damping)
        self._damping_members = damping.members(self)

    # ------------------------------------------------------------------ #
    #  Member frames
    # ------------------------------------------------------------------ #

    @classmethod
    def local_frame(cls, xi, xj, reference):
        """(R, L): the member's local axes as rows -- x along it, y the
        orientation vector made normal to it -- and its length."""
        ex = xj - xi
        L = np.linalg.norm(ex)
        if L <= 0:
            raise ValueError(f"{cls.ELEMENT_NAME} has a zero-length member")
        ex /= L
        ref = np.asarray(reference if reference is not None else [0., 0., 1.])
        ey = ref - ex * np.dot(ref, ex)
        if np.linalg.norm(ey) < 1e-10:
            raise ValueError(f"{cls.ELEMENT_NAME} element.orientation is parallel to a member; "
                             "choose another vector")
        ey /= np.linalg.norm(ey)
        ez = np.cross(ex, ey)
        return np.vstack([ex, ey, ez]), L

    #: where each member's elastic part is (core/member_geometry):
    #: no offsets until the solver reads them
    geometry = member_geometry.NONE

    # ------------------------------------------------------------------ #
    #  Vehicles
    # ------------------------------------------------------------------ #

    def _vehicle(self, idx, ld, k):
        """One `vehicle` load: built once per step and kept."""
        from .moving_load import LoadPath, path_releases
        from .vehicle import Vehicle
        if self.mode != "dynamic":
            raise ValueError("a vehicle load needs solver.mode = dynamic: it has mass and a clock")
        spec = ld["vehicle"]
        cache = self.__dict__.setdefault("_vehicle_cache", {})
        key = (k, spec.get("name") or "vehicle")
        if key not in cache:
            selected = np.zeros(self.nn, bool); selected[idx] = True
            conn = self.elements0
            conn = self.mesh.elements if conn is None else conn
            elements = np.flatnonzero(selected[conn[:, :2]].all(axis=1))
            kinds = getattr(self, "member_kind", None)
            if kinds is not None:
                elements = np.array([e for e in elements if kinds[e] in self.BEAM_TYPES], int)
            path = LoadPath(SimpleNamespace(nodes=self.mesh.nodes, elements=conn), elements, "vehicle",
                            geometry=self.geometry)
            cache[key] = Vehicle(spec, path, self, self.dofs, self.mesh, self.length, self.R0,
                                 self.total_time, self.dt)
            # its events on the run's clock
            cache[key].clock_offset = k * float(self.total_time)
            # a member's end releases condense the load it takes;
            # None where no path member has any -- every fibre member
            cache[key].releases = path_releases(self, path.elements)
        veh = cache[key]
        # the step's data is rebuilt when a member splits: the vehicle keeps
        # its state and takes the members' current particles, not the ones
        # the fragment has left
        veh.dofs = self.dofs; veh._prepared = False
        self.__dict__.setdefault("_vehicles", {})[veh.name] = veh
        return veh

    # ------------------------------------------------------------------ #
    #  Output
    # ------------------------------------------------------------------ #

    def frame_time(self, k, progress):
        """The time a quasi-static frame is recorded at: k + progress (the
        load factor) -- or, in a run whose steps include dynamic ones,
        the clock, which a quasi-static step does not move."""
        if self.plan is not None and self.staging.time_axis == "time":
            return float(self.staging.clock)
        return k + progress

    # ------------------------------------------------------------------ #
    #  Convergence measures, probes, and the dynamic loop's step end
    # ------------------------------------------------------------------ #

    @contextmanager
    def _reading(self):
        """A force evaluation that is not the step's own -- the frame's
        reactions and actions, a convergence measure: path-dependent member
        state (plastic hinges, the fibres, the shear laws) is read, not
        advanced; nor does it latch a fracture, remove a member or write the
        contact's allowances (member_contact). `record_frame`
        accumulated hinge rotation at every output frame, so the answer
        depended on `output.every`. What a solver holds
        besides `probing` is its `_probe_hold`. The frame solvers give it to
        their drivers as `reading` (`BeamSolver.reading`); the fibre solver's
        `reading` puts its fibres' states back instead, and the buckling and
        modal tangents read it in `trial_mode`."""
        was = self.probing
        undo = self._probe_hold()
        self.probing = True
        try:
            yield
        finally:
            self.probing = was
            if undo is not None:
                undo()

    def _probe_hold(self):
        """What a probe (`_reading`) holds besides `probing`, and returns what puts it
        back: nothing, for the frame solvers (their hinges read `probing`)."""
        return None

    def _norm(self, x):
        """The 2-norm the convergence measures take."""
        return np.linalg.norm(x)

    def _thermal_force_scale(self):
        """A thermal field's restraint force, ||k d_th||: the load's magnitude
        whether or not any of it survives to the answer."""
        return float(self._thermal_scale)

    def _residual_norm(self, r, free):
        """|r| over the free dofs; with multi-point constraints, of their own
        equations (`ConstraintLayer.residual_norm`)."""
        ties = self.constraint_layer()
        if not ties.empty():
            return ties.residual_norm(r, free, self._norm)
        return float(self._norm(r[free]))

    # ------------------------------------------------------------------ #
    #  multi-point constraints (core/constraints)
    # ------------------------------------------------------------------ #
    #  A diaphragm is the one multi-point constraint a building cannot be
    #  written without: the slab is not meshed, and without it the floor beams
    #  carry the in-plane stiffness of a frame instead of a plate. The OpenSees
    #  model it is compared with records the displacement of a master node per
    #  floor, which is the same statement.
    #
    #  In an explicit particle scheme the constraint is applied where it is
    #  cheapest and exact: to the ACCELERATION. The nodal forces of the floor
    #  are condensed onto the three degrees of freedom the rigid floor really
    #  has (two in-plane translations and the rotation about the normal), those
    #  three are accelerated by the floor's own mass and polar inertia, and the
    #  nodal accelerations are then read back off the rigid motion. Velocities
    #  and positions stay consistent for ever after, because they start
    #  consistent (at rest) and every increment they receive is consistent.
    #
    #  What stays FREE is what makes this a diaphragm rather than a rigid body:
    #  the out-of-plane translation and the two bending rotations. A floor may
    #  still deflect and its beams may still bend.


    def constraint_layer(self):
        """The solver's multi-point constraints (`core.constraints.
        ConstraintLayer`), made the first time they are asked for: the rigid
        floors and the rigid links of the case. `ties = None` rebuilds them."""
        if self.ties is None:
            from . import constraints
            floors = self._tie_floors()
            case = self.p.case
            # the model's links, made at the start, and each step's, made at
            # its start
            links = [lk.model_dump() for lk in case.rigid_links] + [
                dict(lk.model_dump(), born=k) for k, st in enumerate(case.steps) for lk in st.rigid_links]
            self.ties = constraints.ConstraintLayer(self, floors, links, self.region_nodes,
                                                    self._named_dofs() if links else None)
            if self.ties.links is not None:
                names = self.ties.links.names()
                self.ties.links.released_any = any(r in names for st in case.steps for r in st.release)
        return self.ties

    def _tie_floors(self):
        """The case's rigid floors as the constraint layer reads them; a floor
        whose in-plane dof a support always holds is refused here."""
        floors = []
        for spec in self.p.case.diaphragms:
            idx = np.asarray(self.region_nodes(spec.region), dtype=np.int64)
            if len(idx) < 2:
                raise ValueError(f"diaphragm region {spec.region!r} has {len(idx)} nodes")
            n = "xyz".index(str(spec.normal))
            # (a, b, n) in cyclic order, so that u_a = U_a - alpha r_b, u_b =
            # U_b + alpha r_a is a rotation of +alpha about +n, the same alpha
            # the floor's rotational dof carries (for a y normal that is
            # (z, x), not (x, z))
            a, b = (n + 1) % 3, (n + 2) % 3
            held = self.held_dofs().reshape(-1, 6)[idx][:, (a, b, 3 + n)]
            if held.any():
                raise ValueError(
                    f"diaphragm region {spec.region!r} contains nodes whose in-plane "
                    "degrees of freedom are also constrained; a floor is either held by a "
                    "support or moved by a diaphragm, not both")
            x = self.mesh.nodes[idx]
            floors.append({"idx": idx, "n": n, "a": a, "b": b, "x": x, "name": spec.region})
        return floors

    def _named_dofs(self):
        """Every dof a support names, in the model or in any step, held or
        driven (nn x 6): a link's slave's tied dof may be none of them
        (`held_dofs` is the always-held ones only)."""
        case = self.p.case
        named = np.zeros((self.nn, 6), bool)
        for c in list(case.constraints) + [c for st in case.steps for c in st.constraints]:
            named[np.asarray(self.region_nodes(c.region), dtype=np.int64)] |= np.asarray(c.dofs, bool)[:6]
        return named

    def _relax_acceleration(self, F, fint):
        """(F - fint) / m of a relaxation iteration, with the multi-point
        constraints imposed."""
        return self.constraint_layer().project((F - fint) / self.mass)

    def _convergence_measures(self, F, free, ke, f_int=None):
        """(relative residual, kinetic ratio) on one force scale.

        The scale is max(|F_ext on the free dofs|, |F_int over all dofs|).
        Under displacement control F_ext is identically zero, and a scale of
        max(|F_ext[free]|, 1.0) would make the residual an absolute number of
        newtons, `tolerance: 1e-6` a demand for 1e-6 N of imbalance on a frame
        carrying kilonewtons. Including the internal force over the
        constrained dofs puts the reactions in the denominator, as the solid
        solver does (core/solver.py).
        """
        if f_int is None:
            with self._reading():
                f_int = self.internal_force()[0]
        nrm = self._norm
        now = max(float(nrm(F[free])), float(nrm(f_int)), self._thermal_force_scale())
        # The scale may not collapse with the load. A displacement-controlled
        # cyclic run passes through states where nothing is loaded at all (the
        # protocol returns to zero displacement between peaks); there F_ext is
        # zero, the internal force is round-off, and the relative residual
        # would be that round-off divided by itself (0.998 at a state whose
        # worst unbalanced force is 5e-11 N).
        #
        # The floor is a millionth of the largest force this analysis has had
        # to carry, so it is inert wherever anything is loaded, and it is a
        # scale rather than a number of newtons, which matters in a library
        # that does not convert units.
        peak = self.force_scale = max(self.force_scale, now)
        # A prestressed member under no external load is self-equilibrated:
        # F_ext is zero and, once the concrete has shortened under the
        # tendons, so are the reactions and the section resultants -- the
        # only force left in f_int is the residual itself, and the relative
        # residual would be that divided by itself. The tendons' force is the
        # load this analysis carries, so it is the scale;
        # zero without tendons, which leaves every other model untouched.
        scale = max(now, 1e-6 * peak, self._tendon_force_scale, 1e-30)
        resid = self._residual_norm(F - f_int, free) / scale
        # Neither may the motion scale. The kinetic ratio divides the kinetic
        # energy by the work scale `force x displacement`, and the displacement
        # half of that collapses as the force half does above: a stage whose
        # structure is undeformed (a moving load standing on a support) has
        # ||q|| at the 1e-12 floor, and a model at rest to 4e-20 J would report
        # a kinetic ratio of 8e-9 against a 1e-10 tolerance. The floor is a
        # millionth of the largest displacement this analysis has reached, so
        # it is inert wherever anything is deflected.
        motion = float(nrm(self.q[free]))
        self.motion_scale = max(self.motion_scale, motion)
        kr = ke / max(scale * max(motion, 1e-6 * self.motion_scale, 1e-12), 1e-30)
        return resid, kr

    def _removal_clock(self, k, steps, plan):
        """The time `_check_failure` reads at the forces of each of `steps`
        of analysis step k: the run's clock at the START of the step,
        `self.time` of `one_dynamic_step`."""
        p0 = (steps - 1) / self.n_steps
        return (k + p0) * self.total_time if plan is None else self.staging.clock + p0 * self.total_time

    def _event_stop(self, k, local, last, plan):
        """The first step in `local` .. `last` whose forces a scheduled
        removal falls due at (`_check_failure` reads `_removal_clock` >=
        time), or None: the compiled step ends with the step before it, and
        the loop takes that one."""
        b = getattr(self, "breaking", None)
        rems = [r for r in (getattr(b, "_removals", None) or []) if not r[2]]
        if not rems:
            return None
        steps = np.arange(local, last + 1)
        t = self._removal_clock(k, steps, plan)
        stop = None
        for rem in rems:
            due = np.flatnonzero(t >= rem[0])
            if len(due):
                stop = int(steps[due[0]]) if stop is None else min(stop, int(steps[due[0]]))
        return stop

    def compiled_event_stop(self, k, local, last, plan):
        return self._event_stop(k, local, last, plan)

    def _reload_after_split(self, k, data):
        """What the step reloads before it starts: nothing, for the fibre
        solver (it reloads where it splits, `_between_steps`)."""

    def _between_steps(self, k, t, data):
        """BETWEEN two steps is the only instant at which the model is in one
        consistent state: the step's force vector has been used and the next
        one has not been built. Moving a bond here and rebuilding the step's
        data means the new particles get this step's gravity, and nothing
        that was computed for the old topology is used against the new one."""
        if (self._pending_splits or self._pending_debris) and self.apply_pending_splits(k*self.total_time + t):
            data[:] = self.step_data(k)
            self.current_fixed = data[0]

    def one_dynamic_step(self, k, local, data):
        """Step `local` of analysis step k as the loop takes it; `data` is
        [fixed, moving, prescribed, groups, ground], reloaded when a split
        moved mass. Returns the step's external force. One body for the loop
        and for the steps the compiled step hands back, and for both
        solvers."""
        plan = self.plan
        self._reload_after_split(k, data)
        fixed, moving, prescribed, groups, ground = data
        # `self.time` so that anything evaluated inside the internal
        # force can stamp itself -- today the fibre solver's fracture log,
        # which is useless without the instant each member went
        progress = local/self.n_steps; t = progress*self.total_time
        # The load at the start of the step, where the state is: the force of
        # step n is F(t_n). Read at t_(n+1) it made a ramp or a ground motion
        # first-order in dt -- convergence ratio 2.00 on halving the step,
        # 4.00 with this. The boundary conditions below still
        # take t_(n+1): they place the state the update arrives at.
        p0 = (local - 1)/self.n_steps
        # The run's clock, not the step's: a removal is written in
        # seconds from the start of the run, and with the step's
        # clock one due in step 2 never fired and every fracture of
        # step 2 was logged at its time into the step.
        # The loads still take the step's own time.
        self.time = (k + p0)*self.total_time if plan is None else self.staging.clock + p0*self.total_time
        F = self.applied_force(groups, ground, p0, p0*self.total_time); fint, _actions = self.internal_force()
        if self.damp_kind == "rayleigh":
            damp = self.alpha*self.mass*self.v + self.beta*(self.K @ self.v)
            regional = self.regional_damping()
            if regional is not None:
                damp = damp + regional.force(self.v)
        elif self.damp_kind == "viscous":
            damp = self.zeta*self.mass*self.v
        else:
            damp = 0.
        # the ledger takes the state and the forces of ONE instant,
        # before the update below moves q
        self.diagnostics["energy"].update(self.q, self._ledger_force(F, fint, damp), fint)
        # Kinematic DOFs are advanced exclusively in apply_bc below;
        # otherwise a prescribed velocity would receive both the
        # force integrator increment and its imposed increment.
        acc = self.constraint_layer().project((F-fint-damp)/self.mass, fixed)
        acc[fixed] = 0.; self.v[fixed] = 0.
        # half the acceleration on a restart: v_(1/2) = a dt / 2.
        # Using a dt injects energy at every restart, and under
        # kinetic damping that is every few steps (a free fall's centre
        # of mass would come out (1 + 1/N) times Newton's answer, the
        # difference between sum(n) and sum(n + 1/2)).
        self.v += (0.5 if self.half_step else 1.0) * self.dt*acc
        self.half_step = False
        self.commit_state()
        self._advance(self.dt); self.apply_bc(fixed, moving, prescribed, progress); self.step += 1
        if self.damp_kind in ("rayleigh", "viscous"):
            # the damping force's work over this step, on the step's own
            # velocity, before a split below rescales it (a stability floor,
            # debris' one rotary inertia), as the fibre kernel books it inside
            # the step it took. The frame kernel books it after its appendage
            # carry, which differs from this only by the work of massless tips
            # (1e-20 kg, below rounding)
            self.diagnostics["energy"].damping(damp, self.dt*self.v)
        self._between_steps(k, t, data)
        if not np.isfinite(self.q).all() or not np.isfinite(self.v).all():
            location = first_nonfinite(displacement=self.q, velocity=self.v)
            finish_diagnostics(self.diagnostics, "NONFINITE", step=self.step, load_step=k+1,
                               message=f"{self.DYNAMIC_WHAT} became non-finite", location=location)
            raise NonFiniteFailure(f"{self.DYNAMIC_WHAT} became non-finite", location=location)
        return F

    def after_dynamic_step(self, k, local, F, fixed, plan, on_output, output_every,
                           on_progress, progress_every):
        """What the dynamic loop does after step `local` of analysis step k:
        the progress check and the output frame, when they fall there. One
        place for the step-by-step loop and the compiled one,
        and for both solvers."""
        t = (local/self.n_steps)*self.total_time
        if local % progress_every == 0 or local == self.n_steps:
            free = ~fixed; resid, _ = self._convergence_measures(F, free, float(.5*np.sum(self.mass*self.v*self.v)))
            self.residuals.append(float(resid)); self.kinetic.append(float(.5*np.sum(self.mass*self.v*self.v)))
            self.diagnostics["energy"].snapshot(self.step, self._ledger_kinetic())
            stop = bool(on_progress and on_progress(local, self.n_steps, resid, self.kinetic[-1], 0) is False)
        else:
            stop = False
        if local % output_every == 0 or local == self.n_steps:
            # the frame's state is at the END of the step: what its force
            # evaluation finds (a removal due now, a fracture) is stamped
            # there
            self.time = k*self.total_time + t if plan is None else self.staging.clock + t
            self.frame_equilibrium = None
            # The last frame of the run closes it: a removal due at the very
            # end, a member at its capacity in the final state, are found
            # there, since no step follows to find them (every other frame
            # only reads)
            self._closing = self._closes_the_run(k, local)
            try:
                self.record_frame(self.time, F, on_output)
            finally:
                self._closing = False
        if stop:
            # after this step's frame, not before it: the checkpoint
            # is taken after the step, so a frame skipped here was in
            # neither the stopped result nor the resumed one
            raise StopAnalysis()

    # ------------------------------------------------------------------ #
    #  Checkpoint and restore: one body for both solvers.
    #  What only one member family carries is its `_checkpoint_members` /
    #  `_restore_members`; how a solver queues and moves its splits is its
    #  `_checkpoint_split` / `_restore_split` / `_restore_queue`.
    # ------------------------------------------------------------------ #

    def _checkpoint_members(self, out):
        """The members' own path-dependent state: none here."""
        return out

    def _restore_members(self, ck):
        """The members' own path-dependent state: none here."""

    def _checkpoint_split(self, out):
        """The splits made and queued (the fibre solver's: the list of
        splits and the members whose split is queued)."""
        if self.bonds is not None:
            out["splits"] = np.array(self.splits, float).reshape(-1, 4)
            # a fracture latched in the frame's own force evaluation
            # (`record_frame`) splits at the end of the next step: a checkpoint in
            # between lost it
            if self._pending_splits:
                out["pending_splits"] = np.array(sorted(set(self._pending_splits)), dtype=np.int64)
        return out

    def _restore_split(self, ck):
        """The bonds, masses and particles a split moved: the
        fibre solver's, which rebuilds its reference stiffness whole."""
        el = np.asarray(ck["elements"], dtype=np.int64)
        self.mesh.elements[:, :2] = el
        self.bonds.bonds[...] = el
        self.physical_mass = np.asarray(ck["physical_mass"], float).copy()
        self.mass = np.maximum(self.physical_mass, 1e-20)
        self.splits = [(float(t), int(e), int(p), int(n))
                       for t, e, p, n in np.asarray(ck.get("splits", np.zeros((0, 4)))).reshape(-1, 4)]
        self._fragment_parent = {int(n): int(p) for _t, _e, p, n in self.splits}
        self._pending_splits = [int(e) for e in np.asarray(ck.get("pending_splits", np.zeros(0))).ravel()]
        if self._edofs is not None:
            for e in range(self.nel):
                self._edofs[e] = self.dofs.element_dofs(self.mesh.elements[e])
                self._x0[e] = self.mesh.nodes[self.mesh.elements[e]]
        self.rebuild_reference_stiffness()
        self.dt_bound = self._time_step_bound()
        self._bc_cache = None

    def _restore_queue(self, ck):
        """The splits queued for the end of the next step, once the broken
        members are restored: the fibre solver's are in `_restore_split`."""

    def _checkpoint(self):
        """Copies of the state and the loop position, one body for both
        solvers."""
        out = {"q": self.q.copy(), "v": self.v.copy(), "orient": self.orient.copy(),
               "step": np.array([self.step])}
        out = self._checkpoint_members(out)
        if self.ties is not None:
            out = self.ties.checkpoint(out)
        if self.bonds is not None:
            # a split moved bonds and mass: the state is not just q and v
            out["elements"] = self.mesh.elements[:, :2].astype(np.int64)
            out["physical_mass"] = self.physical_mass.copy()
        # The split's stability floor does not weigh, and a
        # parked particle's floor went with it (`_park_bodiless`): what a
        # split or a park changes, saved where either can have happened (the
        # fibre solver did not save it, the frame solvers only with spares)
        w = self.weightless_mass
        if (self.bonds is not None or self._parked) and w is not None and np.shape(w) == (self.nn, 3):
            out["weightless_mass"] = np.asarray(w, float).copy()
        # The particles held where they stopped and the massless members
        # carried rigidly (`_park_bodiless`, `_make_appendage`): without them
        # a restart after a hanger is cut would let its joint and the
        # crossbeam's tip go free (3 cm on a 10 cm swing of the girder)
        if self._parked:
            out["parked"] = np.array([[n, *Q] for n, Q in sorted(self._parked.items())], float)
        if self._appendages:
            aps = self._appendages
            out["appendage_head"] = np.array([[ap["anchor"], ap["ref"], len(ap["members"]), len(ap["tips"])]
                                              for ap in aps], dtype=np.int64)
            out["appendage_members"] = np.array([e for ap in aps for e in ap["members"]], dtype=np.int64)
            out["appendage_tips"] = np.array([n for ap in aps for n in ap["tips"]], dtype=np.int64)
            out["appendage_rel"] = np.concatenate([np.asarray(ap["rel"], float).reshape(-1, 3) for ap in aps])
            out["appendage_orient0"] = np.concatenate([np.asarray(ap["orient0"], float).reshape(-1, 3, 3)
                                                       for ap in aps])
            out["appendage_d0"] = np.array([np.asarray(ap["d0"], float) for ap in aps]).reshape(-1, 3)
        out = self._checkpoint_split(out)
        if self.breaking is not None:
            out = self.breaking.checkpoint(out)
        if self.plan is not None:
            from . import analysis_steps
            out = analysis_steps.checkpoint(self, out)
        out.update(resume.loop_checkpoint(self))
        return {k: np.array(v, copy=True) for k, v in out.items()}

    def _restore(self, ck):
        q, v = np.asarray(ck["q"], float), np.asarray(ck["v"], float)
        if len(q) < self.ndof:
            # a state from a run without spare particles (a relaxed dead
            # state, where the fibre beam's `fracture.split` is refused) laid
            # onto one with them: the spares are parked and at rest
            q = np.concatenate([q, np.zeros(self.ndof - len(q))])
            v = np.concatenate([v, np.zeros(self.ndof - len(v))])
        self.q, self.v, self.step = np.array(q, float), np.array(v, float), int(ck["step"][0])
        self._restore_orientation(ck)
        if self.ties is not None:
            self.ties.restore(ck)
        if len(self.orient) < self.nn:
            self.orient = np.concatenate([self.orient, np.tile(np.eye(3), (self.nn - len(self.orient), 1, 1))])
        if self.bonds is not None and "elements" in ck:
            self._restore_split(ck)
        if "weightless_mass" in ck:
            w = np.asarray(ck["weightless_mass"], float).reshape(-1, 3)
            if len(w) < self.nn:
                # an initial state from a model without the spare particles
                # (`fingerprint._PADDED`): theirs are nothing
                w = np.concatenate([w, np.zeros((self.nn - len(w), 3))])
            self.weightless_mass = w.copy()
        if "parked" in ck or self._parked:
            rows = np.asarray(ck.get("parked", np.zeros((0, 7))), float).reshape(-1, 7)
            self._parked = {int(r[0]): r[1:].copy() for r in rows} or None
            self._park_cache = None
        if "appendage_head" in ck:
            head = np.asarray(ck["appendage_head"], np.int64).reshape(-1, 4)
            mem = np.asarray(ck["appendage_members"], np.int64).ravel()
            tip = np.asarray(ck["appendage_tips"], np.int64).ravel()
            rel = np.asarray(ck["appendage_rel"], float).reshape(-1, 3)
            o0 = np.asarray(ck["appendage_orient0"], float).reshape(-1, 3, 3)
            d0 = np.asarray(ck["appendage_d0"], float).reshape(-1, 3)
            aps, im, it = [], 0, 0
            for i, (a, ref, nm, nt) in enumerate(head):
                aps.append({"anchor": int(a), "ref": int(ref),
                            "members": [int(e) for e in mem[im:im + nm]],
                            "tips": [int(n) for n in tip[it:it + nt]],
                            "rel": rel[it:it + nt].copy(), "orient0": o0[it:it + nt].copy(),
                            "d0": d0[i].copy()})
                im += nm; it += nt
            self._appendages = aps
            self._app_cache = None
        if self.breaking is not None:
            self._deactivate(self.breaking.restore(ck))     # a broken member stays broken
        self._restore_queue(ck)
        self._restore_members(ck)
        if self.plan is not None:
            from . import analysis_steps
            analysis_steps.restore(self, ck)
        resume.loop_restore(self, ck)

    # ------------------------------------------------------------------ #
    #  The run: one loop for both solvers. A staged level
    #  of the fibre solver is a trial, commits its fibres, may be solved
    #  again when a strand broke at the commit, and latches fractures on
    #  the committed state (`_staged_trials` ... `_level_latch`).
    # ------------------------------------------------------------------ #

    #: the name the solver's messages give its loop
    SOLVER_WHAT = "beam"
    #: what a level that did not converge suggests (`_relax_one_level`)
    RELAX_HINT = ""

    def _running(self):
        """What holds while the solver runs: nothing here."""
        return nullcontext()

    def _default_load_steps(self):
        """The levels a relaxation step takes when neither it nor the solver
        block says: none, one continuous relaxation."""
        return 0

    def _default_ramp(self, budget):
        """The iterations a level blends its prescribed displacements in
        over: a fifth of the budget, measured on Lee's frame."""
        return max(budget // 5, 1)

    def _level_failures(self):
        """The points failed in the accepted state: none here."""
        return 0

    def _level_commit(self):
        """A converged level becomes the accepted state."""
        self.commit_state()

    def _level_latch(self, t):
        """What a converged level latches on the committed state: nothing."""

    def run(self, on_output=None, output_every=200, on_progress=None, progress_every=500):
        with self._running():
            return self._run(on_output, output_every, on_progress, progress_every)

    def _run(self, on_output=None, output_every=200, on_progress=None, progress_every=500):
        started = time.perf_counter(); self.times, self.residuals, self.kinetic = [], [], []
        self.diagnostics = start_diagnostics(self.mode, "numpy")
        from .diagnostics import resume_ledger
        resume_ledger(self)      # a restart carries the ledger on
        if self.staging.mixed_procedures:
            led = self.diagnostics.get("energy")
            if led is not None:
                # kept by the time-stepping loops alone; a run that mixes
                # procedures would audit part of its history
                led.available = False
                led.reason = "the run mixes procedures (analysis steps); its energy is not audited"
        self.frame_equilibrium = None
        # A restart resumes: it does not begin again at step 0, t = 0 and load
        # factor 0 on top of the restored state (which would replay the ground
        # motion, the vehicles and the staged loads). `resume` is the loop
        # position the checkpoint was taken at.
        resume = resume_position(self, len(self.steps))
        plan = self.plan
        if plan is not None:
            from . import analysis_steps
        prev = None
        for k in range(resume.k if resume else 0, len(self.steps)):
            r = resume if (resume is not None and k == resume.k) else None
            if prev is not None:
                # `stop_after`: also between the steps of a run
                # without a plan
                from .analysis_steps import stop_here
                stop_here(self, prev)
            if plan is not None:
                # analysis steps: the clock, the procedure, the model change
                if prev is not None:
                    analysis_steps.end_step(self, prev)
                analysis_steps.begin_step(self, k, resumed=r is not None)
                if plan.procedure[k] == "static":
                    from .. import implicit
                    implicit.static_step(self, k, r, on_output, output_every, on_progress)
                    prev = k
                    continue
            prev = k
            self.step_index = k; fixed, moving, prescribed, groups, ground = self.step_data(k)
            self.current_fixed = fixed
            if r is None:
                self.step_start = self.step
            else:
                r.after_step_data(self)
            self.loop_position = [k, self.step_start, 0, self.step_start, 0]
            if self.mode == "relaxation":
                # VFIFE quasi-static path: current geometry -> pure-deformation
                # member forces -> particle update.  A fixed K solve would be
                # inconsistent once the member has rotated.
                if r is None:
                    self.v.fill(0.); self.half_step = True; self.ke_prev = 0.0
                # Per-step first, the solver block as the fallback. Reading
                # only the solver block, a step that
                # declared `load_steps: 50` ran as one continuous relaxation to
                # its full target -- fifty levels asked for, one delivered, and
                # nothing said so.
                step_cfg = self.steps[k]
                nstage = int(step_cfg.get("load_steps") or self.p.solver.load_steps or
                             self._default_load_steps())
                # the step's own tolerance first, as the solid solver reads it
                tol = float(step_cfg.get("tolerance") or self.tolerance)
                if nstage:
                    budget = int(step_cfg.get("max_steps_per_load") or
                                 self.p.solver.max_steps_per_load)
                    # The prescribed displacements are blended in from where
                    # the level finds them over the level's first `ramp`
                    # iterations, and the level may not declare itself
                    # converged inside that ramp -- the residual of a moving
                    # target is the ramp's, not equilibrium's (`_default_ramp`)
                    ramp = int(step_cfg.get("stage_ramp_iterations") or
                               self.p.solver.stage_ramp_iterations or
                               self._default_ramp(budget))
                    # the default ramp is for a level that moves a support;
                    # a level that moves none takes none (`level_ramp`)
                    ramp_written = bool(step_cfg.get("stage_ramp_iterations") or
                                        self.p.solver.stage_ramp_iterations)
                    if self.TRIAL_STATE:
                        self.trial_mode = True
                    cv_s = (self.zeta if self.damp_kind == "viscous" else
                            (self.alpha if self.damp_kind in ("kinetic", "rayleigh") else 0.0))
                    for stage in range(r.first_stage() if r else 1, nstage + 1):
                        progress = stage / nstage
                        rs = r.in_stage(stage) if r else None
                        # the count the commit is compared with: the ACCEPTED
                        # state's, also after a restart inside the level
                        # (`committed_failures`)
                        redo = 0; n_failed_start = self._level_failures()
                        while True:
                            F = self.applied_force(groups, ground, progress)
                            restarted = rs is not None
                            if rs is None:
                                self.v.fill(0.0); self.half_step = True; self.ke_prev = 0.0
                                start = [self.q[dofs].copy() for dofs, _v, _a, _m in prescribed]
                                # the fictitious mass follows the geometry (see
                                # BeamFamily.refresh_fictitious_mass)
                                self.reorthonormalize()
                                self.refresh_fictitious_mass()
                                it0, converged = 0, False
                            else:
                                start, it0, converged = rs.start, rs.iterations, rs.converged
                                resid, kr, ke = rs.resid, rs.kr, rs.ke
                                rs = None
                            self.loop_position = [k, self.step_start, stage, self.step - it0, 0]
                            self._stage_start_q = start
                            if not converged:
                                report = ((lambda resid_, ke_: on_progress(stage, nstage, resid_, ke_, self.n_resets))
                                          if on_progress else None)
                                converged, resid, kr, ke = self.relax_stage(
                                    F, fixed, moving, prescribed, progress, start, tol, budget,
                                    ramp if ramp_written else level_ramp(ramp, prescribed, progress, start), it0,
                                    progress_every, report, cv_s, stage,
                                    measures=(resid, kr, ke) if restarted else None)
                            self.loop_measures = (resid, kr, ke)
                            self.loop_position[4] = 1 if converged else 0     # converged, not yet recorded
                            self.residuals.append(float(resid)); self.kinetic.append(float(ke))
                            self.diagnostics["energy"].snapshot(self.step, ke)
                            if on_progress and on_progress(stage, nstage, resid, ke, self.n_resets) is False: raise StopAnalysis()
                            if not converged:
                                # both measures: printing only the residual made a
                                # level that failed on kinetic energy read as a
                                # contradiction
                                message = (f"{self.SOLVER_WHAT} load stage {stage}/{nstage} did not converge in "
                                           f"{budget} iterations: residual={resid:.3e} (tol {tol:.1e}), "
                                           f"kinetic_ratio={kr:.3e} (tol {self.kinetic_tolerance:.1e})")
                                location = worst_residual(F-self.internal_force()[0], ~fixed, 6)
                                finish_diagnostics(self.diagnostics, "MAX_STEPS", step=self.step, residual=resid,
                                                   kinetic=ke, load_step=stage, message=message, location=location)
                                raise ConvergenceFailure(message, location=location)
                            self._level_commit()
                            # A strand that broke at this level is cut at the commit, not inside
                            # the iterations (steel02 reads its rupture against the ACCEPTED
                            # state). The level just converged with it intact
                            # and its converged strain past the limit; the commit has now cut
                            # it. Recording here would pair the intact positions with the cut
                            # forces -- an unbalanced reaction (-169 kN on Li's A7). So the SAME
                            # level is solved again with the cut in the accepted state, and
                            # again while that cascades into more failures; only an equilibrium
                            # is recorded.
                            n_failed = self._level_failures()
                            if n_failed > n_failed_start and redo < 50:
                                redo += 1; n_failed_start = n_failed
                                self.log(f"  rupture: {n_failed} point(s) failed at load stage {stage}/{nstage}; "
                                         f"re-solving the stage without them (pass {redo})")
                                continue
                            # On the committed state, and only here, in a staged
                            # relaxation: every evaluation inside the stage above
                            # is a trial, so a latch set from one would record a
                            # fracture on a path the model does not believe in
                            self._level_latch(k + progress)
                            # A time station has converged -- after the commit,
                            # because the history is fed the committed state
                            if self.time_dependent:
                                self.record_time_station(self.current_age)
                            self.frame_equilibrium = True
                            self.loop_position[4] = 2                     # this level is done
                            self.record_frame(self.frame_time(k, progress), F, on_output)
                            break
                    if self.TRIAL_STATE:
                        self.trial_mode = False
                    continue
                # One level, to the full load (OrientedPoints._relax_one_level,
                # shared by the two solvers)
                F = self._relax_one_level(
                    k, step_cfg, r, fixed, moving, prescribed, groups, ground, on_progress, progress_every,
                    self.SOLVER_WHAT, self.RELAX_HINT)
                if F is None:
                    continue                                      # it had converged
                self.commit_state()
                self.frame_equilibrium = True
                if self.time_dependent:
                    # the step's one time station: without it
                    # a continuous step's load never entered the history
                    self.record_time_station(self.current_age)
                self.loop_position[4] = 2
                self.record_frame(self.frame_time(k, 1.0), F, on_output); continue
            # The compiled step: when the model and the step are ones it
            # reproduces to the bit, the runs of steps between two points where
            # this loop has work of its own (a progress check, an output frame)
            # go through one compiled call each
            from . import compiled_step
            compiled_step.drive(self, k, [fixed, moving, prescribed, groups, ground], plan,
                                on_output, output_every, on_progress, progress_every, self.SOLVER_WHAT)
        if plan is not None and prev is not None:
            analysis_steps.end_step(self, prev)
        check_resumed(self, resume)
        status = "CONVERGED" if self.mode == "relaxation" else "COMPLETED_DYNAMIC"
        finish_diagnostics(self.diagnostics, status, step=self.step,
                           residual=self.residuals[-1] if self.residuals else None,
                           kinetic=self.kinetic[-1] if self.kinetic else None,
                           load_step=len(self.steps))
        self.wall_time = time.perf_counter()-started; return self

    # ------------------------------------------------------------------ #
    #  The output frame: one body for both solvers
    # ------------------------------------------------------------------ #

    def _record_scope(self):
        """What the whole frame is evaluated inside: nothing here (the
        fibre solver reads each force evaluation in its own `_reading`, so
        its fibres are put back before the next)."""
        return nullcontext()

    def _monitor_fields(self, actions):
        """The element fields an `element` monitor reads."""
        return self.nodal_fields(actions)

    def record_frame(self, t, F, callback):
        with self._record_scope():
            with self._reading():
                fint, actions_now = self.internal_force()
            residual = fint - F
            if self.ties is not None:
                # the force each rigid link carries: what a later step's
                # release takes off
                self.ties.record(residual)
            # The soil is a support: its force on the pile is a reaction, as a
            # held dof's is (the structure's own internal force less the load,
            # at the held dofs and at the springs' nodes)
            from . import soil
            residual, soil_mask = soil.reaction_residual(self, residual)
            self.last_reaction_force = np.zeros((self.nn, 3))
            self.last_reaction_moment = np.zeros((self.nn, 3))
            held = self.current_fixed
            if self.plan is not None:
                from . import analysis_steps as _as
                dd = _as.dormant_dofs(self)
                if dd is not None:
                    held = held.copy(); held[dd] = False    # a dormant node is no support
            mask = self.dofs.view(held | soil_mask)
            rr = self.dofs.view(residual)
            self.last_reaction_force[mask[:, :3]] = rr[:, :3][mask[:, :3]]
            self.last_reaction_moment[mask[:, 3:]] = rr[:, 3:][mask[:, 3:]]
            strains = None
            frame_fields = None
            for name, mon in self.monitors.items():
                if mon.kind == "vehicle":
                    veh = getattr(self, "_vehicles", {}).get(mon.of)
                    mon.values.append(veh.value(mon.field, mon.axle) if veh is not None else float("nan"))
                    continue
                if mon.kind == "element":
                    # a member force history, over the members
                    # the region owns
                    from . import member_actions
                    if frame_fields is None:
                        frame_fields = self._monitor_fields(actions_now)
                    mon.values.append(member_actions.monitor_value(
                        frame_fields, mon.field, self.monitor_members[name], mon.reduce))
                    continue
                idx = np.unique(np.concatenate([self.region_nodes(r) for r in mon.regions]))   # a node once, however many regions name it
                if mon.kind == "fiber" and hasattr(self, "section_strains"):
                    if strains is None:
                        strains = self.section_strains()
                    mon.values.append(self._fiber_monitor_value(mon, idx, strains))
                    continue
                dof = self.dofs.node_dofs(idx, (self.dofs.components[mon.dof],)).ravel()
                if mon.kind == "reaction":
                    mon.values.append(float(residual[dof].sum()))
                else:
                    v = float(self.q[dof].mean())
                    if mon.relative_to:
                        ref = self.dofs.node_dofs(self.region_nodes(mon.relative_to),
                                                  (self.dofs.components[mon.dof],)).ravel()
                        v -= float(self.q[ref].mean())
                    mon.values.append(v)
            self.times.append(float(t))
            if self.time_dependent:
                self.ages.append(float(self.current_age))
            if callback:
                with self._reading():
                    actions = self.internal_force()[1]
                callback(self, self.step, t, actions)

    def cell_actions(self):
        """One value per member (`member_actions`), read, not advanced."""
        with self._reading():
            return self.internal_force()[1]

    def _commit_members(self):
        """Hook for path-dependent member state (connector laws):
        the frame solver's members have none."""

    # ------------------------------------------------------------------ #
    #  Separation: a member's end moving onto its spare particle, and the
    #  debris it leaves
    # ------------------------------------------------------------------ #

    def carried_nodes(self):
        """The particles that are carried rather than integrated: those
        parked where they stopped (`_park_bodiless`) and the tips of the
        appendages (`_make_appendage`). They have no mass of their own."""
        nodes = set((self._parked or {}).keys())
        for ap in self._appendages:
            nodes.update(ap["tips"])
        return np.array(sorted(nodes), np.int64)

    def _energy_ledger(self):
        """The energy ledger of the run, or None before the run has one."""
        d = getattr(self, "diagnostics", None)
        return d.get("energy") if isinstance(d, dict) else None

    def _move_end(self, e, parent, new, share, pm, ledger):
        """End `parent` of member e moves onto the spare particle `new`.

        The member's share of the mass (`element_mass_share`, and the line
        mass of a `with_mass` load on it) leaves the parent and lands on
        the spare; the spare starts with the parent's position, velocity and
        orientation. Mass and momentum are conserved at the instant, nothing
        is invented: the mass that moves takes the velocity it already had.

        * Never below zero: the parent's mass is a sum of shares, and the
          difference of two sums is -1e-10 kg as often as +0; a negative mass
          under gravity is an upward force, and over the 1e-20 kg floor it
          would send particles far away.
        * The ledger is relabelled, not charged: the spare's displacement
          jumps from 0 to its parent's in this assignment, which is no
          motion, and the energy ledger must not book work over it
          (otherwise every split books a spurious jump in energy).
        * The spare descends from the parent: gravity written on a region the
          parent is in reaches it (`_with_fragments`); a nodal force does not.
        """
        end_share = share.copy()
        end_share[:3] += added_mass.move_line_mass(self, int(e), int(parent), int(new))
        if self.geometry.any:
            # the rigid zone at this end goes with it (`member_zone_mass`)
            k = 0 if int(self.mesh.elements[e, 0]) == int(parent) else 1
            end_share[:3] += self.member_zone_mass(int(e))[k]
        pm[parent] = np.maximum(pm[parent] - end_share, 0.0)
        pm[new] += end_share
        pd = self.dofs.node_dofs(parent).ravel(); nd = self.dofs.node_dofs(new).ravel()
        self.q[nd] = self.q[pd]; self.v[nd] = self.v[pd]
        self.orient[new] = self.orient[parent]
        if ledger is not None and ledger._u is not None:
            ledger._u[nd] = self.q[nd]
        self._fragment_parent[int(new)] = int(parent)
        # a staged run holds the particles no built member reaches, and the
        # spares are among them until a member moves onto one, which releases
        # it (otherwise the fragment's end would stay clamped where it broke
        # while its parent falls)
        if self.plan is not None and self.staging.dormant is not None:
            self.staging.dormant[int(new)] = False

    def _carried_step(self):
        """The explicit step with the members' mass set off their nodes
        (`CarriedMass`): a carrying node's translation and rotation share
        their mass, and the bound of its dofs is Gershgorin's on M6^-1 |K|
        (`CarriedMass.step_ratio`). Where that is below the diagonal's
        smallest m / row, the step shrinks by the square root of the ratio.
        Nothing without offsets or outside a dynamic run."""
        if getattr(self, "mode", None) != "dynamic":
            return
        carried = self.constraint_layer().carried
        if carried is None:                  # no member offsets, no plates set off
            return
        row = np.asarray(abs(self.K).sum(axis=1)).ravel()
        free = ~np.asarray(self.held_dofs(), bool)
        mass = np.asarray(self.mass, float)
        old = float(np.min(np.where(free, mass / np.maximum(row, 1e-20), np.inf)))
        new = float(np.min(carried.step_ratio(mass, row, free)))
        if new < old * (1.0 - 1e-9):
            from ..elements.stability import aligned_step
            f = float(np.sqrt(new / old))
            # n_steps dt is the run's duration exactly (as `_shrink_step_for_damping`)
            self.stable_dt = self.dt * f
            self.dt, self.n_steps = aligned_step(float(self.p.solver.total_time), self.stable_dt)
            if callable(getattr(self, "log", None)):
                self.log(f"  offset mass   step x{f:.3f}: the members' mass set off their nodes couples "
                         "a node's translation with its rotation")

    def member_zone_mass(self, e):
        """(2,) the mass of member `e`'s two rigid zones, at its first and
        second node: the member's mass per length times its zones'
        length (`member_zones`) -- a rigid zone weighs as the member it is
        part of (SAP, Midas), and its node carries it at the zone's middle
        (`CarriedMass`). Zeros without an offset."""
        g = self.geometry
        if not g.any or not np.any(g.offset[e]):
            return np.zeros(2)
        L = float(self.length[e])
        if L <= 0.0:
            return np.zeros(2)
        mu = 2.0 * float(self.element_mass_share(int(e))[0]) / L
        return mu * self.member_zones(int(e))

    def member_zones(self, e):
        """(2,) the lengths of member `e`'s rigid zones along its elastic
        axis x. The member spans its nodes' projections on that axis,
        (x2 - x1) . x; what of that span is not elastic, max(0, span - L),
        is zone, shared between the ends as they reach back past the
        elastic ends (e1 . x and -e2 . x, where positive). A section merely
        set off its nodes -- parallel to its chord, or a vector given in
        global axes on an inclined member, which shifts the elastic part
        along itself -- has none, and an offset that lengthens the elastic
        part adds none (its mass is the elastic part's)."""
        g = self.geometry
        x = np.asarray(self.R0[e])[0]
        n1, n2 = self.mesh.elements[e, 0], self.mesh.elements[e, 1]
        span = float(np.dot(self.mesh.nodes[n2] - self.mesh.nodes[n1], x))
        extra = max(0.0, span - float(self.length[e]))
        reach = np.maximum([float(np.dot(g.offset[e, 0], x)), -float(np.dot(g.offset[e, 1], x))], 0.0)
        tot = float(reach.sum())
        if extra <= 1e-12 * float(self.length[e]) or tot <= 0.0:
            return np.zeros(2)
        return reach * (extra / tot)

    def _add_zone_mass(self, m):
        """Add the rigid zones' mass to the nodes' translations, m (nn, 6)
        (each solver's mass setup); nothing without offsets."""
        if not self.geometry.any:
            return
        for e in self.geometry.members:
            z = self.member_zone_mass(int(e))
            for k in range(2):
                m[int(self.mesh.elements[e, k]), :3] += z[k]

    #: each connector's deformation at its birth (nel, 6), or None while no
    #: connector has been born in a step (core/analysis_steps)
    connector_birth = None

    def connector_props(self, e):
        """Member `e`'s connector properties, or None when it is not a
        connector (the solvers with connectors say)."""
        return None

    #: the members' own Rayleigh damping (`damping.regions`, core/damping),
    #: built on first use; False: the model has none
    _regional_damping = None
    _damping_members = None

    def regional_damping(self):
        """The region members' correction to the model's Rayleigh damping
        (`core.damping.RegionalRayleigh`), or None."""
        if self._regional_damping is None:
            self._regional_damping = damping.regional(self, self._damping_members) or False
        return self._regional_damping or None

    def live_members(self):
        """(nel,) bool: the members that carry force (`_live_members`)."""
        return self._live_members()

    def member_reference_block(self, e):
        """Member `e`'s (12, 12) reference stiffness in global axes at its
        nodes, the block `K` is assembled from (the frame solvers' `kg_ref`)."""
        return self.kg_ref[int(e)]

    def member_mass_share(self, e):
        """The (6,) mass one end of member `e` carries (each solver's
        `element_mass_share`), for the constraint layer's carried mass."""
        return self.element_mass_share(int(e))

    # What both line solvers do the same way; the parts the two do
    # differently stay in each solver.

    def _line_mesh(self, problem, mesh, material, log, refusal):
        """The model, the particles and their six dofs; `refusal` when the
        mesh is not two-node lines."""
        self.p, self.mesh, self.material, self.log = problem, mesh, material, log
        self.nn, self.nel = mesh.n_nodes, mesh.n_elem
        self.dofs = DofLayout.frame(self.nn)
        self.ndof = self.dofs.size
        if mesh.elements.shape[1] != 2:
            raise ValueError(refusal)

    def _attach_soil(self):
        """Soil springs on piles: their stiffness is in the reference matrix
        the step and the relaxation masses come from."""
        from . import soil
        soil.attach(self)
        soil.add_stiffness(self)

    def _start_at_rest(self):
        """The particles at rest where the mesh put them, the integrator's
        memory empty."""
        self.q = np.zeros(self.ndof)
        self.v = np.zeros(self.ndof)
        self._init_orientation()
        self._carried_step()
        #: the next velocity update is a central-difference RESTART and
        #: takes half the acceleration; set again wherever v is zeroed
        self.half_step = True
        self.ke_prev = 0.0
        self.n_resets = 0
        self.step = self.step_index = self.step_start = 0

    def _install_steps(self):
        """The last of the setup: the rigid links, made where the nodes stand
        now, before the analysis steps are installed (core/constraints)."""
        self.rebar = []
        if self.p.case.rigid_links or any(st.rigid_links for st in self.p.case.steps):
            self.constraint_layer()
        if self.plan is not None:
            from . import analysis_steps
            analysis_steps.install(self)

    def _new_breaking(self, **kw):
        """The members' failure record (core/member_failure) and the names
        the drivers read it by."""
        from .member_failure import Breaking
        self.breaking = Breaking(self.nel, self.mesh, self.p.case.removals, self.log, **kw)
        self.member_active = self.breaking.member_active
        self.failure_events = self.breaking.failure_events

    def _start_clock(self):
        """The concrete's age at the start of the run (`solver.age`, 28 days
        by default) and the step's clock on it."""
        self._age0 = float(self.p.solver.age or 28.0)
        self.current_age = self._age0
        self.step_ages = (self._age0, None, "log")

    def _added_masses(self, m, true_rot, member_ok=None):
        """Add to the lumped (nn, 6) `m` and the true rotary (nn, 3)
        `true_rot` the nodal and hydrodynamic masses (directional,
        weightless, rotary; none on a member `member_ok` leaves out) and the
        rigid zones' own; `physical_mass` is the sum."""
        add, rot, self.weightless_mass = added_mass.table(
            self.p, self.region_nodes, self.mesh.nodes[:self.nn], self.mesh.elements[:, :2],
            member_ok=member_ok)
        self.line_mass_per_end = added_mass.member_line_mass(
            self.p.get("loads"), self.region_nodes, self.mesh.nodes[:self.nn], self.mesh.elements[:, :2],
            member_ok, self.p.case.units)
        m[:, :3] += add; m[:, 3:] += rot; self.additional_mass = add
        self._add_zone_mass(m)
        true_rot += rot
        self.physical_mass = m.reshape(-1)

    def _read_damping(self):
        """`solver.damping`: its kind (kinetic for a relaxation, viscous
        otherwise, unless given) and its coefficients."""
        damp = self.p.solver.damping
        self.damp_kind = damp.type or ("kinetic" if self.mode == "relaxation" else "viscous")
        self.zeta, self.alpha, self.beta = float(damp.coeff), float(damp.alpha), float(damp.beta)

    def _relaxation_masses(self, row):
        """Dynamic relaxation: the fictitious mass from the stiffness rows
        `row`, a unit step, one step per iteration."""
        sol = self.p.solver
        self.mass = np.maximum(row / float(sol.relaxation_safety)**2, 1e-20)
        self.dt, self.n_steps, self.total_time = 1.0, int(sol.n_steps), float(sol.n_steps)
        self.n_steps_solver = self.n_steps

    def _settle_mass_and_tolerances(self):
        """The step's mass once the true rotary inertia is set, and the
        convergence tolerances."""
        sol = self.p.solver
        if self.mode != "relaxation":
            self.mass = np.maximum(self.physical_mass, 1e-20)
        self.tolerance = float(sol.tolerance)
        self.kinetic_tolerance = float(sol.kinetic_tolerance)

    def _file_station(self, age):
        """After a station's increment went into the creep history: under
        members on their own clocks, the interval it was dated in, and
        `age` is the last station."""
        if self.staging.age_shift is not None:
            if not hasattr(self.creep_history, "windows") or len(self.creep_history.windows) != len(self.creep_history.ages) - 1:
                self.creep_history.windows = [(None, a) for a in self.creep_history.ages[:-1]]
            self.creep_history.windows.append((self.prev_station, float(age)))
        self.prev_station = age

    def _between_stations(self, creeping):
        """The state lies past the last recorded time station (a creeping
        model only): nothing to hold for a vibration tangent."""
        prev = self.prev_station
        return creeping and prev is not None and float(self.current_age) > prev * (1 + 1e-12) + 1e-12

    def _births_now(self):
        """The members born this step: their offsets and their clocks, before
        the deformations and strains imposed on them are read."""
        if self.plan is not None and getattr(self, "birth_raw", None) is not None:
            from . import analysis_steps
            analysis_steps.birth_offsets(self)

    def _external_force(self, f, groups, ground, progress, t):
        """Add to f the load groups at `progress` -- a moving load is
        callable: it puts its axles where they are at this instant and
        returns the nodal forces for that position -- the ground motion's
        inertia at `t` and the offset mass's moments; keep what acts inside
        the members now, for their end actions."""
        for a, F in groups:
            f += F(progress, t, np.zeros(self.ndof))*a(progress) if callable(F) else F*a(progress)
        self.member_load_at = (groups, progress)
        if t is not None:
            self._ground_force(f, ground, t)
        self._carried_body_force(f, ground, progress, t)
        return f

    def _reaction_fields(self, out):
        """The support reactions, once a step has computed them."""
        if hasattr(self, "last_reaction_force"):
            out["reaction_force"] = self.last_reaction_force
            out["reaction_moment"] = self.last_reaction_moment

    def _ends_less_member_loads(self):
        """The members' end actions less the loads inside them: the
        fixed-end actions of an axle or a line load between the nodes."""
        ends = self.end_actions
        from .moving_load import member_loads
        ml = member_loads(self, *self.member_load_at) if hasattr(self, "member_load_at") else None
        if ml is not None:
            ends = ends - ml
        return ends

    def _ground_force(self, f, ground, t):
        """Add to f the inertia of the ground motions at time t, -M a_g on
        every particle (both beam solvers', one body), and the
        moment of the members' mass set off their nodes (`CarriedMass`)."""
        for ts, ac, direction in ground:
            ag = np.interp(t, ts, ac, left=0., right=0.)
            mass = self.dofs.field(self.physical_mass, TRANSLATION)
            self.dofs.add_nodal(f, np.arange(self.nn), -mass*ag*direction, TRANSLATION)
        return f

    def _carried_body_force(self, f, ground, progress, t):
        """Add to f the moments of the members' mass set off their nodes
        under the step's weight and ground motion, turned with the nodes
        (`CarriedMass.body_moments`); nothing without offsets."""
        carried = self.constraint_layer().carried
        if carried is None:
            return f
        ga = None
        if t is not None and ground:
            ga = np.zeros(3)
            for ts, ac, direction in ground:
                ga -= np.interp(t, ts, ac, left=0., right=0.) * np.asarray(direction, float)
        return carried.body_moments(f, progress, ga)

    def _ledger_kinetic(self):
        """The kinetic energy the ledger books: the diagonal's, and the
        carried mass's coupling (`CarriedMass.kinetic`)."""
        out = super()._ledger_kinetic()
        carried = self.constraint_layer().carried
        if carried is not None and getattr(self, "mode", None) == "dynamic":
            out += carried.kinetic()
        return out

    def member_line_load(self, e, q, local):
        """(fl, g) of a uniform line load q (3,) on member `e`, in its local
        axes when `local`: the member-local fixed-end vector through its
        releases and the global vector at its nodes -- one rule for the step's
        loads and for what a removed member takes with it
        (`geometry.line_load`: over the drawn line when it has offsets)."""
        L, R = self.length[e], self.R0[e]
        ql = q if local else R @ q
        return self.geometry.line_load(e, ql, R, L, lambda fl: self._line_load_local(fl, L, e))

    def _frames(self):
        """(R, theta_loc, L) of every member: `rotations.beam_frames_from_triads`
        on the points' orientations."""
        conn = self.mesh.elements
        x = self.mesh.nodes[conn] + self.dofs.view(self.q)[conn][:, :, :3]
        x = self.geometry.ends(np.arange(self.nel), x, self.orient)
        return beam_frames_from_triads(x, self.orient[conn], self.R0)

    def step_data(self, k):
        """(fixed, moving, prescribed, load groups, ground motions) of analysis
        step k: both beam solvers' (the hosts give `_thermal_load` and
        `_line_load_local`)."""
        # `or`, not a .get default: a validated step always has the key (None
        # when unset), so with a .get default the solver's load_steps would
        # never be the fallback
        step = self.steps[k]; staged = bool(step.get("load_steps") or self.p.solver.load_steps)
        def inherited(items):
            return [{**x, "amplitude": "hold"} if k and x.get("amplitude") is None else x for x in items]
        plan = self.plan
        if plan is None:
            constraints = inherited(self.p.get("constraints") or []) + list(step.get("constraints") or [])
            loads = inherited(self.p.get("loads") or []) + list(step.get("loads") or [])
        else:
            # analysis steps: the kept items of earlier steps are
            # inherited too, at the value they ended their own step with
            from . import analysis_steps as _as
            constraints = [{**x, "_inherited": True} for x in
                           _as.inherited(self, k, inherited(self.p.get("constraints") or []), "constraints")] \
                + list(step.get("constraints") or [])
            loads = [{**x, "_inherited": True} for x in
                     _as.inherited(self, k, inherited(self.p.get("loads") or []), "loads")] \
                + list(step.get("loads") or [])
        constraints, loads = amp.timed_hold(step, constraints, loads)
        fixed = np.zeros(self.ndof, bool); moving = np.zeros(self.ndof, bool)
        prescribed = []; groups: Dict[str, np.ndarray] = {}; ground = []; movers = []
        if self.constraint_layer().carried is not None:
            self.constraint_layer().carried.fields = []      # this step's weights (below)
        valued = np.zeros(self.ndof, bool)           # dofs a constraint gives a `value`
        # the member-local line loads per amplitude, for the end actions'
        # fixed-end moments
        self.line_local = {}
        # the vehicles of THIS step only: a monitor on one that is not in it
        # records NaN, not the frozen state of an earlier step's
        self._vehicles = {}
        driven = self.driven_mask = np.zeros(self.ndof, bool)
        self._thermal = []
        # The step's own time window. `age` defaults to where
        # the previous step left off, so a run reads as one clock and not as a
        # list of independent intervals.
        if self.time_dependent and self._ages_step != k:
            # once per step: `step_data` is called again mid-step when a
            # member splits off, and the clock must not be re-read there
            from .creep import read_step_ages, refuse_moving_clock
            self._ages_step = k
            was = getattr(self, "current_age", None)
            self.step_ages = read_step_ages(
                step, was, self._age0,
                latest=max(self.ages) if self.ages else getattr(self, "clock_floor", None))
            if self.mode == "dynamic" and self._creep_who is not None:
                refuse_moving_clock(step, self.step_ages, was, self._creep_who)
            if self.mode == "relaxation" and not staged and self.step_ages[1] is not None:
                # A CONTINUOUS relaxation step is ONE time station, at its end.
                # The age followed the iteration count and stopped wherever
                # the residual converged -- 301 days of a step to 1028.
                self.step_ages = (self.step_ages[1], None, self.step_ages[2])
            self.current_age = self.step_ages[0]
        for c in constraints:
            if len(c["dofs"]) != 6:
                raise ValueError(f"{self.ELEMENT_NAME} constraints require six DOF flags [ux,uy,uz,rx,ry,rz]")
            if c.get("record") is not None:
                # a support's own ground motion
                if self.mode != "dynamic":
                    raise ValueError("a constraint `record` (a support's own ground motion) requires "
                                     "solver.mode = dynamic")
                idx = self.region_nodes(c["region"])
                entries = ground_motion.support_prescriptions(
                    c, idx, lambda i, d: self.dofs.node_dofs(i, (self.dofs.components[d],)).ravel(),
                    self.mesh.nodes, self.total_time, self.__dict__.setdefault("_ground_cache", {}))
                for dofs, value, a, motion in entries:
                    fixed[dofs] = True; driven[dofs] = True
                    if motion != "displacement":
                        moving[dofs] = True
                    prescribed.append((dofs, value, a, motion))
                continue
            idx = self.region_nodes(c["region"]); a = amp.get(self.amplitudes, c.get("amplitude"), "beam constraint", staged)
            if plan is not None and c.get("_inherited"):
                # a released support frees its nodes of what they inherited
                # from before the release: one kept after it holds
                freed = _as.freed_since(self, k, c.get("_from", -1))
                if freed is not None:
                    idx = np.setdiff1d(idx, freed)
                    if not len(idx):
                        continue
            val, motion = c.get("value"), c.get("motion", "displacement")
            if motion != "displacement" and self.mode != "dynamic":
                raise ValueError(f"{motion} constraints require solver.mode = dynamic")
            for d, locked in enumerate(c["dofs"]):
                if locked:
                    dofs = self.dofs.node_dofs(idx, (self.dofs.components[d],)).ravel()
                    fixed[dofs] = True
                    if motion != "displacement":
                        moving[dofs] = True
                    if val is not None:
                        valued[dofs] = True
                        prescribed.append((dofs, float(val[d] if hasattr(val, "__len__") else val), a, motion))
        for ld in loads:
            idx = self.region_nodes(ld.get("region", "all")); a = amp.get(self.amplitudes, ld.get("amplitude"), "beam load", staged)
            F = groups.setdefault(a.name, np.zeros(self.ndof))
            if ld.get("vector") is not None:
                v = np.asarray(ld["vector"], float); value = v if ld.get("per_node") else v/len(idx)
                self.dofs.add_nodal(F, idx, value, TRANSLATION)
            elif ld.get("moment") is not None:
                v = np.asarray(ld["moment"], float); value = v if ld.get("per_node") else v/len(idx)
                self.dofs.add_nodal(F, idx, value, ROTATION)
            elif ld.get("line_load") is not None:
                elements = self.members_in(idx)
                if not len(elements):
                    raise ValueError(f"beam line_load region {ld.get('region', 'all')!r} contains no complete members")
                q = np.asarray(ld["line_load"], float)
                built = None if plan is None else self.member_built
                F_held = F
                for e in elements:
                    if hasattr(self, "member_kind") and self.member_kind[e] not in self.BEAM_TYPES:
                        raise ValueError("line_load can only be applied to beam members")
                    if built is not None:
                        if not built[e]:
                            continue                    # a member not built carries nothing
                        # an inherited load on a member born now comes on over the step
                        if ld.get("_inherited") and e in self.staging.born_now:
                            a_r = amp.get(self.amplitudes, None, "beam load", staged)
                            F = groups.setdefault(a_r.name, np.zeros(self.ndof))
                        else:
                            F = F_held
                    fl, g = self.member_line_load(e, q, ld.get("coordinate_system", "global") == "local")
                    F[self.dofs.element_dofs(self.mesh.elements[e])] += g
                    self.line_local.setdefault(
                        a.name if F is F_held or built is None else a_r.name,
                        np.zeros((self.nel, 12)))[e] += fl
            elif ld.get("temperature") is not None:
                # the step's own default amplitude, unlike a moving load's:
                # a temperature IS applied gradually, and under staged
                # relaxation each stage is then a warmer structure.
                self._thermal.append((amp.get(self.amplitudes, ld.get("amplitude"),
                                              "beam temperature", staged),
                                      self._thermal_load(idx, ld["temperature"])))
            elif ld.get("vehicle") is not None:
                # a vehicle with mass and suspension; it keeps
                # its state when the step's data is rebuilt (a split)
                movers.append((amp.get(self.amplitudes, "hold", "vehicle", staged),
                               self._vehicle(idx, ld, k)))
            elif ld.get("moving_load") is not None:
                # A moving load holds its magnitude by default: what varies is
                # where it acts, and the continuous step's `ramp_hold` would
                # have the first half of the crossing carry a fraction of the
                # axle -- a vehicle that fades in, which nobody means.
                movers.append((amp.get(self.amplitudes, ld.get("amplitude") or "hold",
                                       "beam moving_load", staged),
                               self._moving_load(idx, ld)))
            elif ld.get("pressure") is not None or ld.get("traction") is not None:
                if not hasattr(self, "_surface_load"):
                    raise ValueError("surface pressure/traction requires shell4 or solid elements")
                Fs = self._surface_load(idx, ld)
                pborn = self.staging.plates_born_now if plan is not None else None
                if ld.get("_inherited") and pborn is not None and len(pborn):
                    # An inherited pressure on a plate born now comes on over
                    # the step, as its weight does; it came on at once
                    Fb = self._surface_load(idx, ld, only=pborn)
                    Fs = Fs - Fb
                    a_r = amp.get(self.amplitudes, None, "beam load", staged)
                    groups.setdefault(a_r.name, np.zeros(self.ndof))[:] += Fb
                F += Fs
            elif ld.get("gravity") is not None:
                g = np.asarray(ld["gravity"], float)
                idx = self._with_fragments(idx)
                # added mass does not weigh
                mass = added_mass.weighed(self.dofs.field(self.physical_mass, TRANSLATION),
                                          getattr(self, "weightless_mass", None))[idx]
                self.dofs.add_nodal(F, idx, mass*g, TRANSLATION)
                carried = self.constraint_layer().carried
                if carried is not None:
                    # the members' mass set off their nodes weighs where it is:
                    # its moment, turned with the nodes, at each evaluation
                    inside = np.zeros(self.nn, bool); inside[idx] = True
                    carried.fields.append((a, g, inside))
                if plan is not None and ld.get("_inherited"):
                    # the members born this step weigh from nothing to all of
                    # it over the step (Abaqus' reactivation), not at once
                    from . import analysis_steps as _as
                    W = _as.newborn_weight(self, idx, g)
                    if W is not None:
                        F -= W
                        a_r = amp.get(self.amplitudes, None, "beam gravity", staged)
                        groups.setdefault(a_r.name, np.zeros(self.ndof))[:] += W
            elif ld.get("ground_motion") is not None:
                if self.mode != "dynamic":
                    raise ValueError("ground_motion requires solver.mode = dynamic")
                ground.append(ground_motion.read_record(
                    ld["ground_motion"], self.__dict__.setdefault("_ground_cache", {})))
            else:
                raise ValueError(f"{self.ELEMENT_NAME} accepts vector, moment, line_load, moving_load, "
                                 "temperature, gravity and ground_motion loads")
        # the dofs a constraint fixes and gives no value: taken before the
        # nodes not yet built are added to the held set
        plain = fixed & ~valued & ~driven & ~moving
        out_groups = [(next(a for a in self.amplitudes.values() if a.name == n), f)
                      for n, f in groups.items()] + movers
        if plan is not None:
            from . import analysis_steps as _as
            dd = _as.dormant_dofs(self)
            if dd is not None:
                fixed[dd] = True                     # a node nothing built reaches is held
            out_groups += _as.extra_groups(self, k)
        self._hold_in_place(k, fixed, plain, prescribed)
        # A parked particle is held where it stopped: it has no member and no
        # mass, but a load written on its node would still push it (1e22 m/s
        # under a nodal force). Held in place as a support put under a node
        # that has moved is, so every loop places it the same way. The fibre solver's only (`HOLD_PARKED`):
        # the frame solvers park particles too, and carry them
        # (`_carry_appendages`), which a hold here would undo
        for n, Q in ((self._parked or {}) if self.HOLD_PARKED else {}).items():
            d = self.dofs.node_dofs(int(n)).ravel()
            fixed[d] = True
            for j in range(3):
                if Q[j] != 0.0:
                    prescribed.append((np.array([d[j]], np.int64), float(Q[j]), amp.IN_PLACE, "displacement"))
        return fixed, moving, prescribed, out_groups, ground

    def _moving_load(self, idx, ld):
        """A load group whose distribution is recomputed every step, rather
        than a fixed vector the amplitude scales; both beam solvers' (the
        fibre solver has no releases: `path_releases` gives it None)."""
        from types import SimpleNamespace
        from .moving_load import LoadPath, MovingLoad
        elements = self.members_in(idx)
        if hasattr(self, "member_kind"):
            elements = np.array([e for e in elements if self.member_kind[e] in self.BEAM_TYPES], int)
        # the carriageway is the chain of members as the road was laid: a
        # member that split off is still on it, and the axles that are over
        # it ride whatever particles it is on now (the fallen segment)
        conn0 = self.elements0
        road = self.mesh if conn0 is None else SimpleNamespace(nodes=self.mesh.nodes, elements=conn0)
        path = LoadPath(road, elements, geometry=self.geometry)
        ml = MovingLoad(ld["moving_load"], path, self.dofs, self.mesh,
                        self.length, self.R0, self.total_time)
        # a member's end releases shape its share, as a line_load's
        from .moving_load import path_releases
        ml.releases = path_releases(self, path.elements)
        return ml

    def _age_groups(self, ids):
        """[(rows, shift, floor)]: the members `ids` by their own clock.
        A member built from the start has shift 0 and no floor; one born in a
        step is `shift` days older or younger than the model's clock, and
        nothing about it is dated before its birth age."""
        shift = self.staging.age_shift
        ids = np.asarray(ids, dtype=np.int64)
        if shift is None or (not np.any(shift[ids]) and not np.isfinite(self.staging.age_floor[ids]).any()):
            return [(ids, 0.0, -np.inf)]
        floor = self.staging.age_floor
        out = []
        keys = np.stack([shift[ids], floor[ids]], axis=1)
        for key in np.unique(keys, axis=0):
            rows = ids[(keys == key).all(axis=1)]
            out.append((rows, float(key[0]), float(key[1])))
        return out

    def _line_load_local(self, fl, L, e):
        """The fixed-end loads `fl` of member `e` as its ends take them: as
        they are (`BeamSolver` condenses them through its releases)."""
        return fl

    def refresh_fictitious_mass(self):
        """The relaxation mass from the current geometry, for every line
        solver: the frame, the fibre-beam and the mixed one.

        The mass is the Gershgorin row sum of |K| over the relaxation safety
        squared. Taken from the reference configuration it is a bound only
        there: a member that has rotated puts its axial stiffness into several
        global rows at once, and the row sums grow by up to a factor of about
        two. When they outgrow the margin the stiffest mode crosses the
        stability limit and oscillates with a period of two to four
        iterations; the kinetic damping then resets on every one of those
        peaks (16882 resets in 60000 iterations on Lee's frame) and the
        global mode the level is about never moves. Recomputing the rows from
        the turned members at each load level keeps the bound a bound.

        Each member's block in `K` is replaced by the same block turned into
        its current frame (`_turned_blocks`: the host says which members
        turn and how), and the rows are taken from the sum, assembled first
        and |.| second as the setup mass is (a per-element sum would be up
        to 1.94x larger on the rotations: adjacent members' 6EI/L^2
        couplings cancel in the assembled matrix and add up in a
        per-element one). Everything else `K` holds stays: a soil spring's
        diagonal (core/soil), a member that is dormant or removed and was
        not taken out of it (`_stiffness_off` takes it out under stiffness
        damping); rebuilding the rows from the members alone would drop the
        springs' (the mass of a node on a stiff spring would fall to its
        members' after the first level). At the
        reference configuration this is the setup mass to round-off (the
        current frame is `beam_frames_from_triads`', the reference one
        `local_frame`'s: they agree to 1e-15, to the bit only for a member along
        an axis). Relaxation only: a dynamic run's mass is physical.
        """
        if self.mode != "relaxation":
            return
        rows = np.asarray(abs(self.K + self._turned_delta()).sum(axis=1)).ravel()
        self.mass = np.maximum(rows / float(self.p.solver.relaxation_safety)**2, 1e-20)

    def _turned_delta(self):
        """What turning every member into its current frame adds to `K`
        (`refresh_fictitious_mass`; the shell_line solver adds its line
        half's)."""
        delta = SparseAssembler(self.ndof)
        for dof, now, kdof, ref in self._turned_blocks():
            if kdof is not None and np.array_equal(kdof, dof):
                d = now - ref
                if d.any():
                    delta.add_matrix(dof, d)
                continue
            # K holds the block elsewhere (a split moved the member's ends
            # and K did not follow) or not at all (a member built while
            # stiffness damping was off): the turned block goes where the
            # member is, the reference one comes off where K has it
            delta.add_matrix(dof, now)
            if kdof is not None:
                delta.add_matrix(kdof, -ref)
        return delta.csr()

    #: where K holds each member's reference block (nel, 12), -1 where it
    #: does not: the frame solvers' (`BeamSolver.__init__`). None: every
    #: member at its element's dofs (the fibre solver, which rebuilds K over
    #: its live members)
    _k_dofs = None

    def _k_block(self, e):
        """The dofs at which K holds member `e`'s reference block, or None."""
        if self._k_dofs is None:
            return self.dofs.element_dofs(self.mesh.elements[e])
        d = self._k_dofs[e]
        return None if d[0] < 0 else d

    def _turned_blocks(self):
        """(dofs, block turned into the current frame, dofs where `K` holds
        the reference block or None, that block) of each live member that
        turns: the frame and fibre solvers' through their `_turned_k`
        (None: the member keeps its reference)."""
        R = self._frames()[0]
        geometry = self.geometry
        r = geometry.now(np.arange(self.nel), self.orient)
        for e in np.flatnonzero(np.asarray(self._live_members(), bool)):
            e = int(e)
            k = self._turned_k(e, repeated_rotation(R[e]))
            if k is not None:
                now = k[0] if r is None else geometry.stiffness_to_nodes(e, k[0], r[e])
                yield self.dofs.element_dofs(self.mesh.elements[e]), now, self._k_block(e), k[1]

    def _live_members(self):
        """(nel,) bool: the members that carry force."""
        return self.breaking.member_active

    def _grounded(self, held):
        """(nn,) bool: the particle is joined to a support through members
        that carry force -- the standing structure, not a piece of debris."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        el = self.mesh.elements[np.asarray(self._live_members(), bool), :2]
        plates = getattr(self, "plate_family", None)
        if plates is not None:
            # a plate joins its corners as a member joins its ends
            c = plates.conn[plates.standing()]
            el = np.vstack([el, c[:, [0, 1]], c[:, [1, 2]], c[:, [2, 3]]])
        g = coo_matrix((np.ones(len(el)), (el[:, 0], el[:, 1])), shape=(self.nn, self.nn))
        _, lab = connected_components(g, directed=False)
        return np.isin(lab, np.unique(lab[held]))


    def _debris_isotropic(self, grounded, ledger=None):
        """On a piece of debris every particle's rotary inertia is one number.
        The rotary inertia is a diagonal fixed in global axes (each member's
        [rho Ip L/2, rho A L^3/24, ..] turned by its reference frame, with the
        stability floor of each axis on top), and the step has no gyroscopic
        term. Both are right while the
        member keeps its frame, which the standing structure does. A
        fragment tumbles: its stiff bending turned onto the axis whose small
        torsional inertia (or floor) was set for it (omega dt 5.5 and
        1e13 J on a 70-degree-over stringer). An inertia that is a scalar
        times the identity is the same in every frame and has no gyroscopic
        term, so on debris (particles joined to no support through members
        that carry force) the three are made the largest of them. Raised
        with the angular momentum kept (omega scaled by I_old / I_new); the
        spin that goes is booked as dissipated. The standing structure
        keeps its per-axis inertia: a modal analysis or an intact dynamic
        run is unchanged (an isotropic floor everywhere would halve a beam's
        torsional frequency). True when an inertia was raised. Both beam
        solvers."""
        if grounded is None or bool(np.all(grounded)):
            return False
        pm = self.physical_mass.reshape(self.nn, self.dofs.stride)
        if pm.shape[1] < 6:
            return False
        rot = pm[:, 3:6]
        top = rot.max(axis=1)
        tips = {n for ap in self._appendages for n in ap["tips"]}
        parked = self._parked or {}
        loose = ~np.asarray(grounded, bool)
        # a node a staged run has not built yet is held by the staging, not by
        # a constraint, and is no debris: what it carries now is its floor,
        # and the member born on it adds its share on top
        dormant = getattr(getattr(self, "staging", None), "dormant", None)
        if dormant is not None:
            loose &= ~np.asarray(dormant, bool)
        lift = np.flatnonzero(loose & (top > 0.0) & (rot.min(axis=1) < top))
        lift = [int(n) for n in lift if int(n) not in tips and int(n) not in parked]
        if not lift:
            return False
        for n in lift:
            old = pm[n, 3:6].copy()
            nd = self.dofs.node_dofs(n).ravel()[3:6]
            w0 = self.v[nd].copy()
            pm[n, 3:6] = top[n]
            self.v[nd] = w0 * old / top[n]
            if ledger is not None:
                ledger.dissipate(float(0.5 * np.sum(old * w0 ** 2 - top[n] * self.v[nd] ** 2)))
        self.mass = np.maximum(self.physical_mass, 1e-20)
        self.reload_step = True
        return True

    def _hanging_devices(self, device, held, candidates, bonds=None):
        """The live members of `candidates` (massless: `device`) that hold
        nothing up any more: one of their ends is no support and has no
        massive live member left on it. A MASSLESS BAR IS A SUPPORT BETWEEN
        TWO BODIES: a bearing pressing a girder onto a tower, a
        link. At a tower whose girders have fallen, the bearings and
        crossbeam left between the corbels were a pinned mechanism of
        stability masses, swinging 13 m in a twentieth of a second; in the
        fibre beam a girder member fracturing over its bearing left the
        bearing's particle with the connector alone and no mass, and the
        step bound fell to 5e-16 s. Taking one such member
        out changes no other's answer (the test reads massive members only),
        so one pass in member order finds them all."""
        el = self.mesh.elements[:, :2] if bonds is None else bonds
        active = np.asarray(self._live_members(), bool)
        # a nodal mass is a body the member holds up (otherwise a lumped mass
        # at a girder's end would fall through its bearing)
        extra = getattr(self, "additional_mass", None)
        out = []
        for e in np.flatnonzero(np.asarray(candidates, bool) & active):
            for n in el[e]:
                n = int(n)
                if held[n] or (extra is not None and n < len(extra) and np.any(extra[n])):
                    continue
                on = ((el[:, 0] == n) | (el[:, 1] == n)) & active
                if not (~device[on]).any():
                    out.append(int(e))
                    break
        return out

    def _park_bodiless(self, nodes, t, device=None):
        """Particles that are no body stop where they are. A particle with no
        member left that carries force, no support, no mass of its own (a
        nodal mass) and nothing on it but massless members (devices) is the
        leftover joint of connectors that broke or were removed: its mass
        was only ever the stability floor, and whatever velocity it had when
        its last member went it would keep for ever (a crossbeam joint in a
        collapse run would slide 1300 m at 70 m/s). It is parked:
        zero mass, zero velocity, held at its position every step; the
        broken connectors on it are marked removed (cause 2), so the viewer
        stops drawing them. A particle a massive member left (a weight on a
        cable that snapped with split: false) is a body and keeps falling.
        `device`: the massless members (the frame solvers' `_device_members`;
        the fibre beam's connectors). In the fibre beam
        `step_data` holds the parked particle where it stopped (a load on its
        node would push it); the frame solvers carry theirs
        (`_carry_appendages`)."""
        if not nodes:
            return
        if device is None:
            if getattr(self, "kg_ref", None) is None:
                return
            device = self._device_members()
        parked = self._parked
        if parked is None:
            parked = self._parked = {}
        el = self.mesh.elements[:, :2]; active = np.asarray(self._live_members(), bool)
        held = self._split_held()
        tips = {n for ap in self._appendages for n in ap["tips"]}
        extra = getattr(self, "additional_mass", None)
        pm = self.physical_mass.reshape(self.nn, self.dofs.stride)
        qv = self.dofs.view(self.q); vv = self.dofs.view(self.v)
        dropped = {int(ev[1]) for ev in self.breaking.failure_events if ev[3] >= 2}
        new, drop = [], []
        for n in sorted(int(x) for x in nodes):
            if n in parked or n in tips or held[n]:
                continue
            on = (el[:, 0] == n) | (el[:, 1] == n)
            if (on & active).any() or not device[on].all():
                continue
            if extra is not None and n < len(extra) and np.any(extra[n]):
                continue
            new.append(n)
            drop.extend(int(e) for e in np.flatnonzero(on) if int(e) not in dropped and self.breaking.member_failed[e])
        if not new:
            return
        w = getattr(self, "weightless_mass", None)
        for n in new:
            pm[n] = 0.0; vv[n] = 0.0
            parked[n] = qv[n].copy()
            if w is not None and np.shape(w) == (self.nn, 3):
                w[n] = 0.0                      # its floor went with it
        drop = sorted(set(drop))
        self.breaking.failure_events.extend([float(t), e, 0.0, 2.0] for e in drop)
        self.mass = np.maximum(self.physical_mass, 1e-20)
        self._park_cache = None

