"""Features attached to a solver as components.

Contact between members and contact with rigid surfaces add a force to the
solver's internal force, history to commit after a step, fields to the
output, and state to the checkpoint. They are components rather than
replacements of the solver's methods on the instance, so the compiled step
can tell a known feature from a script's own wrapper.

A component is an object the solver holds in `components`, in the
order attached, and the solver's own methods call it:

    line_force(solver, out) -> out   after the members' forces of a solver on
                                     dof vectors (`_member_forces`)
    bar_force(solver, f) -> f        after the bars' forces of the truss solver
                                     (`_bar_forces`, f is (nn, 3))
    commit()                         after the solver commits a step's history
    fields(out)                      adds its output fields to `nodal_fields`
    checkpoint(ck), restore(ck)      its state in the solver's checkpoint

A component implements the ones it needs; the solver calls only those it
has. Each is applied after the solver's own part and after the components
attached before it.
"""

from contextlib import nullcontext

from .step_state import NO_STAGING


class HasComponents:
    """The solver side: `components` and the public methods that run them.
    A class attribute so a solver whose `__init__` does not reach a base
    class's still has it (the trap `BeamSolver.half_step` documents)."""

    components: tuple = ()
    #: inside a probe (`reading`): a force evaluation that reads the state
    probing = False
    #: state set where it is first needed, by the solvers that have it:
    #: class defaults, read directly. `apply_load_releases`, `committed_failures` and
    #: `tangent_picks` are methods of the solvers that have them.
    apply_load_releases = None
    committed_failures = None
    creep_history = None
    driven_mask = None
    elements0 = None
    fiber_threads = 1
    k_factor = 1.0
    line_local = None
    monitor_members = None
    shear_law_on = None
    tangent_picks = None
    #: the analysis plan (core/analysis_steps.Plan) and the state the steps
    #: keep (core/step_state): class defaults for a solver
    #: whose steps change nothing, so no reader has to ask whether they exist
    plan = None
    staging = NO_STAGING
    #: the solver keeps path-dependent member state that a force evaluation
    #: integrates forward from the last committed point (the fibre solver's
    #: fibres): a reading that is not a step is taken in `trial_mode`, and a
    #: staged relaxation level is a trial thrown away and driven again
    TRIAL_STATE = False
    #: while True, every force evaluation starts again from the committed
    #: state; only a `TRIAL_STATE` solver is ever put in it, and member
    #: contact reads it to leave its allowances alone
    trial_mode = False

    def reading(self):
        """A force evaluation that is not the step's own -- a tangent, a
        probe, a convergence measure: path-dependent member state is read and
        not advanced. Nothing to hold here; the frame solvers hold their
        hinges (`BeamFamily._reading`), the fibre solver its fibres."""
        return nullcontext()

    def attach_component(self, component) -> None:
        self.components = tuple(self.components) + (component,)

    def _each(self, hook):
        for c in self.components:
            fn = getattr(c, hook, None)
            if fn is not None:
                yield fn

    def nodal_fields(self, *a, **kw):
        out = self._nodal_fields(*a, **kw)
        for fn in self._each("fields"):
            fn(out)
        return out

    def checkpoint(self, *a, **kw):
        ck = self._checkpoint(*a, **kw)
        for fn in self._each("checkpoint"):
            fn(ck)
        return ck

    def restore(self, ck, *a, **kw):
        out = self._restore(ck, *a, **kw)
        for fn in self._each("restore"):
            fn(ck)
        return out
