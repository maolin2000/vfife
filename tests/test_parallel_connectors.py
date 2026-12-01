"""Connectors in parallel: a `type: composite` section whose parts are
connectors, each a member on the same two nodes with its own laws -- an
isolator and the stop that limits it, a bearing and a temporary lock removed
in a later step. OpenSees, SAP2000 and Midas put two links on one pair of
nodes for these; the stop is a `gap`, the one law for a limit."""
import pathlib
import sys

import numpy as np
import pytest
import yaml

from vfife.api import run_case
from vfife.core.diagnostics import UserError
from vfife.io import schema

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_member_failure import _write_msh  # noqa: E402

K1, K2, FY = 2.0e7, 2.0e6, 5.0e4
UY = FY / K1
KS, GAP = 2.0e8, 3 * UY
CYCLE = [[0, 0], [0.25, 5 * UY], [0.5, -5 * UY], [0.75, 5 * UY], [1, 0]]


def _numba():
    try:
        from vfife.kernels import numba_frame
        return numba_frame.available()
    except Exception:
        return False


BACKENDS = ["numpy", pytest.param("numba", marks=pytest.mark.skipif(not _numba(), reason="numba not installed"))]


def _isolator_with_stop(tmp_path, backend, parts=None):
    _write_msh(tmp_path / "b.msh", [(0, 0, 0), (0, 0, 1)],
               {"anchor": (0, [0]), "block": (0, [1]), "bearing": (1, [(0, 1)])})
    return {
        "name": "par", "units": {"length": "m", "force": "N"},
        "mesh": {"type": "gmsh", "path": str(tmp_path / "b.msh")},
        "materials": {"steel": {"type": "linear_elastic", "E": 2e11, "nu": 0.3, "rho": 7850.0}},
        "sections": {
            "iso": {"type": "connector", "material": "steel", "stiffness": [1e9, 0, 0, 0, 0, 0],
                    "laws": {"uy": {"type": "bilinear", "k1": K1, "k2": K2, "fy": FY}}},
            "stop": {"type": "connector", "laws": {"uy": {"type": "gap", "lo": -GAP, "hi": GAP, "stiffness": KS}}},
            "bearing": {"type": "composite", "parts": parts or [{"section": "iso"}, {"section": "stop"}]}},
        "assign": [{"region": "bearing", "section": "bearing", "orientation": [1, 0, 0]}],
        "constraints": [{"region": "anchor", "dofs": [1] * 6}, {"region": "block", "dofs": [0, 1, 1, 1, 1, 1]}],
        "amplitudes": {"cyc": CYCLE},
        "steps": [{"constraints": [{"region": "block", "dofs": [1, 0, 0, 0, 0, 0], "value": [1.0, 0, 0],
                                    "amplitude": "cyc"}],
                   "load_steps": 80, "max_steps_per_load": 20000, "tolerance": 1e-8, "stage_ramp_iterations": 1}],
        "solver": {"backend": backend, "mode": "relaxation", "damping": {"type": "kinetic"}, "tolerance": 1e-8},
        "output": {"path": str(tmp_path / f"o_{backend}.h5"),
                   "monitors": {"u": {"kind": "displacement", "region": "block", "dof": "x"},
                                "H": {"kind": "reaction", "region": "anchor", "dof": "x"}}},
    }


def _closed_form(us):
    """The bilinear law's return mapping (kinematic hardening) and the gap
    beside it, along the deformations the run went through."""
    s, H, out = 0.0, K1 * K2 / (K1 - K2), []
    for u in us:
        f = K1 * (u - s)
        xi = f - H * s
        if abs(xi) > FY:
            s += (abs(xi) - FY) / (K1 + H) * np.sign(xi)
            f = K1 * (u - s)
        g = KS * (u - GAP) if u > GAP else (KS * (u + GAP) if u < -GAP else 0.0)
        out.append(f + g)
    return np.array(out)


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_isolator_and_its_stop_are_the_two_laws_side_by_side(tmp_path, backend):
    out = run_case(_isolator_with_stop(tmp_path, backend))
    assert out.status == "CONVERGED", out.message
    u, F = np.asarray(out.monitors["u"]), -np.asarray(out.monitors["H"])
    ref = _closed_form(u)
    assert np.abs(F - ref).max() < 1e-9 * np.abs(ref).max()
    # the stop took part: past the gap on both sides of the cycle
    assert u.max() > GAP and u.min() < -GAP and np.abs(F).max() > FY + K2 * 4 * UY + KS * UY


def test_the_parts_are_connector_members_on_the_bearing_s_nodes(tmp_path):
    case = schema.from_dict(_isolator_with_stop(tmp_path, "numpy"))
    from vfife.io import gmsh
    mesh, _ = gmsh.read(str(tmp_path / "b.msh"), overlay=case._mesh_overlay)
    assert len(mesh.elements) == 2 and sorted(mesh.parallel_parts) == ["bearing~2"]


def _case39(tmp_path, backend="numpy"):
    d = yaml.safe_load((ROOT / "cases" / "case_39_bearing_with_stop.yaml").read_text(encoding="utf-8"))
    d["mesh"]["path"] = str(ROOT / "cases" / d["mesh"]["path"])
    d["solver"]["backend"] = backend
    d["output"]["path"] = str(tmp_path / f"c39_{backend}.h5")
    return d


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_lock_removed_in_a_later_step_hands_its_force_to_the_others(tmp_path, backend):
    """case_39 in closed form: locked, the lock carries P kl / (k1 + kl);
    removed, the isolator yields into the stop; unloaded, the deck rests at
    the isolator's slip."""
    got = {}
    out = run_case(_case39(tmp_path, backend), on_ready=lambda s, _p: got.__setitem__("s", s))
    assert out.status == "CONVERGED", out.message
    u = np.asarray(out.monitors["u"])
    kl, P, gap = 1.0e9, 1.0e5, 0.01
    assert u[3] == pytest.approx(P / (K1 + kl), rel=1e-9)            # the end of the locked step
    u2 = (P - FY + K2 * UY + KS * gap) / (K2 + KS)
    assert u.max() == pytest.approx(u2, rel=1e-9)
    assert u[-1] == pytest.approx(u2 - (FY + K2 * (u2 - UY)) / K1, rel=1e-9)
    active = np.asarray(got["s"].member_active).astype(bool)
    assert active.tolist() == [True, True, False]                    # the lock is gone


def test_a_run_stopped_after_the_lock_is_removed_resumes(tmp_path):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from test_restart_resumes import _same, _split
    d = _case39(tmp_path)
    d.pop("name"); d["output"].pop("path")
    full, half, rest = _split(tmp_path, d, lambda s, stage: s.step_index == 1 and stage >= 5)
    _same(full, rest)


@pytest.mark.parametrize("parts, says", [
    ([{"section": "iso"}, {"section": "stop", "from": "s", "age": 2.0}], "a connector part has none"),
    ([{"section": "iso"}, {"section": "girder"}], "all connectors"),
])
def test_a_wrong_connector_part_is_refused(tmp_path, parts, says):
    d = _isolator_with_stop(tmp_path, "numpy", parts)
    d["steps"][0]["name"] = "s"
    d["sections"]["girder"] = {"type": "beam", "material": "steel", "shape": "general",
                               "area": 0.01, "iy": 1e-4, "iz": 1e-4, "j": 2e-4}
    with pytest.raises(UserError) as e:
        schema.from_dict(d)
    assert e.value.code == "COMPOSITE_SECTION" and says in str(e.value)
