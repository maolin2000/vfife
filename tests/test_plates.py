"""Plates in a frame model: the shells as a family.

A shell section beside line sections is not a `shell_line` model (the
shell solver carrying the members as a passenger) but the frame model with a
fourth family, its plates (core/plates): the frame solver, its members'
steps and laws whole, and the plates' force, stiffness and mass added."""
import sys
from pathlib import Path

import numpy as np
import pytest

from vfife.api import run_case
from vfife.io import schema

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_shell_static import _stiffened  # noqa: E402


def _numba():
    try:
        from vfife.kernels import numba_shell4
        return numba_shell4.available()
    except Exception:
        return False


def _run(d):
    got = {}
    out = run_case(d, on_ready=lambda s, _p: got.__setitem__("s", s))
    assert out.status in ("CONVERGED", "COMPLETED_DYNAMIC"), out.message
    return out, got["s"]


def test_a_shell_section_beside_line_sections_lowers_to_plates(tmp_path):
    case = schema.from_dict(_stiffened(tmp_path, "static"))
    assert case.element.type == "mixed_line"
    (g,) = case.element.plates
    assert g["region"] == "plate" and g["thickness"] == 0.02 and g["formulation"] == "mitc4"
    assert [m.region for m in case.members] == ["rib"]


@pytest.mark.skipif(not _numba(), reason="numba not installed")
def test_the_plates_are_the_same_under_numpy_and_numba(tmp_path):
    w = {}
    for be in ("numpy", "numba"):
        d = _stiffened(tmp_path / be, "static") if (tmp_path / be).mkdir() is None else None
        d["solver"]["backend"] = be
        out, s = _run(d)
        assert type(s).__name__ == "MixedStructuralSolver" and s.plate_family is not None
        w[be] = np.asarray(out.monitors["w"])
    assert np.allclose(w["numba"], w["numpy"], rtol=1e-10, atol=0)


def _reaction_z(tmp_path, loads, name):
    d = _stiffened(tmp_path, "static")
    d["name"] = name
    d["loads"] = loads
    d["output"]["monitors"] = {"R": {"kind": "reaction", "region": "root", "dof": "z"}}
    out, s = _run(d)
    return float(np.asarray(out.monitors["R"])[-1]), s


def test_the_plates_weigh_their_rho_t_a(tmp_path):
    R, s = _reaction_z(tmp_path, [{"region": "all", "gravity": [0, 0, -9.80665]}], "g")
    plate = 7850.0 * 0.02 * 4.0 * 1.0 * 9.80665
    rib = 7850.0 * 4e-3 * 4.0 * 9.80665
    assert R == pytest.approx(plate + rib, rel=1e-9)
    # and its mass is the plate's lumped rho t A / 4 on the corners' translations
    assert s.dofs.field(s.physical_mass, ["ux"]).sum() == pytest.approx((plate + rib) / 9.80665, rel=1e-12)


def test_a_pressure_on_the_plates_is_carried_to_the_supports(tmp_path):
    R, _s = _reaction_z(tmp_path, [{"region": "plate", "pressure": 1.0e3}], "p")
    # the pressure pushes against the face's normal; whichever way the quads
    # face, the reaction is p A
    assert abs(R) == pytest.approx(1.0e3 * 4.0, rel=1e-9)


def _two_groups(tmp_path, t_near, t_far, nx=8, ny=2, lx=4.0, ly=1.0):
    """The stiffened plate with its near and far halves two plate groups."""
    from mshwrite import write22
    d = _stiffened(tmp_path, "static", nx, ny, lx, ly)
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    nodes = [(float(x), float(y), 0.0) for y in ys for x in xs]
    nid = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    mid = ny // 2
    elems = [(3, 1 if i < nx // 2 else 5, [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
             for j in range(ny) for i in range(nx)]
    elems += [(1, 2, [nid(i, mid), nid(i + 1, mid)]) for i in range(nx)]
    elems += [(1, 3, [nid(0, j), nid(0, j + 1)]) for j in range(ny)]
    elems += [(15, 4, [nid(nx, mid)])]
    write22(str(tmp_path / "s.msh"), nodes, elems,
            [(2, 1, "near"), (2, 5, "far"), (1, 2, "rib"), (1, 3, "root"), (0, 4, "tip")])
    d["sections"]["near"] = {"type": "shell", "material": "steel", "thickness": t_near}
    d["sections"]["far"] = {"type": "shell", "material": "steel", "thickness": t_far}
    d["sections"].pop("plate")
    d["assign"] = [{"region": "near", "section": "near"}, {"region": "far", "section": "far"}] + d["assign"][1:]
    return d


def test_two_plate_groups_take_their_own_thickness(tmp_path):
    """The plate as two groups, both 20 mm, is the one-group model to
    round-off; with its root half 40 mm it is stiffer, and its weight is the
    two halves'."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir(); (tmp_path / "c").mkdir()
    w0 = np.asarray(_run(_stiffened(tmp_path / "a", "static"))[0].monitors["w"])[-1]
    out, s = _run(_two_groups(tmp_path / "b", 0.02, 0.02))
    assert np.asarray(out.monitors["w"])[-1] == pytest.approx(w0, rel=1e-12)
    out, s = _run(_two_groups(tmp_path / "c", 0.04, 0.02))
    assert abs(np.asarray(out.monitors["w"])[-1]) < 0.9 * abs(w0)
    assert sorted(set(s.plate_family.thickness)) == [0.02, 0.04]


def test_plates_and_their_members_are_one_static_model_with_steps(tmp_path):
    """What shell_line could not do: an analysis step. The rib is built in a
    second step, stress-free under the plate's own deflection: the tip load
    of the first step is carried by the plate alone."""
    d = _stiffened(tmp_path, "static")
    d["loads"] = []
    tip = {"region": "tip", "vector": [0, 0, -3.0e3], "keep": True}
    d["steps"] = [{"name": "plate", "loads": [tip], "load_steps": 2},
                  {"name": "rib", "activate": ["rib"], "load_steps": 2}]
    out, s = _run(d)
    w = np.asarray(out.monitors["w"])
    # the rib born under the load carries none of it: the tip stays where the plate put it
    assert w[-1] == pytest.approx(w[1], rel=1e-6)
    assert abs(w[1]) > 1.5 * 0.0367            # the plate alone is softer than plate + rib


def _steps_case(tmp_path, steps, loads=()):
    d = _stiffened(tmp_path, "static")
    d["loads"] = list(loads)
    d["steps"] = steps
    d["output"]["monitors"]["R"] = {"kind": "reaction", "region": "root", "dof": "z"}
    return d


TIP = {"region": "tip", "vector": [0, 0, -3.0e3], "keep": True}


def test_a_member_removed_hands_its_force_to_the_plate(tmp_path):
    """Plate and rib loaded, then the rib removed: the plate carries the
    load alone, where a plate loaded alone ends (an elastic model's answer
    does not depend on the path)."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    out, _s = _run(_steps_case(tmp_path / "a", [{"name": "load", "loads": [TIP], "load_steps": 2},
                                                 {"name": "cut", "deactivate": ["rib"], "load_steps": 4}]))
    alone, _s = _run(_steps_case(tmp_path / "b", [{"name": "load", "loads": [TIP], "load_steps": 2},
                                                   {"name": "rib", "activate": ["rib"], "load_steps": 1}]))
    w, w_alone = np.asarray(out.monitors["w"]), np.asarray(alone.monitors["w"])
    assert w[1] == pytest.approx(-0.0367182, rel=1e-5)               # plate and rib
    assert w[-1] == pytest.approx(w_alone[1], rel=1e-6)              # the plate alone


def test_a_plate_removed_and_its_weight_with_it(tmp_path):
    """Under gravity, the plate removed: its weight leaves the supports."""
    g = {"region": "all", "gravity": [0, 0, -9.80665], "keep": True}
    out, s = _run(_steps_case(tmp_path, [{"name": "dead", "loads": [g], "load_steps": 2},
                                         {"name": "cut", "deactivate": ["plate"], "load_steps": 4}]))
    R = np.asarray(out.monitors["R"])
    plate, rib = 7850.0 * 0.02 * 4.0 * 9.80665, 7850.0 * 4e-3 * 4.0 * 9.80665
    assert R[1] == pytest.approx(plate + rib, rel=1e-9)
    assert R[-1] == pytest.approx(rib, rel=1e-6)
    assert not s.plate_family.built.any()


def test_a_plate_born_under_gravity_brings_its_weight_with_it(tmp_path):
    g = {"region": "all", "gravity": [0, 0, -9.80665], "keep": True}
    out, s = _run(_steps_case(tmp_path, [{"name": "rib", "loads": [g], "load_steps": 2},
                                         {"name": "deck", "activate": ["plate"], "load_steps": 4}]))
    R = np.asarray(out.monitors["R"])
    plate, rib = 7850.0 * 0.02 * 4.0 * 9.80665, 7850.0 * 4e-3 * 4.0 * 9.80665
    assert R[1] == pytest.approx(rib, rel=1e-9)
    # over the step, not at once (Abaqus' reactivation)
    assert R[2] < R[-1] and R[-1] == pytest.approx(plate + rib, rel=1e-6)


def test_a_run_stopped_after_a_plate_is_removed_resumes(tmp_path):
    from test_restart_resumes import _same, _split
    d = _steps_case(tmp_path, [{"name": "load", "loads": [TIP], "load_steps": 2},
                               {"name": "cut", "deactivate": ["rib"], "load_steps": 4},
                               {"name": "back", "activate": ["rib"], "load_steps": 2}])
    d.pop("name"); d["output"].pop("path")
    full, half, rest = _split(tmp_path, d, lambda s, stage: s.step_index == 1 and stage >= 2)
    _same(full, rest)


@pytest.mark.skipif(not _numba(), reason="numba not installed")
def test_the_tangent_from_the_members_and_plates_is_the_whole_forces(tmp_path, monkeypatch):
    """Newton's tangent from the members and plates that feel each nudge:
    the whole force's to round-off, at every tangent of a run whose
    steps build and remove."""
    from test_tangent_members import _both
    d = _steps_case(tmp_path, [{"name": "load", "loads": [TIP], "load_steps": 2},
                               {"name": "cut", "deactivate": ["rib"], "load_steps": 2},
                               {"name": "back", "activate": ["rib"], "load_steps": 2}])
    d["solver"]["backend"] = "numba"
    s, worst, n = _both(d, monkeypatch)
    assert s.tangent_picks(s.static_newton.groups) is not None
    assert n >= 3 and worst < 1e-10


@pytest.mark.parametrize("e", [0.2, -0.2])
def test_a_plate_set_off_its_nodes_is_the_eccentric_t_beam(tmp_path, e):
    """`offset` puts the plate's mid-surface e above (below) its nodes on rigid
    arms: with the rib, a T beam whose stiffness is the parallel-axis one,
    E (I_b + A_b y^2 + I_p + A_p (e - y)^2) about the composite centroid y --
    sixteen times the plate and rib on one plane. The plate's nu is 0, so it
    is a beam's flange (within 1.5%: shear and shear lag)."""
    d = _stiffened(tmp_path, "static")
    d["materials"]["flange"] = {"type": "linear_elastic", "E": 2.0e11, "nu": 0.0, "rho": 7850.0}
    d["sections"]["plate"].update(material="flange", offset=e)
    out, _s = _run(d)
    Ab, Ib, Ap, Ip = 4e-3, 8e-6, 0.02, 0.02 ** 3 / 12
    y = Ap * e / (Ap + Ab)
    EI = 2.0e11 * (Ib + Ab * y ** 2 + Ip + Ap * (e - y) ** 2)
    assert np.asarray(out.monitors["w"])[-1] == pytest.approx(-3.0e3 * 4.0 ** 3 / (3 * EI), rel=0.015)


def test_an_offset_is_refused_where_it_means_nothing(tmp_path):
    d = _stiffened(tmp_path, "static")
    d["sections"]["plate"].update(offset=0.1, formulation="selective")
    with pytest.raises(Exception, match="MITC4"):
        schema.from_dict(d)


def test_a_deck_born_on_its_girder_is_on_the_girder_s_tangent(tmp_path):
    """case_40: the deck's corners off the girder, dormant while it bent, are
    carried rigidly by the girder nodes they are reached from; the deck is born
    stress-free there and the tip does not move."""
    import yaml
    root = Path(__file__).resolve().parents[1]
    d = yaml.safe_load((root / "cases" / "case_40_deck_on_girder.yaml").read_text(encoding="utf-8"))
    d["mesh"]["path"] = str(root / "cases" / d["mesh"]["path"])
    d["output"]["path"] = str(tmp_path / "c40.h5")
    out, s = _run(d)
    w = np.asarray(out.monitors["w"])
    assert w[1] == pytest.approx(-1.0e3 * 4.0 ** 3 / (3 * 2.0e11 * 8e-6), rel=1e-4)
    assert w[3] == pytest.approx(w[1], rel=1e-8)                     # born on the tangent: nothing moves
    # born on a bent girder: each plate's reference is its shape at birth
    assert np.abs(s.plate_family.birth).max() > 0.0
