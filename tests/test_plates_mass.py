"""The plates' mass: a plate set off its nodes has its mass on its
mid-surface, its rotations' inertia for the explicit step is scaled (the
modes and the motion keep the true one), and a pressure kept from an earlier
step comes on over the step a plate is born in, as its weight does."""
import sys
from pathlib import Path

import numpy as np
import pytest

from vfife import api, modal
from vfife.assemble import make_solver, _with_element
from vfife.api import run_case
from vfife.io import schema

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_shell_static import _stiffened  # noqa: E402

PLATE_MASS = 7850.0 * 0.02 * 4.0 * 1.0


def _solver(d):
    p = api.prepare_case(d)
    return make_solver(_with_element(p.case, p.element, p.case_path), p.mesh, p.material)


def _dynamic(tmp_path, ri=None, offset=None, T=0.02, nx=8):
    d = _stiffened(tmp_path, "dynamic", nx=nx)
    d["solver"]["total_time"] = T
    if ri is not None:
        d["sections"]["plate"]["rotary_inertia"] = ri
    if offset is not None:
        d["sections"]["plate"]["offset"] = offset
    return d


def test_a_scaled_rotary_inertia_lifts_the_step_and_keeps_the_modes(tmp_path):
    (tmp_path / "p").mkdir(); (tmp_path / "s").mkdir()
    phys, scaled = _solver(_dynamic(tmp_path / "p", "physical")), _solver(_dynamic(tmp_path / "s"))
    assert scaled.dt > 10 * phys.dt                       # 25x on this 20 mm plate
    assert phys.rotary_lift is None and scaled.rotary_lift is not None
    fp = modal.analyse(phys, n_modes=6).frequencies
    fs = modal.analyse(scaled, n_modes=6).frequencies
    np.testing.assert_allclose(fs, fp, rtol=1e-7)      # the tangent's differences


def _numba():
    try:
        from vfife.kernels import numba_shell4
        return numba_shell4.available()
    except Exception:
        return False


@pytest.mark.skipif(not _numba(), reason="numba not installed")
def test_the_scaled_step_moves_as_the_true_one(tmp_path):
    (tmp_path / "p").mkdir(); (tmp_path / "s").mkdir()
    w = {}
    for ri in ("physical", "scaled"):
        d = _dynamic(tmp_path / ri[0], ri, T=0.05, nx=4)
        d["solver"]["backend"] = "numba"
        out = run_case(d)
        assert out.status == "COMPLETED_DYNAMIC", out.message
        w[ri] = np.asarray(out.monitors["w"])
    # the tip under its suddenly applied load, its first swing (a sixth of
    # the 3.3 Hz mode's period): the floored rotations are inertia far above
    # the structure's modes. In the first milliseconds, the plate's own
    # bending waves, the scaled step's tip lags by 10%: the price of the step
    assert w["scaled"][-1] == pytest.approx(w["physical"][-1], rel=0.01)
    assert np.max(np.abs(w["scaled"])) == pytest.approx(np.max(np.abs(w["physical"])), rel=0.01)


def test_a_static_model_s_mass_is_untouched(tmp_path):
    (tmp_path / "p").mkdir(); (tmp_path / "s").mkdir()
    a = _stiffened(tmp_path / "p", "static"); a["sections"]["plate"]["rotary_inertia"] = "physical"
    b = _stiffened(tmp_path / "s", "static")
    sa, sb = _solver(a), _solver(b)
    assert np.array_equal(sa.physical_mass, sb.physical_mass) and sb.rotary_lift is None


@pytest.mark.parametrize("e", [0.2, -0.15])
def test_a_plate_set_off_its_nodes_carries_its_mass_there(tmp_path, e):
    s = _solver(_dynamic(tmp_path, offset=e))
    carried = s.constraint_layer().carried
    assert carried is not None
    nodes, s0, P0 = carried.tables()
    n = np.asarray(s.plate_family.data[0].frame[2], float)          # every plate faces one way
    np.testing.assert_allclose(s0.sum(axis=0), PLATE_MASS * e * n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(P0.sum(axis=0), PLATE_MASS * e ** 2 * (np.eye(3) - np.outer(n, n)),
                               rtol=1e-12, atol=1e-9)
    # without an offset there is nothing carried
    (tmp_path / "z").mkdir()
    assert _solver(_dynamic(tmp_path / "z")).constraint_layer().carried is None


def test_an_offset_plate_s_mass_moves_with_its_mid_surface(tmp_path):
    """The T beam of the offset test (`test_plates`) in vertical bending.
    Its neutral axis is 0.25 m above the nodes, by the plate: lumped on the
    nodes, the plate's mass swung along the span with the nodes' 0.25 m arm
    of every rotation -- kinetic energy the mid-surface, near the neutral
    axis, does not have -- and the mode came out 7% under Euler-Bernoulli's
    f = 1.875^2 / (2 pi) sqrt(EI / (m L^4)). On its mid-surface, 5% under
    (the 1 m flange's shear lag, the rib's own swing)."""
    s = _solver(_dynamic(tmp_path, offset=0.3))

    def vertical(r):
        k = int(np.argmax(np.asarray(r.participation)[:, 2]))
        return float(r.frequencies[k])
    f_mid = vertical(modal.analyse(s, n_modes=6))
    s.constraint_layer().carried = None
    f_nodes = vertical(modal.analyse(s, n_modes=6))
    Ab, Ib, Ap, Ip, e = 4e-3, 8e-6, 0.02, 0.02 ** 3 / 12, 0.3
    y = Ap * e / (Ap + Ab)
    EI = 2.0e11 * (Ib + Ab * y ** 2 + Ip + Ap * (e - y) ** 2)
    f_eb = 1.875 ** 2 / (2 * np.pi) * np.sqrt(EI / (7850.0 * (Ab + Ap) * 4.0 ** 4))
    assert f_nodes < f_mid < f_eb
    assert f_mid == pytest.approx(f_eb, rel=0.06)


def test_a_kept_pressure_comes_on_over_the_step_its_plate_is_born_in(tmp_path):
    d = _stiffened(tmp_path, "static")
    d["loads"] = []
    d["steps"] = [{"name": "rib", "load_steps": 2,
                   "loads": [{"region": "plate", "pressure": 1.0e3, "keep": True}]},
                  {"name": "deck", "activate": ["plate"], "load_steps": 4}]
    d["output"]["monitors"]["R"] = {"kind": "reaction", "region": "root", "dof": "z"}
    out = run_case(d)
    assert out.converged, out.message
    R = np.abs(np.asarray(out.monitors["R"]))
    assert R[1] == pytest.approx(0.0, abs=1e-6)          # no plate, no pressure
    # over the step, not at once
    assert 0.0 < R[2] < R[3] < R[-1] and R[-1] == pytest.approx(1.0e3 * 4.0, rel=1e-6)


def test_rotary_inertia_is_a_frame_model_s_plates_alone(tmp_path):
    d = _stiffened(tmp_path, "static")
    d["sections"]["plate"]["rotary_inertia"] = "sideways"
    with pytest.raises(Exception):
        schema.from_dict(d)
