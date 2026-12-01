"""The MITC4 shell: `formulation: mitc4`, the default shell4.

Bending 2x2; transverse shear by Dvorkin and Bathe's MITC4; membrane 2x2
with Simo and Rifai's four enhanced modes; Hughes and Brezzi's drilling
penalty at one point. Checked here on the assembled linear stiffness
against closed forms and MacNeal and Harder's (1985) standard problems, with
the selective element beside it where it is known to fail (bending too
stiff with the aspect ratio; shear locking on distorted thin meshes)."""
import numpy as np
import pytest
import scipy.sparse.linalg as spla

from vfife.base.rotations import exp_map
from vfife.core.mesh import Mesh
from vfife.core.shell_solver import ShellSolver
from vfife.elements import shell
from vfife.materials import create


def _solver(nodes, quads, E, nu, t, formulation="mitc4", backend="numpy"):
    p = {"element": {"type": "shell4", "formulation": formulation, "thickness": t, "shear_correction": 5 / 6,
                     "drilling_factor": 1.0, "hourglass_coeff": .1, "warpage_tolerance": .05},
         "solver": {"backend": backend, "mode": "relaxation", "n_steps": 10, "damping": {"type": "kinetic"},
                    "tolerance": 1e-5, "kinetic_tolerance": 1e-10},
         "constraints": [], "loads": [], "regions": {}, "output": {"monitors": {}}}
    m = Mesh(np.asarray(nodes, float), np.asarray(quads, np.int32), {"all": np.arange(len(nodes))})
    return ShellSolver(p, m, create("linear_elastic", E=E, nu=nu, rho=1.0))


def _solve(s, held, f, prescribed=None):
    K = s.K.tocsc()
    h = np.asarray(held).ravel()
    u = np.zeros(s.ndof)
    if prescribed is not None:
        u[h] = np.asarray(prescribed).ravel()[h]
    free = ~h
    u[free] = spla.spsolve(K[free][:, free], np.asarray(f, float).ravel()[free] - K[free][:, h] @ u[h])
    return u.reshape(-1, 6)


def _grid(nx, ny, lx, ly, jitter=0.0, seed=0):
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    nodes = np.array([[x, y, 0.0] for y in ys for x in xs])
    rng = np.random.default_rng(seed)
    for j in range(1, ny):
        for i in range(1, nx):
            k = j * (nx + 1) + i
            nodes[k, :2] += rng.uniform(-jitter, jitter, 2) * (lx / nx, ly / ny)
    nid = lambda i, j: j * (nx + 1) + i
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(ny) for i in range(nx)]
    return nodes, quads, nid


# ----------------------------------------------------------------- the element

DISTORTED = np.array([[0., 0, 0], [2.0, 0.1, 0], [2.3, 1.1, 0], [-0.1, 0.8, 0]])


def test_exactly_six_rigid_modes_on_a_distorted_element():
    w = np.linalg.eigvalsh(shell.precompute(DISTORTED, 2.1e11, .3, .01, formulation="mitc4").stiffness)
    assert int((np.abs(w) < 1e-9 * w.max()).sum()) == 6
    assert w[6] > 1e-7 * w.max()


def test_the_stiffness_does_not_depend_on_which_corner_is_first():
    """The element's own axes start at its first node: the deformation energy
    of one global displacement must not."""
    rng = np.random.default_rng(1)
    u = rng.normal(size=(4, 6)) * 1e-3
    energies = []
    for k in range(4):
        order = np.roll(np.arange(4), -k)
        d = shell.precompute(DISTORTED[order], 2.1e11, .3, .01, formulation="mitc4")
        q = np.zeros((4, 6))
        q[:, :3] = (d.frame @ u[order, :3].T).T
        q[:, 3:] = (d.frame @ u[order, 3:].T).T
        energies.append(q.ravel() @ d.stiffness @ q.ravel())
    assert np.ptp(energies) < 1e-12 * max(energies)


P = np.array([[0, 0], [.24, 0], [.24, .12], [0, .12], [.04, .02], [.18, .03], [.16, .08], [.08, .08]], float)
PATCH = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]]


def _patch(form, kind):
    nodes = np.column_stack([P, np.zeros(8)])
    s = _solver(nodes, PATCH, 1e6, .25, .001, form)
    x, y = P[:, 0], P[:, 1]
    U = np.zeros((8, 6))
    held = np.zeros((8, 6), bool)
    held[:4] = True
    if kind == "membrane":
        U[:, 0] = 1e-3 * (x + y / 2); U[:, 1] = 1e-3 * (y + x / 2)
        held[4:, 2:] = True
    else:
        # w quadratic, the rotations its slopes: constant curvature, no shear
        U[:, 2] = 1e-3 * (x * x + x * y + y * y) / 2
        U[:, 4] = -1e-3 * (x + y / 2); U[:, 3] = 1e-3 * (y + x / 2)
        held[4:, :2] = True; held[4:, 5] = True
    u = _solve(s, held, np.zeros((8, 6)), U)
    return np.abs(u[4:] - U[4:]).max() / np.abs(U).max()


@pytest.mark.parametrize("kind", ["membrane", "bending"])
def test_macneal_harders_patch_is_exact(kind):
    assert _patch("mitc4", kind) < 1e-9
    if kind == "bending":
        assert _patch("selective", kind) > 0.1          # the selective element fails it


# ------------------------------------------------------------ plates and beams

def _strip(form, aspect, t=0.01):
    """A cantilever strip one element wide (nu = 0), an end moment: the tip
    rotation is M L / (E I) whatever the element's aspect ratio."""
    E, b, n = 2e11, 1.0, 10
    L = n * aspect * b
    nodes, quads, nid = _grid(n, 1, L, b)
    s = _solver(nodes, quads, E, 0.0, t, form)
    held = np.zeros((len(nodes), 6), bool); held[[nid(0, 0), nid(0, 1)]] = True
    f = np.zeros((len(nodes), 6)); f[[nid(n, 0), nid(n, 1)], 4] = 0.5
    return _solve(s, held, f)[nid(n, 0), 4] / (L / (E * b * t ** 3 / 12))


def test_pure_bending_is_exact_at_any_aspect_ratio():
    for aspect in (1, 5, 10):
        assert _strip("mitc4", aspect) == pytest.approx(1.0, abs=1e-5)
    # the selective element: 0.965, 0.828 and 0.706
    assert [round(_strip("selective", a), 2) for a in (1, 5, 10)] == [0.96, 0.83, 0.71]


def _clamped(form, jitter, a_t=1000.0, n=16):
    E, nu, a = 2e11, 0.3, 1.0
    t = a / a_t
    nodes, quads, _nid = _grid(n, n, a, a, jitter, seed=3)
    s = _solver(nodes, quads, E, nu, t, form)
    held = np.zeros((len(nodes), 6), bool)
    held[[k for k, (x, y, _z) in enumerate(nodes) if min(x, y, a - x, a - y) < 1e-9]] = True
    f = np.zeros((len(nodes), 6))
    for c in quads:
        x = nodes[c]
        f[c, 2] += 0.5 * abs(np.cross(x[2] - x[0], x[3] - x[1])[2]) / 4
    u = _solve(s, held, f)
    centre = np.argmin(np.linalg.norm(nodes[:, :2] - 0.5, axis=1))
    return u[centre, 2] / (0.00126 * a ** 4 / (E * t ** 3 / (12 * (1 - nu ** 2))))


def test_a_thin_clamped_plate_does_not_lock_on_a_distorted_mesh():
    """a/t = 1000, interior nodes moved up to 0.2 of the spacing: 0.27-0.66
    with the selective element."""
    assert _clamped("mitc4", 0.0) == pytest.approx(1.0, abs=0.005)
    assert _clamped("mitc4", 0.2) == pytest.approx(1.0, abs=0.01)
    assert _clamped("selective", 0.2) < 0.7


def _cantilever(form, shape, load):
    """MacNeal and Harder's straight cantilever: 6 x 0.2 x 0.1, six elements,
    a unit tip shear; the beam's deflections 0.1081 in plane, 0.4321 out."""
    n, b = 6, 0.2
    bot = np.arange(n + 1, dtype=float)
    top = bot.copy()
    for i in range(1, n):
        top[i] += b if shape == "parallelogram" else (b if i % 2 else -b) if shape == "trapezoid" else 0.0
    nodes = np.array([[x, 0, 0] for x in bot] + [[x, b, 0] for x in top])
    quads = [[i, i + 1, n + 2 + i, n + 1 + i] for i in range(n)]
    s = _solver(nodes, quads, 1e7, 0.3, 0.1, form)
    held = np.zeros((len(nodes), 6), bool); held[[0, n + 1]] = True
    comp = 1 if load == "in" else 2
    f = np.zeros((len(nodes), 6)); f[[n, 2 * n + 1], comp] = 0.5
    return _solve(s, held, f)[[n, 2 * n + 1], comp].mean() / (0.1081 if load == "in" else 0.4321)


def test_macneal_harders_cantilever():
    # in plane: the enhanced membrane on rectangles and parallelograms; a
    # trapezoid stiffens every four-node membrane (recorded, not promised)
    assert _cantilever("mitc4", "rect", "in") == pytest.approx(0.99, abs=0.01)
    assert _cantilever("mitc4", "parallelogram", "in") > 0.55
    assert _cantilever("selective", "rect", "in") < 0.1
    for shape in ("rect", "trapezoid", "parallelogram"):
        assert _cantilever("mitc4", shape, "out") > 0.95


# ---------------------------------------------------------------------- shells

def _cylinder(nx, nt, lx, R, th1):
    nodes = np.array([[lx * i / nx, R * np.sin(th1 * j / nt), R * np.cos(th1 * j / nt)]
                      for j in range(nt + 1) for i in range(nx + 1)])
    nid = lambda i, j: j * (nx + 1) + i
    return nodes, [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(nt) for i in range(nx)], nid


def test_scordelis_lo_roof():
    """A quarter, 16 x 16: the free edge's midspan deflection 0.3024."""
    n = 16
    nodes, quads, nid = _cylinder(n, n, 25.0, 25.0, np.radians(40))
    s = _solver(nodes, quads, 4.32e8, 0.0, 0.25)
    held = np.zeros((len(nodes), 6), bool)
    for j in range(n + 1):
        held[nid(0, j), [0, 4, 5]] = True
        held[nid(n, j), [1, 2, 3]] = True
    for i in range(n + 1):
        held[nid(i, 0), [1, 3, 5]] = True
    f = np.zeros((len(nodes), 6))
    for c in quads:
        x = nodes[c]
        f[c, 2] -= 90.0 * 0.5 * np.linalg.norm(np.cross(x[2] - x[0], x[3] - x[1])) / 4
    assert -_solve(s, held, f)[nid(0, n), 2] == pytest.approx(0.3024, rel=0.01)


def test_pinched_cylinder_with_diaphragms():
    """An eighth, 32 x 32: the load point's deflection 1.8248e-5 P."""
    n = 32
    nodes, quads, nid = _cylinder(n, n, 300.0, 300.0, np.pi / 2)
    s = _solver(nodes, quads, 3e6, 0.3, 3.0)
    held = np.zeros((len(nodes), 6), bool)
    for j in range(n + 1):
        held[nid(0, j), [0, 4, 5]] = True
        held[nid(n, j), [1, 2, 3]] = True
    for i in range(n + 1):
        held[nid(i, 0), [1, 3, 5]] = True
        held[nid(i, n), [2, 3, 4]] = True
    f = np.zeros((len(nodes), 6)); f[nid(0, 0), 2] = -0.25
    assert -_solve(s, held, f)[nid(0, 0), 2] == pytest.approx(1.8248e-5, rel=0.02)


# --------------------------------------------------------- the solver's paths

def _turned_state(s, seed=0, angle=1.3):
    """A finite rigid rotation of the whole plate plus a small smooth field."""
    axis = np.array([0.3, -0.5, 0.8]); axis /= np.linalg.norm(axis)
    R = exp_map((angle * axis)[None])[0]
    x0 = s.mesh.nodes
    q = s.q.reshape(-1, 6)
    q[:, :3] = x0 @ R.T - x0
    rng = np.random.default_rng(seed)
    bowl = 1e-4 * (x0[:, 0] ** 2 + 0.5 * x0[:, 1] ** 2)
    q[:, :3] += (R @ np.array([0, 0, 1.0]))[None] * bowl[:, None]
    s.orient[:] = R
    return R


def test_a_rigid_rotation_leaves_no_force():
    nodes, quads, _ = _grid(4, 3, 2.0, 1.0, 0.2, seed=2)
    s = _solver(nodes, quads, 2.1e11, .3, .01)
    axis = np.array([0.2, 0.9, -0.4]); axis /= np.linalg.norm(axis)
    R = exp_map((2.0 * axis)[None])[0]
    s.q.reshape(-1, 6)[:, :3] = nodes @ R.T - nodes
    s.orient[:] = R
    f, _res = s.internal_force()
    assert np.abs(f).max() < 1e-6 * 2.1e11 * 0.01 * 1e-6


def test_numba_and_numpy_give_the_same_force():
    pytest.importorskip("numba")
    nodes, quads, _ = _grid(5, 4, 2.0, 1.0, 0.15, seed=4)
    got = []
    for backend in ("numpy", "numba"):
        s = _solver(nodes, quads, 2.1e11, .3, .01, backend=backend)
        _turned_state(s)
        f, res = s.internal_force()
        got.append((f, res))
    scale = np.abs(got[0][0]).max()
    assert np.abs(got[0][0] - got[1][0]).max() < 1e-9 * scale
    assert np.abs(got[0][1] - got[1][1]).max() < 1e-9 * np.abs(got[0][1]).max()


def test_hourglass_coeff_is_the_selective_shells():
    from vfife.io.model import InputCase
    with pytest.raises(ValueError, match="hourglass_coeff is the selective"):
        InputCase(materials={"s": {"type": "linear_elastic", "E": 2e11, "nu": .3, "rho": 7850}},
                  sections={"p": {"type": "shell", "material": "s", "thickness": .01, "hourglass_coeff": .1}},
                  assign=[{"region": "all", "section": "p"}]).lower()
    low = InputCase(materials={"s": {"type": "linear_elastic", "E": 2e11, "nu": .3, "rho": 7850}},
                    sections={"p": {"type": "shell", "material": "s", "thickness": .01}},
                    assign=[{"region": "all", "section": "p"}]).lower()
    assert low["element"]["formulation"] == "mitc4"


def _twisted(form="mitc4", nx=12, ny=2):
    L, W = 12.0, 1.1
    nodes = np.array([[L * i / nx, (-W / 2 + W * j / ny) * np.cos(np.pi / 2 * i / nx),
                       (-W / 2 + W * j / ny) * np.sin(np.pi / 2 * i / nx)]
                      for i in range(nx + 1) for j in range(ny + 1)])
    nid = lambda i, j: i * (ny + 1) + j
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for i in range(nx) for j in range(ny)]
    return nodes, quads, [nid(0, j) for j in range(ny + 1)], [nid(nx, j) for j in range(ny + 1)]


@pytest.mark.parametrize("comp, ref", [(1, 0.001754), (2, 0.005424)])
def test_macneal_harders_twisted_beam(comp, ref):
    """Every face warped (90 degrees over twelve elements): the corners are
    off each flat element's plane, and Taylor's correction gives the forces
    their lever. Without it, 0.56 and 0.42 of the reference."""
    nodes, quads, root, tip = _twisted()
    s = _solver(nodes, quads, 29e6, 0.22, 0.32)
    held = np.zeros((len(nodes), 6), bool); held[root] = True
    f = np.zeros((len(nodes), 6)); f[tip, comp] = 1.0 / len(tip)
    assert _solve(s, held, f)[tip, comp].mean() == pytest.approx(ref, rel=0.01)


def test_a_warped_mesh_turned_rigidly_carries_no_force():
    nodes, quads, _root, _tip = _twisted()
    s = _solver(nodes, quads, 29e6, 0.22, 0.32)
    axis = np.array([0.6, 0.2, -0.7]); axis /= np.linalg.norm(axis)
    R = exp_map((1.7 * axis)[None])[0]
    s.q.reshape(-1, 6)[:, :3] = nodes @ R.T - nodes
    s.orient[:] = R
    f, _res = s.internal_force()
    K_scale = np.abs(s.K).max()
    assert np.abs(f).max() < 1e-9 * K_scale


def test_pinched_hemisphere():
    """A quarter with an 18-degree hole, 16 x 16 doubly curved (warped)
    faces: the load point's deflection 0.094."""
    n, R = 16, 10.0
    nodes = np.array([[R * np.cos(p) * np.cos(t), R * np.cos(p) * np.sin(t), R * np.sin(p)]
                      for p in np.radians(np.linspace(0, 72, n + 1)) for t in np.radians(np.linspace(0, 90, n + 1))])
    nid = lambda i, j: j * (n + 1) + i
    quads = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for j in range(n) for i in range(n)]
    s = _solver(nodes, quads, 6.825e7, 0.3, 0.04)
    held = np.zeros((len(nodes), 6), bool)
    for j in range(n + 1):
        held[nid(0, j), [1, 3, 5]] = True
        held[nid(n, j), [0, 4, 5]] = True
    held[nid(0, 0), 2] = True
    f = np.zeros((len(nodes), 6)); f[nid(0, 0), 0] = 1.0; f[nid(n, 0), 1] = -1.0
    assert _solve(s, held, f)[nid(0, 0), 0] == pytest.approx(0.094, rel=0.02)


def test_the_resultants_are_written_in_axes_that_do_not_depend_on_the_node_order():
    """The element's own x runs from its first node, so in its own axes mx
    and my would swap when a plate's nodes are listed from another corner.
    Written in global X projected on the plate, they do not."""
    nodes, quads, _ = _grid(4, 3, 2.0, 1.0, 0.15, seed=6)
    fields = []
    for shift in (0, 1, 2):
        rolled = [list(np.roll(c, -shift)) for c in quads]
        s = _solver(nodes, rolled, 2.1e11, .3, .01)
        x0 = s.mesh.nodes
        q = s.q.reshape(-1, 6)
        # a bowl and a twist, and an in-plane shear, small: what differs with
        # the element's own axes is of the second order in them
        q[:, 2] = 1e-7 * (x0[:, 0] ** 2 + 0.3 * x0[:, 0] * x0[:, 1])
        q[:, 4] = -1e-7 * (2 * x0[:, 0] + 0.3 * x0[:, 1]); q[:, 3] = 1e-7 * 0.3 * x0[:, 0]
        q[:, 0] = 2e-6 * x0[:, 1] + 1e-6 * x0[:, 0]; q[:, 1] = -1e-6 * x0[:, 1]
        s.orient[:] = exp_map(q[:, 3:])            # a node's rotation is its triad
        _f, actions = s.internal_force()
        fields.append(s.nodal_fields(actions))
    for name in ("membrane_x", "membrane_y", "membrane_xy", "moment_x", "moment_y", "moment_xy"):
        ref = fields[0][name]
        for other in fields[1:]:
            assert np.abs(other[name] - ref).max() <= 1e-4 * np.abs(ref).max(), name    # swapped axes: O(1)


@pytest.mark.parametrize("formulation, told", [(None, False), ("mitc4", False), ("selective", True)])
def test_only_the_selective_quad_is_said_to_be_experimental(tmp_path, formulation, told):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mshwrite import write22
    from vfife import api
    write22(tmp_path / "q.msh", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
            [(3, 1, [1, 2, 3, 4]), (1, 2, [1, 2])], [(2, 1, "plate"), (1, 2, "edge")])
    sec = {"type": "shell", "material": "s", "thickness": 0.05}
    if formulation:
        sec["formulation"] = formulation
    d = {"name": "q", "units": {"length": "m", "force": "N", "stress": "Pa"},
         "mesh": {"type": "gmsh", "path": str(tmp_path / "q.msh")},
         "materials": {"s": {"type": "linear_elastic", "E": 2e11, "nu": 0.3, "rho": 7850.0}},
         "sections": {"p": sec}, "assign": [{"region": "all", "section": "p"}],
         "constraints": [{"region": "edge", "dofs": [1] * 6}],
         "loads": [{"region": "plate", "pressure": 1000.0}],
         "solver": {"mode": "static"}}
    prep = api.prepare_case(api.CaseDraft(d, base=tmp_path))
    assert ("SHELL_EXPERIMENTAL" in {i["code"] for i in prep.preflight["issues"]}) == told


def test_the_three_backends_agree_on_warped_faces():
    """The corners' height off the face is MITC4's deformation too (the
    selective element projected it away): numpy, numba and warp keep it the
    same way, on the twisted beam's warped faces, turned and bent."""
    pytest.importorskip("numba")
    nodes, quads, _root, _tip = _twisted()
    got = {}
    for backend in ("numpy", "numba"):
        s = _solver(nodes, quads, 29e6, 0.22, 0.32, backend=backend)
        _turned_state(s, angle=0.9)
        s.q.reshape(-1, 6)[:, 2] += 1e-3 * s.mesh.nodes[:, 0] ** 2 / 144
        got[backend] = s.internal_force()
    scale = np.abs(got["numpy"][0]).max()
    assert np.abs(got["numba"][0] - got["numpy"][0]).max() < 1e-9 * scale
    warp = pytest.importorskip("warp")
    p = _solver(nodes, quads, 29e6, 0.22, 0.32).p.plain()
    p["solver"].update(backend="warp", device="cpu", precision="fp64")
    m = Mesh(np.asarray(nodes, float), np.asarray(quads, np.int32), {"all": np.arange(len(nodes))})
    s = ShellSolver(p, m, create("linear_elastic", E=29e6, nu=0.22, rho=1.0))
    _turned_state(s, angle=0.9)
    s.q.reshape(-1, 6)[:, 2] += 1e-3 * s.mesh.nodes[:, 0] ** 2 / 144
    ws = s.device_shell()
    ws.set_u(s.q, None, s.orient); ws.force_resident(); ws.check_flags()
    assert np.abs(ws.get_F_int() - got["numpy"][0]).max() < 1e-9 * scale
