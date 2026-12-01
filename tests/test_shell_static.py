"""Shells under Newton statics: `solver.mode: static` on shell4 and
shell_line models. The implicit solver needs only the internal force and a
colouring of the nodes in which no two nodes of one colour share an
element; it coloured by each element's first two nodes, which for a shell
put two corners of one plate in one colour. The tangent is now coloured by
every corner, and the shell models take `static`."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from vfife.api import run_case
from vfife.implicit import element_nodes, node_colours
from vfife.io import gmsh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mshwrite import write22  # noqa: E402


def _case10(tmp_path, mode):
    d = yaml.safe_load((ROOT / "cases" / "case_10_clamped_square_shell.yaml").read_text(encoding="utf-8"))
    d["mesh"]["path"] = str(ROOT / "cases" / d["mesh"]["path"])
    d["solver"]["mode"] = mode
    d["output"] = {"path": str(tmp_path / f"c10_{mode}.h5"), "monitors": d["output"]["monitors"]}
    return d


def test_no_two_corners_of_a_shell_share_a_colour():
    mesh, _ = gmsh.read(str(ROOT / "benchmarks" / "assets" / "clamped_square_shell4_v22.msh"))
    rows = element_nodes(mesh)
    assert rows.shape[1] == 4
    groups, _nbr = node_colours(rows, len(mesh.nodes))
    colour = np.empty(len(mesh.nodes), int)
    for k, g in enumerate(groups):
        colour[g] = k
    for r in rows:
        assert len(set(colour[r])) == 4


def test_a_clamped_plate_under_newton_is_the_plate_under_relaxation(tmp_path):
    got = {}
    for mode in ("static", "relaxation"):
        out = run_case(_case10(tmp_path, mode))
        assert out.status == "CONVERGED", out.message
        got[mode] = np.asarray(out.monitors["centre_w"])[-1]
    assert got["static"] == pytest.approx(got["relaxation"], rel=1e-5)
    # the classical clamped-plate value, within what case 10 claims (2.73%)
    assert abs(got["static"]) == pytest.approx(6.8796e-5, rel=0.03)


def _stiffened(tmp_path, mode, nx=8, ny=2, lx=4.0, ly=1.0):
    """A cantilever plate with a rib along its centre line: shell_line."""
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    nodes = [(float(x), float(y), 0.0) for y in ys for x in xs]
    nid = lambda i, j: j * (nx + 1) + i + 1
    mid = ny // 2
    elems = [(3, 1, [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]) for j in range(ny) for i in range(nx)]
    elems += [(1, 2, [nid(i, mid), nid(i + 1, mid)]) for i in range(nx)]
    elems += [(1, 3, [nid(0, j), nid(0, j + 1)]) for j in range(ny)]
    elems += [(15, 4, [nid(nx, mid)])]
    write22(str(tmp_path / "s.msh"), nodes, elems, [(2, 1, "plate"), (1, 2, "rib"), (1, 3, "root"), (0, 4, "tip")])
    return {
        "version": 1, "name": f"stiffened_{mode}", "units": {"length": "m", "force": "N", "stress": "Pa"},
        "mesh": {"type": "gmsh", "path": str(tmp_path / "s.msh")},
        "materials": {"steel": {"type": "linear_elastic", "E": 2.0e11, "nu": 0.3, "rho": 7850.0}},
        "sections": {"plate": {"type": "shell", "material": "steel", "thickness": 0.02},
                     "rib": {"type": "beam", "material": "steel", "shape": "general",
                             "area": 4e-3, "iy": 8e-6, "iz": 8e-6, "j": 1e-6}},
        "assign": [{"region": "plate", "section": "plate"},
                   {"region": "rib", "section": "rib", "orientation": [0, 1, 0]}],
        "constraints": [{"region": "root", "dofs": [1, 1, 1, 1, 1, 1]}],
        "loads": [{"region": "tip", "vector": [0, 0, -3.0e3]}],
        "solver": {"mode": mode, "backend": "numpy", "tolerance": 1e-7},
        "output": {"path": str(tmp_path / f"s_{mode}.h5"),
                   "monitors": {"w": {"kind": "displacement", "region": "tip", "dof": "z"}}},
    }


def test_a_stiffened_plate_under_newton_is_its_linear_solution_at_a_small_load(tmp_path):
    """shell_line: the plate and its rib share every node. At a deflection of
    1% of the span the geometric nonlinearity is of the order of (w/L)^2, so
    Newton must give the solution of the model's own reference stiffness
    (assembled from both halves) to about 1e-4."""
    import scipy.sparse.linalg as spla
    got = {}
    out = run_case(_stiffened(tmp_path, "static"), on_ready=lambda s, _p: got.__setitem__("s", s))
    assert out.status == "CONVERGED", out.message
    s = got["s"]
    assert type(s).__name__ == "MixedStructuralSolver" and s.plate_family is not None   # plates in the frame model
    w = np.asarray(out.monitors["w"])[-1]
    free = ~s.held_dofs()
    f = np.zeros(s.ndof)
    tip = s.region_nodes("tip")
    f[s.dofs.node_dofs(tip, ["uz"]).ravel()] = -3.0e3
    K = s.K.tocsc()[free][:, free]
    u = np.zeros(s.ndof)
    u[free] = spla.spsolve(K, f[free])
    w_lin = u[s.dofs.node_dofs(tip, ["uz"]).ravel()][0]
    assert w == pytest.approx(w_lin, rel=1e-3)
    # the rib and the plate together: stiffer than the rib alone (-0.04 m)
    assert -0.04 < w < -0.03
