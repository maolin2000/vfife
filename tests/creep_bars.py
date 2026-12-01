"""Bars that creep, shrink and relax: the small models the creep tests share."""
import copy
import math
import pathlib

import numpy as np

from vfife.api import _with_element, prepare_case
from vfife.cli import make_solver

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAR_MESH = str(ROOT / "benchmarks/assets/creep_bar_8.msh")
# case_29's standard linear solid, phi = 2 (1 - exp(-d / 40 d))
ZENER = {"model": "curve",
         "curve": [[float(d), 2.0 * (1.0 - math.exp(-d / 40.0))]
                   for d in np.r_[0.0, np.exp(np.linspace(math.log(1e-3),
                                                          math.log(1e+5), 200))]]}
SOLVER = {"mode": "relaxation", "backend": "numpy", "n_steps": 200000, "age": 28.0,
          "max_steps_per_load": 20000, "damping": {"type": "kinetic"},
          "tolerance": 1e-6}
CREEP_STEPS = [{"name": "load", "age": 28.0, "load_steps": 1},
               {"name": "creep", "to_age": 1028.0, "load_steps": 3}]


def _write_bars(path, names, nel=2, L=10.0):
    """Gmsh 2.2: parallel bars along x, a line group per bar and a point
    group at each end (`<name>_left`, `<name>_right`)."""
    nodes, lines, points = [], [], []
    for j, nm in enumerate(names):
        base = len(nodes)
        nodes += [(L * i / nel, 2.0 * j, 0.0) for i in range(nel + 1)]
        lines += [(nm, base + i + 1, base + i + 2) for i in range(nel)]
        points += [(nm + "_left", base + 1), (nm + "_right", base + nel + 1)]
    groups = [(1, n) for n in dict.fromkeys(n for n, _, _ in lines)] + \
             [(0, n) for n, _ in points]
    tag = {g: i + 1 for i, g in enumerate(groups)}
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(groups))]
    out += [f'{d} {tag[(d, n)]} "{n}"' for d, n in groups]
    out += ["$EndPhysicalNames", "$Nodes", str(len(nodes))]
    out += [f"{i + 1} {x} {y} {z}" for i, (x, y, z) in enumerate(nodes)]
    out += ["$EndNodes", "$Elements", str(len(lines) + len(points))]
    k = 1
    for n, nd in points:
        out.append(f"{k} 15 2 {tag[(0, n)]} {tag[(0, n)]} {nd}"); k += 1
    for n, a, b in lines:
        out.append(f"{k} 1 2 {tag[(1, n)]} {tag[(1, n)]} {a} {b}"); k += 1
    out.append("$EndElements")
    pathlib.Path(path).write_text("\n".join(out) + "\n")
    return str(path)


def _bar_case(material, steps=CREEP_STEPS, solver=None, monitors=None, constraints=None,
              section=None):
    """case_29's 10 m bar, 300 kN at the free end."""
    return {
        "name": "review4_creep", "units": {"length": "m", "force": "N", "stress": "Pa"},
        "mesh": {"type": "gmsh", "path": BAR_MESH},
        "materials": {"concrete": {"type": "linear_elastic", "E": 3.0e+10, "nu": 0.2,
                                   "rho": 2400.0, **material}},
        "sections": {"bar": section or {"type": "beam", "material": "concrete",
                                        "shape": "general", "area": 0.01, "iy": 8.33e-6,
                                        "iz": 8.33e-6, "j": 1.41e-5}},
        "assign": [{"region": "bar", "section": "bar", "orientation": [0, 0, 1]}],
        "constraints": constraints or [{"region": "all", "dofs": [0, 1, 1, 1, 1, 1]},
                                       {"region": "left", "dofs": [1, 1, 1, 1, 1, 1]}],
        "loads": [{"region": "right", "vector": [3.0e+5, 0.0, 0.0]}],
        "steps": copy.deepcopy(steps),
        "solver": dict(SOLVER, **(solver or {})),
        "output": {"every": 1, "fields": ["displacement"],
                   "monitors": monitors or {"u": {"kind": "displacement", "region": "right",
                                                  "dof": "x"}}},
    }


def _solver(case):
    prep = prepare_case(case)
    return make_solver(_with_element(prep.case, prep.element, prep.case_path),
                       prep.mesh, prep.material)


def _run(case):
    s = _solver(case)
    s.run(on_progress=lambda *a, **k: None)
    return s


def _mon(s, name):
    return np.asarray(s.monitors[name].values, float)


def _prestressed_bar(relax, steps=None):
    case = _bar_case({}, section={"type": "bar", "material": "strand", "area": 1.4e-4},
                     steps=steps or [{"name": "stress", "age": 28.0, "load_steps": 1},
                                     {"name": "relax", "to_age": 444.667, "load_steps": 2}],
                     constraints=[{"region": "all", "dofs": [1, 1, 1, 1, 1, 1]}],
                     monitors={"N": {"kind": "reaction", "region": "left", "dof": "x"}})
    case["materials"] = {"strand": {"type": "linear_elastic", "E": 1.95e11, "nu": 0.3,
                                    "rho": 7850.0, "relaxation": relax}}
    case["assign"] = [{"region": "bar", "section": "bar", "prestress": 1.488e9}]
    case["loads"] = []
    return case
