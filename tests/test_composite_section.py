"""A composite section built in stages: `type: composite` with
`parts`, a steel tube whose concrete core is poured in a later step. Each
part is a member on the member's nodes, the later one born stress-free where
the tube then stands: a cantilever loaded, then filled, then loaded again
bends under the first load as the tube alone and under the second as the
two together."""
import sys
from pathlib import Path

import numpy as np
import pytest

from vfife.api import run_case
from vfife.io import schema

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mshwrite import write22  # noqa: E402

ES, EC, L = 2.0e11, 3.0e10, 4.0
IS, IC = 1.0e-4, 4.0e-4
P1, P2 = 1.0e4, 2.0e4


def _msh(path, n=4):
    nodes = [(L * i / n, 0.0, 0.0) for i in range(n + 1)]
    elems = [(1, 1, [i + 1, i + 2]) for i in range(n)] + [(15, 2, [1]), (15, 3, [n + 1])]
    write22(str(path), nodes, elems, [(1, 1, "girder"), (0, 2, "root"), (0, 3, "tip")])


def _load(p):
    return {"region": "tip", "vector": [0, 0, -p], "keep": True}


STEPS = [{"name": "load", "loads": [_load(P1)]}, {"name": "pour"}, {"name": "more", "loads": [_load(P2)]}]


def _case(tmp_path, parts, steps=STEPS, name="cfst"):
    _msh(tmp_path / "g.msh")
    return {
        "version": 1, "name": name, "units": {"length": "m", "force": "N", "stress": "Pa"},
        "mesh": {"type": "gmsh", "path": str(tmp_path / "g.msh")},
        "materials": {"steel": {"type": "linear_elastic", "E": ES, "nu": 0.3, "rho": 1.0},
                      "concrete": {"type": "linear_elastic", "E": EC, "nu": 0.2, "rho": 1.0}},
        "sections": {"tube": {"type": "beam", "material": "steel", "shape": "general",
                              "area": 0.01, "iy": IS, "iz": IS, "j": 2 * IS},
                     "core": {"type": "beam", "material": "concrete", "shape": "general",
                              "area": 0.1, "iy": IC, "iz": IC, "j": 2 * IC},
                     "cfst": {"type": "composite", "parts": parts}},
        "assign": [{"region": "girder", "section": "cfst", "orientation": [0, 1, 0]}],
        "constraints": [{"region": "root", "dofs": [1, 1, 1, 1, 1, 1]}],
        "loads": [], "steps": [dict(s) for s in steps],
        "solver": {"mode": "static", "backend": "numpy", "tolerance": 1e-9},
        "output": {"path": str(tmp_path / f"{name}.h5"),
                   "monitors": {"w": {"kind": "displacement", "region": "tip", "dof": "z"}}},
    }


def _w(tmp_path, parts, **kw):
    out = run_case(_case(tmp_path, parts, **kw))
    assert out.status == "CONVERGED", out.message
    return np.asarray(out.monitors["w"])


def test_a_core_poured_later_carries_only_what_comes_after(tmp_path):
    w = _w(tmp_path, [{"section": "tube"}, {"section": "core", "from": "pour", "age": 3.0}])
    tube, both = 3 * ES * IS / L ** 3, 3 * (ES * IS + EC * IC) / L ** 3
    assert w[-1] == pytest.approx(-P1 / tube - P2 / both, rel=1e-3)
    # filled from the start, the two carry both loads
    w0 = _w(tmp_path, [{"section": "tube"}, {"section": "core"}])
    assert w0[-1] == pytest.approx(-(P1 + P2) / both, rel=1e-3)


def test_the_parts_are_members_on_the_members_nodes(tmp_path):
    d = _case(tmp_path, [{"section": "tube"}, {"section": "core", "from": "pour", "age": 3.0}])
    case = schema.from_dict(d)
    pour = case.steps[1]
    assert pour.activate == ["girder~2"] and pour.activate_age == 3.0
    from vfife.io import gmsh
    mesh, _ = gmsh.read(d["mesh"]["path"], overlay=case._mesh_overlay)
    assert len(mesh.elements) == 8 and sorted(mesh.parallel_parts) == ["girder~2"]
    assert len(mesh.element_regions["girder"]["truss2"]) == 4


@pytest.mark.parametrize("parts, says", [
    ([{"section": "tube"}], "two or more parts"),
    ([{"section": "tube", "from": "pour"}, {"section": "core"}], "the first part"),
    ([{"section": "tube"}, {"section": "core", "from": "nowhere"}], "names step 'nowhere'"),
    ([{"section": "tube"}, {"section": "core", "age": 2.0}], "give `from`"),
    ([{"section": "tube"}, {"section": "core", "from": "pour", "age": 0.0}], "over 0"),
    ([{"section": "tube"}, {"section": "nope"}], "not in `sections`"),
])
def test_a_wrong_part_is_refused(tmp_path, parts, says):
    from vfife.core.diagnostics import UserError
    with pytest.raises(UserError) as e:
        schema.from_dict(_case(tmp_path, parts))
    assert e.value.code == "COMPOSITE_SECTION" and says in str(e.value)


def test_the_cores_weight_comes_with_it_onto_the_two(tmp_path):
    """As Midas has it: a part's weight is the composite section's from the
    stage it is added in."""
    d = _case(tmp_path, [{"section": "tube"}, {"section": "core", "from": "pour", "age": 3.0}],
              steps=[{"name": "load"}, {"name": "pour"}])
    rho = 2500.0
    d["materials"]["concrete"]["rho"] = rho
    d["loads"] = [{"region": "all", "gravity": [0, 0, -9.80665]}]
    d["materials"]["steel"]["rho"] = 7850.0
    d["solver"]["tolerance"] = 1e-7
    out = run_case(d)
    assert out.status == "CONVERGED", out.message
    w = np.asarray(out.monitors["w"])
    q = rho * 0.1 * 9.80665
    # the tube's own weight on the tube, then the core's on the two (the
    # weight lumped on four members' nodes: 49/48 of the distributed load's)
    lumped = 49.0 / 48.0 * L ** 4 / 8
    assert w[len(w) // 2 - 1] == pytest.approx(-7850.0 * 0.01 * 9.80665 * lumped / (ES * IS), rel=1e-3)
    assert w[-1] - w[len(w) // 2 - 1] == pytest.approx(-q * lumped / (ES * IS + EC * IC), rel=1e-3)


def test_the_model_page_shows_the_parts(tmp_path):
    import yaml
    from vfife.post import model_view
    d = _case(tmp_path, [{"section": "tube"}, {"section": "core", "from": "pour", "age": 3.0}])
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    meta = model_view.load(str(path))["meta"]
    assert meta["n_members"] == 8 and meta["regions"] == ["girder", "girder~2"]
    assert [st["built"] for st in meta["steps"]] == [0, 4, 0]                # the cores, in the pour
