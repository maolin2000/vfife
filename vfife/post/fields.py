"""Fields out of a result, as NumPy arrays.

`read_monitors` gives back what the case asked to watch; this gives back
any field a frame holds -- a displacement at the nodes a script names, the
end actions of some members, a plate's moments -- without h5py and without
knowing the layout (docs/result_format.md is that layout; this reads it).

Nodes are named by their 0-based number (`nodes`), by the mesh file's own
number (`node_tags`, a Gmsh tag), or by a region; elements by their 0-based
number in their own table (`mesh/elements`, `members/elements` of a
coupled model, `plates/elements`) or by a region. A frame is named by its
index, or by its analysis step (the step's last frame).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import yaml

from ..core.diagnostics import UserError
from ..io.writer import open_result

#: the fields that live on the nodes (docs/result_format.md, "steps/"):
#: decided by name, not by length
NODE_FIELDS = frozenset({"displacement", "rotation", "velocity", "acceleration", "reaction_force",
                         "reaction_moment", "stress_nodal", "temperature"})

Selection = Optional[Sequence[int]]


def _frame_keys(group) -> List[str]:
    return sorted(group.keys(), key=int)


def _step_names(f) -> List[str]:
    if "step_names_json" in f.attrs:
        return [str(n) for n in json.loads(f.attrs["step_names_json"])]
    try:
        case = yaml.safe_load(f.attrs.get("case_yaml", "") or "") or {}
    except yaml.YAMLError:
        case = {}
    steps = case.get("steps") or []
    return [str((s or {}).get("name") or f"step {i + 1}") for i, s in enumerate(steps)]


def result_frames(path) -> List[Dict[str, Any]]:
    """Every output frame of a result, in order: a dict each with `frame`
    (its index, what `read_field(frame=...)` takes), `time` (seconds, or the
    load factor of a relaxation or static run), `step` (the 0-based analysis
    step), `step_name`, `equilibrium` ("true", "false", "not_applicable")
    and, in a time-dependent run, `age` (days)."""
    with open_result(str(path)) as f:
        names = _step_names(f)
        out = []
        for i, key in enumerate(_frame_keys(f["steps"])):
            a = f["steps"][key].attrs
            k = int(a.get("analysis_step", 0))
            row = {"frame": i, "time": float(a.get("time", np.nan)), "step": k,
                   "step_name": names[k] if k < len(names) else f"step {k + 1}",
                   "equilibrium": str(a.get("equilibrium", ""))}
            if "age" in a:
                row["age"] = float(a["age"])
            out.append(row)
        return out


def _pick_frames(f, frame, step) -> List[str]:
    keys = _frame_keys(f["steps"])
    if not keys:
        raise UserError("RESULT_NO_FRAMES", "the result has no output frames",
                        "add the field to `output.fields`; a run killed before its first frame has none")
    if step is not None:
        if frame not in (None, -1):
            raise UserError("READ_FIELD_ARGUMENTS", "give `frame` or `step`, not both",
                            "step=<name or index> reads that analysis step's last frame")
        names = _step_names(f)
        if isinstance(step, str):
            if step not in names:
                raise UserError("NO_SUCH_STEP", f"the run has no analysis step named {step!r}",
                                "its steps: " + (", ".join(names) or "(one unnamed step)"))
            k = names.index(step)
        else:
            k = int(step)
            if k < 0:
                k += max(len(names), 1)
        mine = [key for key in keys if int(f["steps"][key].attrs.get("analysis_step", 0)) == k]
        if not mine:
            raise UserError("NO_FRAME_IN_STEP", f"no output frame belongs to analysis step {step!r}",
                            "a step that wrote no frame (output.every) or that the run never reached "
                            "(see result_frames)")
        return [mine[-1]]
    if frame is None:
        return keys
    i = int(frame)
    if not -len(keys) <= i < len(keys):
        raise UserError("NO_SUCH_FRAME", f"frame {i} is not one of the result's {len(keys)} frames",
                        "frames count from 0; -1 is the last")
    return [keys[i]]


def _region(f, name: str, kind: str):
    if "regions" not in f:
        raise UserError("RESULT_NO_REGIONS", "this result records no regions (written before 1.26)",
                        "name the nodes or elements by number")
    g = f["regions"]
    names = json.loads(g.attrs["names_json"])
    if name not in names:
        raise UserError("NO_SUCH_REGION", f"the result has no region {name!r}",
                        "its regions: " + ", ".join(names[:20]) + (" ..." if len(names) > 20 else ""))
    k = names.index(name)
    return g[f"{kind}{k}"][()] if f"{kind}{k}" in g else None


def _table(f, group: str):
    """The connectivity the fields of `group` are rows of."""
    return {"steps": "mesh/elements", "member_steps": "members/elements",
            "plate_steps": "plates/elements"}[group]


def read_field(path, name: str, *, frame: Optional[int] = -1, step: Union[str, int, None] = None,
               nodes: Selection = None, node_tags: Selection = None, elements: Selection = None,
               region: Optional[str] = None) -> np.ndarray:
    """One field of a result as a NumPy array (float64).

    `frame` is the frame's index (-1, the default, the last; None, every
    frame, stacked on a first axis); `step` instead takes an analysis step's
    name or 0-based index and reads its last frame. Without a selection every
    row comes back; at most one of: `nodes` (0-based numbers), `node_tags`
    (the mesh file's own numbers), `elements` (0-based numbers in the field's
    own table), `region` (a physical group or a case region -- its nodes for a
    nodal field, its elements for an element field; a region of nodes alone
    gives the elements whose nodes are all in it). The rows come in the order
    asked for. `result_frames` lists the frames; the field names and their
    layout are in docs/result_format.md."""
    chosen = [k for k, v in (("nodes", nodes), ("node_tags", node_tags), ("elements", elements),
                             ("region", region)) if v is not None]
    if len(chosen) > 1:
        raise UserError("READ_FIELD_ARGUMENTS", f"give one selection, not {' and '.join(chosen)}",
                        "nodes, node_tags, elements or region")
    with open_result(str(path)) as f:
        keys = _pick_frames(f, frame, step)
        group = "steps"
        if name.startswith("plate_") and "plate_steps" in f:
            group = "plate_steps"
        elif "member_steps" in f and name not in NODE_FIELDS and name in f["member_steps"][keys[0]]:
            group = "member_steps"
        if name not in f[group][keys[0]]:
            have = sorted(set(f[group][keys[0]].keys()) | ({"…plate_*"} if "plate_steps" in f else set()))
            raise UserError("NO_SUCH_FIELD", f"the result's frames hold no field {name!r}",
                            "they hold: " + ", ".join(have) + "; add it to output.fields")
        on_nodes = name in NODE_FIELDS
        rows = None
        if on_nodes:
            if elements is not None:
                raise UserError("READ_FIELD_ARGUMENTS", f"{name} is a nodal field; name nodes, not elements",
                                "nodes=, node_tags= or region=")
            if nodes is not None:
                rows = np.asarray(nodes, dtype=np.int64).ravel()
            elif node_tags is not None:
                if "node_tags" not in f["mesh"]:
                    raise UserError("RESULT_NO_NODE_TAGS",
                                    "this result records no file numbering (a box or Abaqus mesh, or "
                                    "written before 1.26)", "name the nodes by their 0-based numbers")
                from ..core.selectors import tag_rows
                try:
                    rows = tag_rows(f["mesh/node_tags"][()], node_tags)
                except ValueError as exc:
                    raise UserError("NO_SUCH_NODE", str(exc), "node_tags are the mesh file's numbers") from None
            elif region is not None:
                rows = _region(f, region, "n")
                if rows is None:
                    raise UserError("NO_SUCH_REGION", f"region {region!r} names no nodes",
                                    "it is a group of elements; read an element field from it")
        else:
            if nodes is not None or node_tags is not None:
                raise UserError("READ_FIELD_ARGUMENTS",
                                f"{name} is an element field; name elements, not nodes",
                                "elements= or region=")
            if elements is not None:
                rows = np.asarray(elements, dtype=np.int64).ravel()
            elif region is not None:
                kind = {"steps": "e", "member_steps": "m", "plate_steps": "p"}[group]
                rows = _region(f, region, kind)
                if rows is None:
                    held = _region(f, region, "n")
                    conn = f[_table(f, group)][()]
                    if held is None or conn.ndim != 2:
                        raise UserError("NO_SUCH_REGION", f"region {region!r} names none of these elements",
                                        "read a field of the members, the plates or the nodes it does hold")
                    inside = np.zeros(int(conn.max()) + 1 if conn.size else 0, dtype=bool)
                    inside[held[held < inside.size]] = True
                    rows = np.flatnonzero(inside[conn].all(axis=1))
        out = []
        for key in keys:
            d = f[group][key][name]
            if rows is None:
                out.append(np.asarray(d[()], dtype=np.float64))
            else:
                n = d.shape[0]
                bad = rows[(rows < 0) | (rows >= n)]
                if bad.size:
                    raise UserError("NO_SUCH_ROW", f"{name} has {n} rows; "
                                    f"{', '.join(map(str, bad[:5]))} is not one of them",
                                    "numbers start at 0")
                out.append(np.asarray(d[()], dtype=np.float64)[rows])
        return out[0] if frame is not None or step is not None else np.stack(out)
