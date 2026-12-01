"""Composite sections built in stages: `type: composite` with
`parts`, a steel tube and the concrete poured into it later, say.

    sections:
      cfst:
        type: composite
        parts:
          - {section: tube}                                # born with the member
          - {section: core, from: pour 1, age: 0.5}        # born in step `pour 1`, 0.5 days old

A PART IS A MEMBER. Each member of a region that carries a composite section
becomes one member per part, on the same two nodes: the first part on the
region itself, each later part on a group of its own (`<region>~2`, ...)
born in the step its `from` names, with that step's `activate_age` its
age. Birth, age, creep and shrinkage, end offsets and the results of a
member are then those of any member, written once: a part born in a later
step is stress-free where the structure then stands (`birth`), so it carries
only what comes after it, and its own weight comes on with it -- as Midas
does, where a part's weight is the composite section's from the stage it
is added in. The parts are made each time the case is read, from the case;
`vfife expand` leaves the section as it is written.

The parts' groups are element groups: a region that names members by their
nodes (a box, the nodes of a load) holds every part on those nodes.

CONNECTORS IN PARALLEL. The parts may be connectors instead -- all of
them, not beside a beam -- and then the section is connectors side by side on
the same two nodes, each with its own laws: a sliding bearing and the stop
that limits it (a `gap` part), a bearing and a temporary lock born with it and
removed in a later step (`deactivate: [<region>~2]`), two hysteretic devices
together. OpenSees, SAP2000 and Midas model these as two links on one pair of
nodes; here they are two members, as the parts of a filled tube are. A
connector part takes no `age` (it is a concrete's).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: assign keys that are a single member's, not a part's (a cable's length, its jacking, a set's name)
_NOT_COPIED = ("jack", "unstressed_length", "unstressed_lengths", "prestress", "friction", "name")


def has_composite(d: Any) -> bool:
    return isinstance(d, dict) and any(isinstance(s, dict) and s.get("type") == "composite"
                                       for s in (d.get("sections") or {}).values())


def _parts(name: str, spec: Dict[str, Any], sections: Dict[str, Any], steps: Dict[str, int]) -> List[Dict[str, Any]]:
    bad = sorted(set(spec) - {"type", "parts"})
    if bad:
        raise ValueError(f"section {name!r} (composite): {', '.join('`' + b + '`' for b in bad)} is not one of its "
                         "keys; a composite section is `parts`, and each part's section says the rest")
    parts = spec.get("parts")
    if not isinstance(parts, list) or len(parts) < 2 or not all(isinstance(p, dict) for p in parts):
        raise ValueError(f"section {name!r} (composite): `parts` lists two or more parts, each "
                         "{section, from, age}")
    out = []
    for i, p in enumerate(parts):
        who = f"section {name!r}, parts[{i}]"
        extra = sorted(set(p) - {"section", "from", "age"})
        if extra:
            raise ValueError(f"{who}: {', '.join('`' + b + '`' for b in extra)} is not a key of a part "
                             "(section, from, age)")
        sec = p.get("section")
        if sec not in sections:
            raise ValueError(f"{who} names section {sec!r}, which is not in `sections`")
        kind = (sections[sec] or {}).get("type")
        if kind not in ("beam", "fiber", "bar", "connector"):
            raise ValueError(f"{who}: section {sec!r} is a {kind} section; a part is a beam, fiber, bar or "
                             "connector section")
        if kind == "connector" and "age" in p:
            raise ValueError(f"{who}: `age` is the age of concrete born in the step; a connector part has none "
                             "(give `from` alone)")
        if i == 0 and ("from" in p or "age" in p):
            raise ValueError(f"{who}: the first part is the member itself, born with it; "
                             "`from` and `age` are a later part's")
        if "age" in p and "from" not in p:
            raise ValueError(f"{who}: `age` is the age a part is born at, in the step `from` names; give `from`")
        if "from" in p and p["from"] not in steps:
            raise ValueError(f"{who}: `from` names step {p['from']!r}; the steps are "
                             f"{', '.join(repr(s) for s in steps) or 'none'} (a step is named by its `name`)")
        age = p.get("age")
        if age is not None and not (isinstance(age, (int, float)) and age > 0.0):
            raise ValueError(f"{who}: `age` is a concrete age in days, over 0 (a part poured that day: 0.5)")
        out.append({"section": sec, "step": steps.get(p.get("from")), "age": None if age is None else float(age)})
    kinds = {(sections[q["section"]] or {}).get("type") == "connector" for q in out}
    if len(kinds) > 1:
        raise ValueError(f"section {name!r} (composite): its parts are all connectors (connectors in parallel) "
                         "or none (a member's section built in stages); a connector beside a beam is a "
                         "connector between the beam's node and a node of its own")
    return out


def expand(d: Dict[str, Any], mesh, overlay: Optional[Dict[str, Any]] = None
           ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
    """(`d` with each composite section's parts written out as members, the
    mesh overlay with the parts' groups added, the report)."""
    if not has_composite(d):
        return d, overlay, {}
    from ..io.model import ASSIGN_KEYS
    d = copy.deepcopy(d)
    sections = d.get("sections") or {}
    steps = d.get("steps") or []
    named = {}
    for k, st in enumerate(steps):
        if isinstance(st, dict) and st.get("name"):
            named.setdefault(st["name"], k)
    composite = {n: _parts(n, s, sections, named) for n, s in sections.items()
                 if isinstance(s, dict) and s.get("type") == "composite"}
    taken = set(mesh.regions) | set(mesh.element_regions) | set(d.get("regions") or {})
    tags = np.asarray(mesh.node_tags)
    conn = np.asarray(mesh.cell_blocks.get("truss2", np.zeros((0, 2), np.int64)))
    lines, parallel, report = [], [], {}
    assign = []
    for i, a in enumerate(d.get("assign") or []):
        if not isinstance(a, dict) or a.get("section") not in composite:
            assign.append(a)
            continue
        region = a.get("region")
        who = f"assign[{i}] (section {a['section']!r})"
        rows = (mesh.element_regions.get(region) or {}).get("truss2") if region else None
        if rows is None or not len(rows):
            raise ValueError(f"{who}: a composite section goes on a group of lines in the mesh; "
                             f"{region!r} is not one")
        parts = composite[a["section"]]
        refs = tags[conn[np.asarray(rows, np.int64)]]
        born = [k for k, st in enumerate(steps) if region in (st.get("activate") or [])]
        gone = [k for k, st in enumerate(steps) if region in (st.get("deactivate") or [])]
        assign.append(dict(a, section=parts[0]["section"]))
        for j, p in enumerate(parts[1:], 2):
            name = f"{region}~{j}"
            if name in taken:
                raise ValueError(f"{who}: the part's group would be {name!r}, a name the case or the mesh already has")
            taken.add(name)
            lines.append((name, refs))
            parallel.append(name)
            reads = ASSIGN_KEYS.get(sections[p["section"]].get("type"), set())
            assign.append({k: v for k, v in a.items() if k in reads and k not in _NOT_COPIED}
                          | {"region": name, "section": p["section"]})
            k = p["step"]
            if k is None:
                for b in born:                          # with its member
                    steps[b]["activate"] = list(steps[b]["activate"]) + [name]
            else:
                if born and k < born[0]:
                    raise ValueError(f"{who}: part {j} comes in step {steps[k].get('name')!r}, before "
                                     f"its member, born in {steps[born[0]].get('name')!r}")
                if any(g <= k for g in gone):
                    raise ValueError(f"{who}: part {j} comes in step {steps[k].get('name')!r}, after its "
                                     "member is removed")
                st = steps[k]
                st["activate"] = list(st.get("activate") or []) + [name]
                if p["age"] is not None:
                    if st.get("activate_age") is not None and float(st["activate_age"]) != p["age"]:
                        raise ValueError(f"{who}: part {j} is {p['age']:g} days old in step {st.get('name')!r}, "
                                         f"whose members are born {float(st['activate_age']):g} days old "
                                         "(`activate_age` is the step's)")
                    st["activate_age"] = p["age"]
            for g in gone:
                steps[g]["deactivate"] = list(steps[g]["deactivate"]) + [name]
        report[region] = {"parts": len(parts), "members": int(len(rows))}
    d["assign"] = assign
    used = {a.get("section") for a in assign if isinstance(a, dict)}
    for n in composite:
        if n in used:
            raise ValueError(f"section {n!r} (composite) is assigned other than to a group of lines")
        del sections[n]
    overlay = dict(overlay or {})
    overlay["lines"] = list(overlay.get("lines") or []) + lines
    overlay["parallel"] = list(overlay.get("parallel") or []) + parallel
    return d, overlay, report
