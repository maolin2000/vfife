"""Threads for the frame kernel: the threaded kernel must give the serial
one's answer to the bit, since every member writes its own row and the rows
are added in member order.
"""
from pathlib import Path

import numpy as np
import pytest

from vfife.cli import build, _with_element, make_solver
from vfife.io import schema

numba = pytest.importorskip("numba")


def test_threads_on_a_pure_frame_model(tmp_path):
    """beam_solver's path (every member a beam2), not the mixed one."""
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("one core")
    root = Path(__file__).resolve().parents[1]
    case_path = root / "cases" / "case_16_lee_frame.yaml"
    out = []
    for n in (1, 2):
        case, _ = schema.load(str(case_path))
        mesh, mat, element = build(case, str(case_path))
        p = _with_element(case, element, str(case_path))
        p["solver"]["backend"] = "numba"
        p["solver"]["threads"] = n
        s = make_solver(p, mesh, mat)
        s.q[:] += np.random.default_rng(2).standard_normal(s.ndof) * 1e-3
        s.sync_orientation()
        out.append(s.internal_force()[0].copy())
    assert np.array_equal(out[0], out[1])
