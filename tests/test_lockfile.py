"""Reproducibility invariant: the lockfile is closed under runtime dependencies.

The image installs with ``pip install --no-deps``, so any requirement missing from
the lockfile only shows up as an ImportError inside the container. This test
catches that on any machine with the locked packages installed.
"""
import importlib.metadata as md
import re
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement

LOCK = Path(__file__).resolve().parents[1] / "requirements.lock"


def _locked() -> dict[str, str]:
    out = {}
    for line in LOCK.read_text().splitlines():
        spec = line.split("#")[0].strip()
        if not spec:
            continue
        req = Requirement(spec)
        if req.marker and not req.marker.evaluate():
            continue
        out[re.sub(r"[-_.]+", "-", req.name).lower()] = str(req.specifier)
    return out


def test_every_dependency_is_pinned_exactly():
    for name, spec in _locked().items():
        assert spec.startswith("==") and "*" not in spec, f"{name} is not pinned exactly: {spec!r}"


def test_lockfile_is_closed_under_dependencies():
    locked = _locked()
    env = default_environment()
    missing = []
    for name in locked:
        for raw in md.requires(name) or []:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate({**env, "extra": ""}):
                continue
            dep = re.sub(r"[-_.]+", "-", req.name).lower()
            if dep not in locked:
                missing.append(f"{name} needs {raw}")
    assert not missing, "requirements.lock is missing: " + "; ".join(missing)
