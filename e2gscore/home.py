"""The folder E2GScore keeps its files in: model environments, weights, and the parts of the genome already fetched."""
from __future__ import annotations

import os


def home(*parts: str) -> str:
    """A folder under E2GSCORE_HOME (by default ~/.cache/e2gscore), created if needed."""
    root = os.environ.get("E2GSCORE_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "e2gscore")
    path = os.path.join(os.path.abspath(os.path.expanduser(root)), *parts)
    os.makedirs(path, exist_ok=True)
    return path
