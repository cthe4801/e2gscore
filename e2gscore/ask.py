"""Questions to the person at the keyboard: to accept a model's terms, or to paste a key."""
from __future__ import annotations

import sys


def ask(question: str, secret: bool = False) -> str:
    """The answer, or "" where nobody can give one: in a script that runs by itself, or a cluster job."""
    if not ("ipykernel" in sys.modules or sys.stdin and sys.stdin.isatty()):
        return ""
    import getpass
    try:
        return (getpass.getpass if secret else input)(question + " ").strip()
    except (EOFError, NotImplementedError):             # a notebook that runs without a person
        return ""
