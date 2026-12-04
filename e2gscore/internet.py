"""Getting things from the internet."""
from __future__ import annotations

import contextlib
import ssl
import urllib.request


def get(address: str, seconds: int):
    """A reply to read from, with a limit on each wait. It trusts the computer's own certificates, which some networks need, and certifi's,
    because the Pythons of many Macs and clusters have none."""
    trusted = ssl.create_default_context()
    trusted.verify_flags &= ~ssl.VERIFY_X509_STRICT     # Python 3.13 refuses the certificates of many such networks
    with contextlib.suppress(ImportError):              # a Python of a person's own, for a model
        import certifi
        trusted.load_verify_locations(certifi.where())
    return urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "e2gscore"}), timeout=seconds, context=trusted)
