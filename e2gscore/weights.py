"""The models' weights: where each file comes from, and which of a model's trained copies to use.

Borzoi, Flashzoi and Cerberus were trained several times over, and E2GScore averages all of their copies. AlphaGenome 1 has a copy
trained on the whole genome, which E2GScore uses, and four that each left a part of it out. score(weights=3) uses one copy; its
number is the one its makers gave it.

To add a model, list its files in FILES.
"""
from __future__ import annotations

import glob
import hashlib
import http.client
import os
import sys
import time
from typing import Dict, List, Tuple

from . import internet
from .home import home

File = Tuple[str, str]                          # (address, SHA-256)


def _hub(folder: str, repository: str, version: str, config: str, file: str, sha256: str) -> Dict[str, File]:
    """A copy on Hugging Face: its settings and its weights, in a folder of their own."""
    at = f"https://huggingface.co/{repository}/resolve/{version}/"
    return {f"{folder}/config.json": (at + "config.json", config), f"{folder}/{file}": (at + file, sha256)}


def _borzoi(name: str, configs: List[str], versions: List[Tuple[str, str]]) -> Dict[object, Dict[str, File]]:
    return {k: _hub(f"replicate-{k}", f"johahi/{name}-replicate-{k}", version, configs[min(k, len(configs) - 1)], "model.safetensors", sha256)
            for k, (version, sha256) in enumerate(versions)}


def _alphagenome(copy: str, sha256: str) -> Dict[str, File]:
    return {f"model_{copy}.safetensors": (
        f"https://huggingface.co/gtca/alphagenome_pytorch/resolve/b01c0ffa73/model_{copy}.safetensors", sha256)}


BASKERVILLE = "https://raw.githubusercontent.com/calico/baskerville/34bfe5630f581f319d28e326787ff216c4dbd226/"
CERBERUS = "https://storage.googleapis.com/seqnn-share/cerberus/"
#: model -> copy -> {file, in the model's folder: where it comes from}. "all" is a copy that was trained on everything.
FILES: Dict[str, Dict[object, Dict[str, File]]] = {
    "enformer": {"all": _hub(       # laid out as Hugging Face's cache, because its package loads it by its name there
        "models--EleutherAI--enformer-official-rough/snapshots/affe5713ae9017460706a44108289b13c5fee16c",
        "EleutherAI/enformer-official-rough", "affe5713ae9017460706a44108289b13c5fee16c",
        "ad7a0e07b2fe40fd4c93a8528416406b4429f303946f5a93209ef26f160a034f", "pytorch_model.bin", "99b09d602e195d89c7d4debe144bb2f43907ba0d74006e97098e99d9171c439c")},
    "borzoi": _borzoi("borzoi", ["36abbcd288215e1df7172b16aae099faf8a5bced15d6e4a3b37f3fc347cc9d35",
                                 "6c96d3b9a5b3c025eab2da6538e791ec3e45eb49d5f6eebc2215622fe60a045d"], [
        ("521db103372769581b8d1d616e6a3b496da490c5", "d839593c3350bc3aea93b7a6d1fc3ce2b1629e0f4322ecb3c6b6743d14932f75"),
        ("ad05f7a1c7d5b033149e4bd68620c4b54c557b2d", "bcfa7a55e9a0c9ecb6c4c7ced4014f65a2c98cf06146c717fb08229bb6b8a5e5"),
        ("871a31b59e976b17a11d1f221b0907b0c593a57a", "a6785049ee34a0f075e3950313351d9d8b177f5be886997af0076c77accc861a"),
        ("da3b900237f3914cf36859ff455cd63f5a7ecc9c", "9e6260bf948db2f3ec602c1cabca5ac8dc04814261cdbf34dcf2b7de64cd3acf")]),
    "flashzoi": _borzoi("flashzoi", ["a537127cfb3ad8dc1d2c89f68f5a4309830990a6bcf08e0df9407550897474c9"], [
        ("72040fb525d4b9abab21ead1c53b76b6bd8b6d67", "d0f17287f57da22af70a495d27e745b7d9908d2f3717214e7d0caf3dfe8c4d95"),
        ("3e54f34c90e007e6da7ebe7bc83282c2d70bfc18", "1c3d206596009d881d429c1421c16eedcf94564b116d351948d4a67629e40c68"),
        ("524b05b3d3ed7f9acf28e51fc283f37affc26c28", "51f8bb88d33e941db41a5305440b4e637bf6d06e30a2bb7005321c0f678cc3da"),
        ("336e45f85cbf0eafe8c8880984f1b561c79a5fe9", "ca0df0ceaf106b47eb7f38ad48251a985d8b737f5791c296291806a794e5a007")]),
    "alphagenome": {        # the same tensors as the checkpoint behind the papers' scores
        "all": _alphagenome("all_folds", "8c1cde573ba9f462e8aa91fd9c6e13ea6bd004857c429932d6c64db386e13595"),
        0: _alphagenome("fold_0", "8aa6adb4cf1e6a967c0ee225e2cd16d2719f2df3c0f5e8d4c3c40b7452f1b6fe"),
        1: _alphagenome("fold_1", "d3dd364ed72dde6c0786916e6cf93781ffec5986882cd169e138f0106fc53a5f"),
        2: _alphagenome("fold_2", "3673ab8ea98945b74a89c2e69278132a27a1b4fd8ca152d79c0264447d61bca9"),
        3: _alphagenome("fold_3", "a738ff1c4d70ccbce0835377341c989f9b0108e6aa8ffdeb9e02b1dadb26715c")},
    "cerberus": {k: {"params.json": (BASKERVILLE + "releases/cerberus/params.json", "17393e730308b6629c7af74feb3f86dbccb2c81c4d51cd2d609cd289c45a7c05"),
                     f"models/f{k}c0/model_best.pth": (f"{CERBERUS}models/f{k}c0/model_best.pth", sha256)} for k, sha256 in enumerate([
          "172e162ca2660887f107e183f4eaf38b537f813402627488fae0c53829519014",
          "26b043ec6eb8c77dffa5d193c9675ac2935ecb87cd264a19c8330ff7c25f85b3",
          "bfabf9d1ee570cb0cca58473996a9db94bd42435e3e5428efa7bb3eb8b4adf43",
          "a304f84d93505ed4b967e3b779adab3d639b29c4cc0d6981414d010658d3637b",
          "dc41749c09d7be547f3ab0a957d97a0781e43d22408adfa308afd59148ece7b8",
          "99690c29d675af23a992661969aac18fa1edcd6710cda42d8e3cea43b80c40dd",
          "79ead4130b98b01d6ebd7b486d47d36a27b0227cd7a8ffab2b82dc7bb57f6e1a",
          "dd89562d5fc65a3c3a8ee444c1ea81aacd44c78ea36a2ddcf03630bdb8c990c4",]
                 )}}
#: what a model's makers call a copy
COPY = {"borzoi": "replicate", "flashzoi": "replicate", "cerberus": "fold", "alphagenome": "fold"}


def choices(model: str) -> List[int]:
    """The numbers of the copies a person can choose; none for a model that has one."""
    return [c for c in FILES.get(model, {}) if isinstance(c, int)]


def choose(model: str, title: str, weights) -> List[int]:
    """The copies named by score(weights=...): a number or a list of them."""
    wanted = list(weights) if isinstance(weights, (list, tuple, set, range)) else [weights]
    have = choices(model)
    if not have:
        raise ValueError(f"{title} has one set of weights, so leave weights out")
    if not wanted or any(str(w) not in map(str, have) for w in wanted):
        raise ValueError(f"weights={weights!r}: {title} has {COPY[model]}s {have[0]} to {have[-1]}. Pass one of these numbers, or a "
                         "list of them")
    if model == "alphagenome" and len(wanted) > 1:
        raise ValueError(f"{title} runs one set of weights at a time; score each fold in a call of its own")
    return list(dict.fromkeys(int(w) for w in wanted))


def label(model: str, weights) -> str:
    """'replicate 3', 'folds 0, 1', or '' when none were chosen."""
    if weights is None:
        return ""
    copies = choose(model, model, weights)
    return f"{COPY[model]}{'s'[:len(copies) != 1]} {', '.join(map(str, copies))}"


def default(model: str) -> List[object]:
    """The copies used when none are chosen: the one trained on everything, or else all of them."""
    return ["all"] if "all" in FILES.get(model, ["all"]) else list(FILES[model])


def describe(model: str) -> str:
    """'replicates 0 to 3': what a person can choose."""
    have = choices(model)
    return f"{COPY[model]}s {have[0]} to {have[-1]}" if have else "one"


def folder(model: str) -> str:
    return home("weights", model)


def missing(model: str, copies: List[object]) -> Dict[str, File]:
    """The files of these copies that are not on this computer yet."""
    return {path: file for c in copies for path, file in FILES[model][c].items()
            if not os.path.exists(os.path.join(folder(model), path))}


def for_engine(model: str, copies: List[object]) -> List[object]:
    """What the engine needs to load these copies: their folders, or Cerberus's fold numbers (engine.py). The other models find theirs
    by an environment variable (environments.py)."""
    if model not in ("borzoi", "flashzoi"):
        return copies if model == "cerberus" else []
    return [os.path.dirname(os.path.join(folder(model), next(iter(FILES[model][c])))) for c in copies]


def download(model: str, title: str, copies: List[object]) -> None:
    """Get the files that are missing."""
    files = missing(model, copies)
    for path, (address, sha256) in files.items():
        _fetch(address, os.path.join(folder(model), path), sha256, f"{title}'s weights, file {list(files).index(path) + 1} of {len(files)}")


def _fetch(address: str, path: str, sha256: str, what: str) -> None:
    address = address.replace("https://huggingface.co", os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/"))     # a mirror
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for old in glob.glob(glob.escape(path) + ".[0-9]*"):                    # of a download that was stopped
        os.remove(old)
    part = f"{path}.{os.getpid()}"                      # renamed when complete
    for attempt in (1, 2, 3):
        try:
            got = _copy(address, part, what)
            if got != sha256:
                raise OSError("the file did not arrive as expected")
            os.replace(part, path)
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 3:
                raise RuntimeError(f"could not download {what} ({exc}). This step needs an internet connection") from exc
            time.sleep(5)
        finally:
            if os.path.exists(part):
                os.remove(part)


def _copy(address: str, part: str, what: str) -> str:
    """Download to a file, saying how far it is, and return its SHA-256."""
    digest, done, shown = hashlib.sha256(), 0, 0
    with internet.get(address, 60) as reply, open(part, "wb") as fh:
        total = int(reply.headers.get("Content-Length") or 0)
        while True:
            chunk = reply.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total > 50e6 and done * 20 // total > shown:
                shown = done * 20 // total
                print(f"\r{what}: {shown * 5}%", end="" if shown < 20 else "\n", file=sys.stderr, flush=True)
    if done < total:
        raise OSError("the connection was lost")
    return digest.hexdigest()
