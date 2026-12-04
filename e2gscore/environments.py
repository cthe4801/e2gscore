"""Where a model runs. The models need different versions of the same packages, so each one runs in a Python environment of its own.

The first call that uses a model makes its environment and downloads its weights; nobody has to set anything up. The model then stays
loaded in a process of its own (worker.py), so the next calls are fast.

To add a model, add what it needs to SETUPS, and its weights to weights.FILES.
"""
from __future__ import annotations

import atexit
import contextlib
import glob
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import engine, weights
from .ask import ask
from .catalog import MODELS, Model, find as find_model
from .home import home


#: PyTorch for every model; and for old computers, which are Macs with an Intel chip and Linux from before 2018, the last one made for them, with
#: what works there
TORCH, OLD = ("torch==2.7.1",), ("torch==2.2.2", "numpy<2", "pandas<3", "scipy<1.16")
ARCHIVE = "{} @ https://github.com/{}/archive/{}.zip"           # a package that is not on PyPI, from where no git is needed


@dataclass(frozen=True)
class Setup:
    """What a model needs on a computer."""
    python: str                                 # the Python its packages were tested with
    requirements: str                           # the list of its packages, in the engine's folder
    imports: str                                # modules that show they are there
    gigabytes: int                              # disk space for its weights
    instead: Tuple[str, ...] = ()               # packages that replace some in the list
    older: Tuple[str, ...] = ()                 # ... and some more on old computers
    then: Tuple[str, ...] = ()                  # more packages, without what they ask for
    torch: bool = True
    shares: str = ""                            # the model whose environment it uses
    variable: str = ""                          # the environment variable its code finds its weights by
    terms: str = ""                             # terms a person must accept before its weights are downloaded


SETUPS = {
    "enformer": Setup("3.10", "requirements-enformer.txt", "enformer_pytorch", 1, older=("transformers<4.50",)),
    "borzoi": Setup("3.10", "requirements-borzoi.txt", "borzoi_pytorch", 3),
    "flashzoi": Setup("3.10", "requirements-borzoi.txt", "borzoi_pytorch", 3, shares="borzoi"),
    "alphagenome2": Setup("3.12", "scripts/alphagenome2/requirements.txt", "alphagenome", 0, torch=False),
    "alphagenome": Setup(
        "3.12", "requirements-alphagenome.txt", "alphagenome_pytorch", 1, variable="ALPHAGENOME_PT_WEIGHTS",
        instead=(ARCHIVE.format("alphagenome_pytorch", "genomicsxai/alphagenome-pytorch", "473d3d226b3a0aec754fb47cb6fcab1028829435"),),
        terms="AlphaGenome's weights, and everything computed with them, are for non-commercial use under Google DeepMind's terms: "
              "https://deepmind.google.com/science/alphagenome/model-terms"),
    "cerberus": Setup(                          # cerberus.py takes the place of Triton, which is for Linux only
        "3.12", "requirements-cerberus.txt", "baskerville.seqnn", 5, variable="CERBERUS_WEIGHTS", instead=("triton; sys_platform == 'none'",),
        older=("zarr<3",), then=(ARCHIVE.format("baskerville", "calico/baskerville", "34bfe5630f581f319d28e326787ff216c4dbd226"),)),
    "ntv3": Setup("3.12", "requirements-ntv3.txt", "safetensors", 3, variable="NTV3_WEIGHTS"),
}
NTV3 = "https://huggingface.co/InstaDeepAI/NTv3_tracks_1mb"


# ---- running ---------------------------------------------------------------------------------------------------------
def run(model: Model, jobs: List[dict]) -> List[list]:
    """Run jobs where their model runs, and return the scores of each (engine.py). Sets the model up if it has to."""
    copies, own, key = jobs[0]["copies"], False, _api_key(model, jobs)
    python = os.environ.get(f"E2GSCORE_PYTHON_{model.name.upper()}")        # for developers: a Python that has its packages, or "here"
    if python:
        own = copies == weights.default(model.name)                         # ... and the usual weights, or else chosen ones
        if not own:
            weights.download(model.name, model.title, copies)
    else:
        python = prepare(model, copies)
    jobs = [dict(job, api_key=None, weights=None if own else weights.for_engine(model.name, copies)) for job in jobs]
    env = dict({} if own else _variables(model.name, copies), PYTHONUTF8="1", PYTHONUNBUFFERED="1",     # on Windows too; as it happens
               TRITON_F32_DEFAULT="ieee", MALLOC_TRIM_THRESHOLD_="0",       # Cerberus asks for the first; the second returns memory on Linux
               **({"ALPHAGENOME_API_KEY": key} if key else {}))             # a key is passed on, but never written to the disk
    if python == "here":
        os.environ.update(env)
        return run_here(jobs)
    with _one_at_a_time, tempfile.TemporaryDirectory(prefix="e2gscore-") as folder:
        with open(os.path.join(folder, "jobs.json"), "w") as fh:
            json.dump(jobs, fh)
        _ask(model.title, *_worker(python, _own(**env)), folder)
        with open(os.path.join(folder, "answer.json")) as fh:
            answer = json.load(fh)
    if "error" in answer:
        raise ValueError(answer["error"])
    if key:
        os.environ["ALPHAGENOME_API_KEY"] = key                             # it works: not asked for again in this session
    return answer["scores"]


def run_here(jobs: List[dict]) -> List[list]:
    from . import alphagenome2
    try:
        with engine.inside():
            return [(alphagenome2 if job["model"] == "alphagenome2" else engine).run(job) for job in jobs]
    except (RuntimeError, AssertionError) as exc:                           # PyTorch raises the second where it has no GPU support
        problem = str(exc).strip().split("\n")[0]
        if re.search("not enough memory|allocate memory", problem, re.I):
            raise ValueError("this computer does not have enough free memory. Close other programs, or use model='alphagenome2', which runs on "
                             "DeepMind's servers") from exc
        if jobs[0].get("device") == "cpu" or not re.search("cuda|cudnn|out of memory|nvidia", problem, re.I):
            raise
    if jobs[0].get("device"):
        raise ValueError(f"the GPU could not run this: {problem}. Leave device= out to use the processor instead")
    print(f"The GPU could not run this ({problem[:150]}), so the processor does", file=sys.stderr)
    return run_here([dict(job, device="cpu") for job in jobs])


def _quietly() -> dict:
    """For subprocess: on Windows, a Python without a window of its own, such as Spyder's, would open one for each program it starts."""
    if os.name != "nt":
        return {}
    import ctypes
    return {} if ctypes.windll.kernel32.GetConsoleWindow() else {"creationflags": subprocess.CREATE_NO_WINDOW}


def _own(**more: str) -> Dict[str, str]:
    """The environment variables of a model's Python, with nothing that is meant for this one."""
    return {k: v for k, v in dict(os.environ, **more).items() if k not in ("PYTHONPATH", "PYTHONHOME")}


#: the process that has the last model loaded (worker.py), what it was started with, and what it says
_running: Dict[str, object] = {}
_one_at_a_time = threading.Lock()


def _worker(python: str, env: Dict[str, str]) -> tuple:
    if _running.get("with") != (python, env) or _running["process"].poll() is not None:
        _stop_worker()                                  # two models rarely fit on one GPU
        process, said = subprocess.Popen([python, os.path.join(engine.HERE, "worker.py")], env=env, encoding="utf-8", errors="replace",
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **_quietly()), queue.Queue()
        _running.update({"with": (python, env), "process": process, "said": said})
        threading.Thread(target=_listen, args=(process.stdout, said), daemon=True).start()
    return _running["process"], _running["said"]


def _listen(pipe, said: queue.Queue) -> None:
    for line in pipe:
        said.put(line)
    said.put(None)                                      # it has ended


def _ask(title: str, process, said: queue.Queue, folder: str) -> None:
    """Have the model's process do the job in this folder, and show what it says meanwhile. Notebooks show only what this thread prints."""
    last: deque = deque(maxlen=40)
    try:
        with contextlib.suppress(OSError):              # it has just ended, which the loop sees
            process.stdin.write(folder + "\n")
            process.stdin.flush()
        while True:
            with contextlib.suppress(queue.Empty):
                line = said.get(timeout=0.2)            # Windows cannot interrupt a longer wait
                if line is None:
                    break
                if line.strip().endswith(folder):       # its answer is there
                    return
                last.append(line)
                print(line, end="", file=sys.stderr, flush=True)
    except BaseException:                               # Ctrl-C, or a notebook's stop button
        _stop_worker()
        raise
    killed = process.wait(timeout=60) in (-9, 137)
    raise RuntimeError(f"{title} stopped before it finished" + (
        ", probably because the computer ran out of memory" if killed else ":\n" + "".join(last)))


@atexit.register
def _stop_worker() -> None:
    process = _running.pop("process", None)
    _running.clear()
    if process is not None:
        process.kill()
        process.wait()


def _renew() -> None:
    """A copy of this process starts its own."""
    global _one_at_a_time
    _one_at_a_time = threading.Lock()
    _running.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew)


def _variables(name: str, copies: List[object]) -> Dict[str, str]:
    """Environment variables that tell the model's code where its weights are, unless the person set that."""
    variable, out = SETUPS[name].variable, {"HF_HUB_OFFLINE": "1"}                              # all it needs is here
    if variable and not _elsewhere(name, copies):
        one = weights.FILES["alphagenome"][copies[0]] if name == "alphagenome" else ()      # a file; for the others, a folder
        out[variable] = _ntv3_folder() if name == "ntv3" else os.path.join(weights.folder(name), *one)
    if name == "enformer":
        out["HF_HUB_CACHE"] = weights.folder(name)
    return out


def _api_key(model: Model, jobs: List[dict]) -> Optional[str]:
    """AlphaGenome 2's key: the one given, or else asked for once. Results that are on the disk already need none."""
    from . import alphagenome2
    if model.name != "alphagenome2":
        return None
    key = jobs[0].get("api_key") or os.environ.get("ALPHAGENOME_API_KEY")
    if not key and any(alphagenome2.missing(job) for job in jobs):
        key = ask(f"AlphaGenome 2 runs on DeepMind's servers. Get a free key at {alphagenome2.KEYS}, and paste it here:", secret=True)
        if not key:
            raise ValueError(alphagenome2.KEY_HELP)
    return key


# ---- setting a model up ------------------------------------------------------------------------------------------------
def install(model: str, accept_terms: bool = False) -> None:
    """Set a model up before its first use, for example on a cluster's login node: its packages, and all of its weights. "all" sets up every
    model, one after the other.

    score() does this by itself when a model is not set up yet. Everything goes under E2GSCORE_HOME, by default ~/.cache/e2gscore.
    accept_terms    accept the model's terms of use. AlphaGenome 1 needs it."""
    for m in MODELS.values() if model == "all" else [find_model(model)]:
        try:
            _accept(m, weights.default(m.name), accept_terms)
            prepare(m, weights.default(m.name), for_later=True)
            print(f"{m.title} is ready: e2g.score(..., model={m.name!r})", file=sys.stderr)
        except (ValueError, RuntimeError) as exc:
            if model != "all":
                raise
            print(f"{m.title} is not set up: {exc}", file=sys.stderr)       # on to the next one


def prepare(model: Model, copies: List[object], for_later: bool = False) -> str:
    """The Python the model runs in, after getting whatever is missing on this computer. One process does this at a time."""
    for_gpu = _has_gpu() or for_later and sys.platform != "darwin"          # a login node may have no GPU itself
    folder = _installed(model.name, for_gpu)
    if not folder or _incomplete(model.name, copies):
        with _alone(model):
            _accept(model, copies, accepted=False)
            folder = _installed(model.name, for_gpu) or _make(model, for_gpu)                       # another process may have been first
            _get_weights(model, copies, folder)
    with contextlib.suppress(OSError):
        os.utime(os.path.join(folder, "ready"))                             # in use: _make() removes those that are not
    return _python(folder)


def _elsewhere(name: str, copies: List[object]) -> bool:
    """Whether the person keeps the model's usual weights somewhere else, which an environment variable says."""
    return bool(SETUPS[name].variable) and SETUPS[name].variable in os.environ and copies == weights.default(name)


def _incomplete(name: str, copies: List[object]) -> bool:
    """Whether weights have to be downloaded."""
    if _elsewhere(name, copies):
        return False
    return not ntv3_metadata() if name == "ntv3" else name in weights.FILES and bool(weights.missing(name, copies))


def _folder(name: str, for_gpu: bool) -> str:
    """Where a model's environment goes. Other packages, or other builds of them, get another folder: one may be in use."""
    name = SETUPS[name].shares or name
    with open(os.path.join(engine.folder(), SETUPS[name].requirements), encoding="utf-8") as fh:
        made = hashlib.sha1(repr((fh.read(), SETUPS[name], TORCH, OLD)).encode()).hexdigest()
    return os.path.join(home("environments"), f"{name}-{'gpu' if for_gpu else 'cpu'}-{made[:6]}")


def _installed(name: str, for_gpu: bool) -> str:
    """The folder of the model's environment, if there is a complete one that can use a GPU where it should; else ""."""
    for folder in [_folder(name, True)] + [_folder(name, False)] * (not for_gpu):
        with contextlib.suppress(OSError), open(os.path.join(folder, "ready"), encoding="utf-8") as fh:
            if fh.read() == folder:                                         # not one that was moved here from elsewhere
                return folder
    return ""


def _accept(model: Model, copies: List[object], accepted: bool) -> None:
    """Have a person accept the model's terms, once, before its weights are downloaded."""
    terms = SETUPS[model.name].terms
    note = os.path.join(weights.folder(model.name), "terms-accepted.txt") if terms else ""
    if not terms or os.path.exists(note):
        return
    if not accepted and (_elsewhere(model.name, copies) or not weights.missing(model.name, copies)):
        return                                                              # nothing to download
    if not accepted and ask(f"{terms}\nDo you accept them? Type yes or no:").lower() not in ("y", "yes"):
        raise ValueError(f"{terms}. If you accept them, run e2g.install({model.name!r}, accept_terms=True) first")
    with open(note, "w") as fh:
        fh.write(terms + "\n")


def _make(model: Model, for_gpu: bool) -> str:
    """An environment with the model's packages, made by uv."""
    setup, folder, uv = SETUPS[model.name], _folder(model.name, for_gpu), _uv()
    needs, free = setup.gigabytes + (1 if not setup.torch else 7 if for_gpu else 2), shutil.disk_usage(home()).free / 1e9
    if free < needs:
        raise ValueError(f"{model.title} needs {needs} GB of free space, and {home()} has {free:.1f} GB. Set the environment variable "
                         "E2GSCORE_HOME to a folder on a larger disk")
    env = _own(SETUPTOOLS_SCM_PRETEND_VERSION="0")                          # an archive does not say its version
    env.setdefault("UV_CACHE_DIR", home("uv-cache"))                        # beside the environments, off a small home disk
    env.setdefault("UV_PYTHON_INSTALL_DIR", home("pythons"))
    env.setdefault("UV_PYTHON_PREFERENCE", "only-managed")          # a cluster's login node may have a Python that its other computers lack
    print(f"This is the first time {model.title} runs on this computer. Setting it up takes a few minutes and up to {needs} GB, "
          f"once ({home()}).", file=sys.stderr)
    for other in glob.glob(os.path.join(glob.escape(folder.rsplit("-", 2)[0]) + "-*", "ready")):    # its older ones that nobody used for a month
        if time.time() - os.path.getmtime(other) > 30 * 86400:
            shutil.rmtree(os.path.dirname(other), ignore_errors=True)
    shutil.rmtree(folder, ignore_errors=True)                               # of a setup that was stopped
    python, old = _fitting(setup.python)
    env.setdefault("UV_TORCH_BACKEND", _build_of_torch(old, for_gpu))
    _run([uv, "venv", "--quiet", "--allow-existing", "--python", python, folder], "its Python could not be installed", env)
    instead = os.path.join(folder, "instead.txt")
    with open(instead, "w") as fh:
        fh.write("\n".join(setup.instead + ((OLD + setup.older if old else TORCH) if setup.torch else ())))
    pip = [uv, "pip", "install", "--quiet", "--python", _python(folder), "--override", instead]
    lists = ["-r", os.path.join(engine.folder(), setup.requirements), "PyYAML>=5.1", "pyfaidx>=0.8.1", "certifi"]
    for step in [lists + ["torch"] * setup.torch, *(["--no-deps", package] for package in setup.then)]:
        _run(pip + step, f"{model.title}'s packages could not be installed", env)
    _run([_python(folder), "-c", f"import yaml, pyfaidx, {setup.imports}"], f"{model.title}'s packages do not work together", env)
    with open(os.path.join(folder, "ready"), "w", encoding="utf-8") as fh:  # last: a setup that was stopped starts again
        fh.write(folder)
    return folder


def _fitting(python: str) -> Tuple[str, bool]:
    """The build of Python that fits this computer's chip, whichever one this Python was made for; and whether the computer is old."""
    if sys.platform == "win32":
        return f"cpython-{python}-windows-x86_64-none", False               # PCs with an ARM chip run it too
    if sys.platform == "darwin" and (platform.machine() == "arm64" or _says("sysctl", "-n", "hw.optional.arm64") == "1"):
        return f"cpython-{python}-macos-aarch64-none", False
    libc, version = platform.libc_ver()
    return python, sys.platform == "darwin" or libc == "glibc" and [int(n) for n in version.split(".")[:2]] < [2, 28]


def _build_of_torch(old: bool, for_gpu: bool) -> str:
    """The PyTorch for this computer's GPU, or for most GPUs when it is for another computer, or the much smaller one for no GPU."""
    if old or not for_gpu:
        return "cu121" if for_gpu else "cpu"
    chips = re.findall(r"^\d+\.\d+$", _says("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"), re.M)
    return "auto" if chips and min(map(float, chips)) >= 7.5 else "cu126"                           # the last for GPUs from before 2018


def _get_weights(model: Model, copies: List[object], folder: str) -> None:
    if _elsewhere(model.name, copies):
        return
    if model.name in weights.FILES:
        weights.download(model.name, model.title, copies)
    elif model.name == "ntv3" and not ntv3_metadata():
        fetch = [_python(folder), os.path.join(engine.folder(), "scripts", "fetch_ntv3.py"), "--root", _ntv3_folder()]
        how = (f"NTv3's weights need a free Hugging Face account. Accept their licence at {NTV3}, and make a token at "
               "https://huggingface.co/settings/tokens")
        print("Downloading NTv3's weights (3 GB)", file=sys.stderr)
        try:
            _run(fetch, how, _own())
        except RuntimeError:                                                # it needs an account that accepted the licence
            token = ask(how + ". Paste the token here:", secret=True)
            if not token:
                raise RuntimeError(f"{how}. Then set the environment variable HF_TOKEN to it and try again") from None
            _run(fetch, how, _own(HF_TOKEN=token))


def _python(folder: str) -> str:
    return os.path.join(folder, "Scripts", "python.exe") if os.name == "nt" else os.path.join(folder, "bin", "python")


def _has_gpu() -> bool:
    return bool(shutil.which("nvidia-smi")) or os.path.exists("/proc/driver/nvidia/version")


def _ntv3_folder() -> str:
    """Where NTv3's weights go. The licence asks to keep them private, so fetch_ntv3.py makes this folder, for its owner only."""
    return os.path.join(home("weights"), "ntv3")


def ntv3_metadata() -> Optional[str]:
    """track_metadata.json of the NTv3 weights on this computer, if they are here."""
    root = os.environ.get("NTV3_WEIGHTS") or _ntv3_folder()
    found = sorted(glob.glob(os.path.join(root, "NTv3_tracks_1mb", "*", "track_metadata.json")))
    return found[-1] if found else None


@contextlib.contextmanager
def _alone(model: Model):
    """One process at a time sets a model up; the others wait for it. The lock goes with its process."""
    try:
        lock = open(os.path.join(home("environments"), (SETUPS[model.name].shares or model.name) + ".lock"), "w")
    except PermissionError:
        raise ValueError(f"{model.title} is not set up in {home()}, and that folder belongs to someone else. Ask them to run "
                         f"e2g.install({model.name!r}), or set E2GSCORE_HOME to a folder of your own") from None
    with lock as fh:
        if not _locked(fh):
            print(f"Another program is setting up {model.title}. Waiting for it...", file=sys.stderr)
            while not _locked(fh):
                time.sleep(2)
        yield


def _locked(fh) -> bool:
    """Lock a file, unless another process has."""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    except OSError:                                                         # a disk without locks
        pass
    return True


def _uv() -> str:
    try:
        from uv import find_uv_bin
        return find_uv_bin()
    except (ImportError, FileNotFoundError):
        found = shutil.which("uv")
        if not found:
            raise RuntimeError("setting up a model needs uv: pip install uv") from None
        return found


def _says(*command: str) -> str:
    """What a command prints, or "" where there is no such command."""
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, text=True, **_quietly()).stdout.strip()
    except OSError:
        return ""


def _run(command, problem, env) -> None:
    """A step that can take minutes, with a dot every few seconds to show that it is alive."""
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as messages:
        process = subprocess.Popen(command, env=env, cwd=home(), stdout=messages, stderr=messages, **_quietly())      # not in a person's project
        try:
            while process.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
                    break
                print(".", end="", file=sys.stderr, flush=True)
            status = process.returncode
        finally:
            if process.poll() is None:                                      # interrupted
                process.kill()
                process.wait()
        messages.seek(0)
        said = messages.read().strip()
    if status and "certificate" in said.lower() and "UV_NATIVE_TLS" not in env:     # a network that checks its traffic has its own
        _run(command, problem, dict(env, UV_NATIVE_TLS="true"))
    elif status:
        raise RuntimeError(f"{problem}:\n{said[-3000:]}")
