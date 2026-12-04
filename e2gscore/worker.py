"""The other end of environments.run(): this file runs in a model's own Python environment and scores one job after another.

It reads the name of a folder from its input, scores the job in FOLDER/jobs.json, writes FOLDER/answer.json, and prints the name again. What it
prints before that is for the person. The model stays loaded for the next job. After ten minutes without one, the process ends, which frees the
GPU.

The package is loaded from its own folder here, so nothing else of the calling Python gets in.
"""
import importlib.util
import json
import os
import queue
import signal
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
IDLE = 600                              # seconds


def load_package():
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]      # its files are no modules of their own
    spec = importlib.util.spec_from_file_location("e2gscore", os.path.join(HERE, "__init__.py"),
                                                  submodule_search_locations=[HERE])
    package = importlib.util.module_from_spec(spec)
    sys.modules["e2gscore"] = package
    spec.loader.exec_module(package)


def answer(folder):
    from e2gscore import environments
    with open(os.path.join(folder, "jobs.json")) as fh:
        jobs = json.load(fh)
    try:
        out = {"scores": environments.run_here(jobs)}
    except ValueError as exc:           # a wrong setting or input: a message for the caller, not a traceback
        out = {"error": str(exc)}
    with open(os.path.join(folder, "answer.json"), "w") as fh:
        json.dump(out, fh)


def listen(requests, folders):
    for line in requests:
        folders.put(line.strip())
    os._exit(0)                         # the calling Python has ended


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl-C is for the calling Python, which stops this process
    # on Windows, a library that looks at the standard input while a thread reads it waits for that thread: read a copy instead
    requests = os.fdopen(os.dup(0), encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    load_package()
    folders = queue.Queue()
    threading.Thread(target=listen, args=(requests, folders), daemon=True).start()
    while True:
        try:
            folder = folders.get(timeout=IDLE)
        except queue.Empty:
            os._exit(0)
        answer(folder)
        print(folder, flush=True)


if __name__ == "__main__":
    main()
