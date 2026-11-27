#!/usr/bin/env python3
"""Fetch the pinned NTv3 files into <root>/NTv3_tracks_1mb/<revision>/ and <root>/NTv3_pretrained/<revision>/, checking
every sha256 that backend_ntv3 pins. The repos are gated: needs a Hugging Face login with access (`hf auth login`).
The weights are under InstaDeep's non-commercial licence: keep <root> private (a <root> this script creates is
chmod 700) and never commit it.

    python3 scripts/fetch_ntv3.py --root <dir>
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import backend_ntv3 as B  # noqa: E402
from backends_shared import file_sha256  # noqa: E402

MODEL_FILES = ("config.json", "track_metadata.json", "vocab.json", "model.safetensors", "MODEL-LICENSE.md", "README.md",
               "jax_model/roundtrip_fixture.npz")
CODE_FILES = ("modeling_ntv3.py", "configuration_ntv3.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the folder NTV3_WEIGHTS will name")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        os.makedirs(root, mode=0o700)
    for repo, rev, files, sub in ((B.REPO, B.REVISION, MODEL_FILES, "NTv3_tracks_1mb"),
                                  (B.CODE_REPO, B.CODE_REVISION, CODE_FILES, "NTv3_pretrained")):
        out = os.path.join(root, sub, rev)
        for f in files:
            dst = os.path.join(out, f)
            if not os.path.isfile(dst):
                # local_dir: straight into <root>, never through ~/.cache
                hf_hub_download(repo, f, revision=rev, local_dir=out)
            want = B.SHA256.get(os.path.basename(f))
            if want and file_sha256(dst) != want:
                print(f"FAIL {dst}: sha256 does not match the pinned value")
                return 1
            print(f"ok  {dst}")
    print(f"set NTV3_WEIGHTS={root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
