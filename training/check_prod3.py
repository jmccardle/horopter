# SPDX-License-Identifier: MIT
"""Byte-identity check for the beta-3 data builder: rebuild data/v3/prod3 with training/data/build_prod3.py and compare
it with a reference build (the one beta-3 was trained on).

    python training/check_prod3.py --reference $HOROPTER_DATA/data/v3/prod3 --bench bench.jsonl --sharc sharc_train.json \
        [--data_root $HOROPTER_DATA] [--work /tmp/prod3_check]

The rebuild runs in --work (CPU only; inputs are linked from --data_root, nothing there is written). Compared:
  raw sha256     data/v3/e47/pool_e47.jsonl, data/v3/e47/policy_v3_dev.jsonl
  decompressed   targets/e47.jsonl.gz, lengths/e47.json.gz, evidence_prod3.jsonl.gz (gzip headers carry a timestamp,
                 so the compressed bytes differ by design; the decompressed bytes must not)
  json           manifest.json, minus built_e47.by / built_e47.args (they record where and how it was built)
  links          the symlinked E34 files resolve to the same targets
Exit status 0 when everything matches, 1 otherwise. The per-file hashes are printed.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def raw(p):
    return Path(p).read_bytes()


def unz(p):
    with gzip.open(p, "rb") as f:
        return f.read()


def manifest(p):
    m = json.load(open(p))
    m.get("built_e47", {}).pop("by", None)
    m.get("built_e47", {}).pop("args", None)
    return json.dumps(m, sort_keys=True).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="the reference data/v3/prod3 directory")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--sharc", required=True)
    ap.add_argument("--data_root", default=None, help="holds data/v3/prod and data/v3/e38 (default: reference/../../..)")
    ap.add_argument("--work", default="prod3_check")
    ap.add_argument("--tokenizer", default="jhu-clsp/ettin-encoder-1b")
    a = ap.parse_args()
    ref = Path(a.reference).resolve()
    root = Path(a.data_root).resolve() if a.data_root else ref.parents[2]
    work = Path(a.work).resolve()
    (work / "data/v3/e47").mkdir(parents=True, exist_ok=True)
    for d in ("prod", "e38"):
        link = work / "data/v3" / d
        if not link.exists():
            os.symlink(root / "data/v3" / d, link)
    cmd = [sys.executable, str(HERE / "data/build_prod3.py"), "--data_root", str(work), "--bench", a.bench,
           "--sharc", a.sharc, "--tokenizer", a.tokenizer]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    out, ref_e47 = work / "data/v3/prod3", ref.parent / "e47"
    checks = [("pool_e47.jsonl", raw, work / "data/v3/e47/pool_e47.jsonl", ref_e47 / "pool_e47.jsonl"),
              ("policy_v3_dev.jsonl", raw, work / "data/v3/e47/policy_v3_dev.jsonl", ref_e47 / "policy_v3_dev.jsonl"),
              ("targets/e47.jsonl.gz", unz, out / "targets/e47.jsonl.gz", ref / "targets/e47.jsonl.gz"),
              ("lengths/e47.json.gz", unz, out / "lengths/e47.json.gz", ref / "lengths/e47.json.gz"),
              ("evidence_prod3.jsonl.gz", unz, out / "evidence_prod3.jsonl.gz", ref / "evidence_prod3.jsonl.gz"),
              ("manifest.json (minus built_e47.by/args)", manifest, out / "manifest.json", ref / "manifest.json")]
    ok = True
    for name, fn, new, old in checks:
        hn, ho = sha(fn(new)), sha(fn(old))
        ok &= hn == ho
        print(f"{'OK  ' if hn == ho else 'DIFF'} {name}\n       rebuilt   {hn}\n       reference {ho}")
    for sub in ("targets", "lengths"):
        for f in sorted((ref / sub).iterdir()):
            if f.is_symlink():
                same = (out / sub / f.name).resolve() == f.resolve()
                ok &= same
                print(f"{'OK  ' if same else 'DIFF'} link {sub}/{f.name}")
    for f in ("eval_a25_dev.jsonl", "eval_a25_test.jsonl", "eval_a25_split.json"):
        same = (out / f).resolve() == (ref / f).resolve()
        ok &= same
        print(f"{'OK  ' if same else 'DIFF'} link {f}")
    print("BYTE-IDENTICAL" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
