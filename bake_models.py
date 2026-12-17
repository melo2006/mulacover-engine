#!/usr/bin/env python3
"""Bake all MuLaCover weights into the image — build time only.

Runs inside the GitHub Actions image build. Layout mirrors the upstream
README / generation guide exactly:

  HeartMuLa/MuLaCover                  -> ckpt/MuLaCover/
  Qwen/Qwen3-Embedding-0.6B            -> ckpt/Qwen3-Embedding-0.6B/
  HeartMuLa/HeartCodec-oss-20260123    -> ckpt/HeartCodec-oss/
  YourMT3 checkpoint (HF space file)   -> ckpt/SymbolicTranscriptor/yourmt3/last.ckpt
  5 ChordNet checkpoints (GitHub raw)  -> ckpt/SymbolicTranscriptor/chord/*.best.sdict

A cold RunPod worker downloads nothing at job time; nothing ever
downloads on Ron's phone or on the Muse VM.
"""
import hashlib
import os
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

CKPT = Path(os.environ.get("MULACOVER_CKPT", "/opt/mulacover/ckpt"))
CKPT.mkdir(parents=True, exist_ok=True)

snapshot_download(repo_id="HeartMuLa/MuLaCover",
                  local_dir=str(CKPT / "MuLaCover"))
snapshot_download(repo_id="Qwen/Qwen3-Embedding-0.6B",
                  local_dir=str(CKPT / "Qwen3-Embedding-0.6B"))
snapshot_download(repo_id="HeartMuLa/HeartCodec-oss-20260123",
                  local_dir=str(CKPT / "HeartCodec-oss"))

# Verify the MuLaCover shards against the upstream checksum file when present.
sums = CKPT / "MuLaCover" / "SHA256SUMS"
if sums.exists():
    bad = []
    for line in sums.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        name = name.lstrip("*")
        f = CKPT / "MuLaCover" / name
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            bad.append(name)
    assert not bad, f"MuLaCover checksum mismatch: {bad}"
    print("MuLaCover SHA256SUMS verified")

YOURMT3_URL = (
    "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/"
    "2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/"
    "checkpoints/last.ckpt")
CHORD_BASE = ("https://raw.githubusercontent.com/music-x-lab/"
              "ISMIR2019-Large-Vocabulary-Chord-Recognition/master/cache_data/")
CHORD_TMPL = "joint_chord_net_ismir_naive_v1.0_reweight(0.0,10.0)_s{fold}.best.sdict"


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("fetch:", url, "->", dest)
    urllib.request.urlretrieve(url, dest)
    assert dest.stat().st_size > 100_000, f"suspiciously small: {dest}"


fetch(YOURMT3_URL, CKPT / "SymbolicTranscriptor/yourmt3/last.ckpt")
for fold in range(5):
    name = CHORD_TMPL.format(fold=fold)
    fetch(CHORD_BASE + name, CKPT / "SymbolicTranscriptor/chord" / name)

for rel in ("MuLaCover/config.json", "MuLaCover/tokenizer.json",
            "HeartCodec-oss", "Qwen3-Embedding-0.6B",
            "SymbolicTranscriptor/yourmt3/last.ckpt"):
    assert (CKPT / rel).exists(), f"missing baked checkpoint {rel}"
print("bake complete")
