#!/usr/bin/env python3
"""MuLaCover Engine — RunPod Serverless handler (re-creation engine v2).

Ron's re-creation lane v2 (built Dec 17, 2026 after ACE-Step 1.5 cover,
Job #3, was judged noisy with the melody only loosely kept). MuLaCover
(HeartMuLa team) is purpose-built for this: the reference MP3 is first
transcribed into a symbolic lead sheet (melody + chords + optional drums
via YourMT3 + ChordNet), then the HeartMuLa text-to-song backbone
re-sings the song in a new style from that lead sheet + pasted lyrics +
style tags. That symbolic step is the architectural fix for ACE-Step's
audio-to-audio cover losing the melody.

Job input:

    {
      "audio_b64": "…",            # reference song (MP3/WAV, base64)
      "filename":  "song.mp3",
      "lyrics":    "[Verse]\n…",   # REQUIRED, section-tagged
      "tags":      "topic:[…]; genre:[EDM, dance]; instrument:[…]; mood:[…]",
      "seed":      42,             # optional
      "temperature": 1.0,          # optional, CLI defaults
      "topk":      250,            # optional
      "cfg_scale": 1.5,            # optional
      "max_audio_length_ms": 360000  # optional (MuLaCover default cap)
    }

Job output:

    {
      "audio_base64": "…",   # recreated track, MP3 192 kbps
      "format": "mp3", "bytes": …, "duration_s": …,
      "model": "MuLaCover", "params": {…}, "elapsed_s": …
    }

All weights are baked into the image at build time (see Dockerfile /
bake_models.py) — a cold worker downloads NOTHING at job time, and
nothing is ever downloaded on Ron's phone or on the Muse VM.

License note: MuLaCover code is Apache-2.0; the official weights and
generated outputs are CC BY-NC 4.0 / MODEL_LICENSE (non-commercial).
This engine is for Ron's personal use.
"""

import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CKPT = Path(os.environ.get("MULACOVER_CKPT", "/opt/mulacover/ckpt"))
WORK_ROOT = Path(os.environ.get("MULACOVER_WORK", "/tmp/mulacover"))
VENV_PY = os.environ.get("MULACOVER_PYTHON", "/opt/mulacover/.venv/bin/python")


def run(cmd, timeout=None, env=None):
    proc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=env)
    return proc.returncode, proc.stdout, proc.stderr


def ffprobe_duration(path):
    rc, out, _ = run(["ffprobe", "-v", "error", "-show_entries",
                      "format=duration", "-of",
                      "default=noprint_wrappers=1:nokey=1", str(path)])
    if rc != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def handler(job):
    started = time.time()
    job_input = job.get("input") or {}
    audio_b64 = job_input.get("audio_b64") or job_input.get("audio_base64")
    if not audio_b64:
        return {"error": "no audio: send audio_b64 (the reference song)"}
    lyrics = job_input.get("lyrics") or ""
    if not lyrics.strip():
        return {"error": "no lyrics: MuLaCover requires pasted, "
                         "section-tagged lyrics"}
    tags = job_input.get("tags") or ""
    if not tags.strip():
        return {"error": "no tags: MuLaCover requires a one-line style "
                         "tags string (topic/genre/instrument/mood)"}

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="mulacover-", dir=str(WORK_ROOT)))
    filename = job_input.get("filename", "reference.mp3")
    src = workdir / filename
    src.write_bytes(base64.b64decode(audio_b64))
    lyrics_path = workdir / "lyrics.txt"
    lyrics_path.write_text(lyrics, encoding="utf-8")
    tags_path = workdir / "tags.txt"
    tags_path.write_text(tags, encoding="utf-8")
    out_wav = workdir / "cover.wav"
    symbolic_dir = workdir / "transcribed"

    seed = int(job_input.get("seed", 42))
    cmd = [VENV_PY, "-m", "mulacover.cli",
           "--model_path", str(CKPT),
           "--ref_audio", str(src),
           "--lyrics", str(lyrics_path),
           "--tags", str(tags_path),
           "--symbolic_save_dir", str(symbolic_dir),
           "--save_path", str(out_wav),
           "--device", "cuda:0",
           "--seed", str(seed),
           "--temperature", str(float(job_input.get("temperature", 1.0))),
           "--topk", str(int(job_input.get("topk", 250))),
           "--cfg_scale", str(float(job_input.get("cfg_scale", 1.5))),
           "--disable_progress"]
    if job_input.get("max_audio_length_ms"):
        cmd += ["--max_audio_length_ms",
                str(int(job_input["max_audio_length_ms"]))]
    if job_input.get("bpm"):
        cmd += ["--bpm", str(float(job_input["bpm"]))]

    # Upstream README: launch with LD_LIBRARY_PATH unset so PyTorch uses
    # the CUDA libraries shipped in its wheel, not a stray toolkit path.
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    rc, stdout, stderr = run(cmd, timeout=3300, env=env)
    if rc != 0 or not out_wav.exists():
        return {"error": f"mulacover failed (rc={rc})",
                "stderr_tail": stderr[-1500:], "stdout_tail": stdout[-500:],
                "elapsed_s": round(time.time() - started, 2)}

    mp3 = workdir / "cover.mp3"
    rc, _, err = run(["ffmpeg", "-y", "-v", "error", "-i", str(out_wav),
                      "-ac", "2", "-ar", "44100", "-b:a", "192k", str(mp3)],
                     timeout=600)
    if rc != 0:
        return {"error": f"mp3 encode failed (rc={rc}): {err[-400:]}"}
    data = mp3.read_bytes()
    symbolic = sorted(p.name for p in symbolic_dir.glob("*")) \
        if symbolic_dir.is_dir() else []
    return {
        "audio_base64": base64.b64encode(data).decode("ascii"),
        "format": "mp3",
        "bytes": len(data),
        "duration_s": ffprobe_duration(mp3),
        "model": "MuLaCover",
        "params": {"seed": seed, "tags": tags,
                   "temperature": float(job_input.get("temperature", 1.0)),
                   "topk": int(job_input.get("topk", 250)),
                   "cfg_scale": float(job_input.get("cfg_scale", 1.5))},
        "symbolic_files": symbolic,
        "elapsed_s": round(time.time() - started, 2),
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        # Build-time smoke test: imports, CLI, baked weights, tools.
        import torch
        from mulacover import MuLaCoverGenPipeline  # noqa: F401
        assert torch.__version__, "torch missing"
        for rel in ("MuLaCover/config.json", "MuLaCover/tokenizer.json",
                    "HeartCodec-oss", "Qwen3-Embedding-0.6B",
                    "SymbolicTranscriptor/yourmt3/last.ckpt"):
            p = CKPT / rel
            assert p.exists(), f"baked checkpoint missing: {rel}"
        chord = list((CKPT / "SymbolicTranscriptor/chord").glob("*.best.sdict"))
        assert len(chord) == 5, f"expected 5 ChordNet files, got {len(chord)}"
        import shutil
        for tool in ("ffmpeg", "ffprobe"):
            assert shutil.which(tool), f"missing tool {tool}"
        print("selftest ok: torch", torch.__version__,
              "| chord files:", len(chord))
    else:
        import runpod
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        runpod.serverless.start({"handler": handler})
