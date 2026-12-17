# MuLaCover Engine

RunPod Serverless worker for the **re-creation lane v2** of Ron's Afro
Beats / remix app: send a reference song + pasted lyrics + style tags,
get back the same song **rebuilt by AI** — new beat, new drums, new
instruments — with the melody and song form kept recognisably.
Powered by [MuLaCover](https://github.com/HeartMuLa/MuLaCover)
(HeartMuLa team): the reference is transcribed into a symbolic lead
sheet (melody + chords + optional drums, via YourMT3 + ChordNet) and
the HeartMuLa text-to-song backbone re-sings it in the new style.

This lane replaces the ACE-Step 1.5 `cover` lane (Job #3), whose
audio-to-audio conditioning kept the melody only loosely and was
judged noisy. The symbolic lead-sheet step is the fix.

## Job contract

Input (`input` object):

| field | notes |
|---|---|
| `audio_b64` | reference song, base64 (MP3/WAV) — required |
| `lyrics` | **required** — pasted, section-tagged (`[Verse]`, `[Chorus]`, …); MuLaCover does not generate lyrics |
| `tags` | **required** — one line: `topic:[…]; genre:[…]; instrument:[…]; mood:[…]` |
| `seed` | default 42 |
| `temperature`, `topk`, `cfg_scale` | optional; CLI defaults 1.0 / 250 / 1.5 |
| `max_audio_length_ms` | optional generation cap (songs up to ~6 min) |
| `bpm` | optional override of automatic BPM estimation |

Output: `audio_base64` (MP3, 192 kbps, 44.1 kHz stereo) + metadata
(model, params actually applied, duration, elapsed seconds, and the
list of transcribed symbolic files the run produced).

## Weights & downloads

All weights (MuLaCover, HeartCodec-oss, Qwen3-Embedding-0.6B, YourMT3,
five ChordNet checkpoints) are baked into the image during the GitHub
Actions build (`bake_models.py`). A cold worker downloads nothing at
job time; nothing downloads on the user's phone or local machine either.

## Endpoint

RunPod Serverless, GPU `AMPERE_24`, workersMin 0 (scale-to-zero,
$0 idle), workersMax 3 — same pattern as the `afro-remix-engine` and
`afro-recreate-engine` lanes.

## License

MuLaCover code: Apache-2.0. Official MuLaCover **weights and generated
outputs: CC BY-NC 4.0 + `MODEL_LICENSE` — non-commercial use only**
without separate written authorization from MuLa Labs. This engine is
run for personal use.
