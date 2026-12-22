"""Fetches a few test clips from three open speech datasets on Hugging Face.

Single clips through Hugging Face's dataset viewer, not whole datasets. Each is
converted to what the agent takes (16 kHz, mono, 16-bit) and saved in
clips/samples/<set>/, with what was really said in clips/samples/samples.json.

  india       Indian-accented English. WillHeld/india_accent_cv: Mozilla Common
              Voice clips labelled "India and South Asia". CC0.
  hinglish    Hindi-English mixed speech. Trelis/CoSHE-500. CC BY-NC 4.0.
  hesitation  "uh", "you know", restarts. amaai-lab/DisfluencySpeech, re-recorded
              Switchboard phone conversations (American English). Apache 2.0.
  us          US-accented English, the agent's real callers. WillHeld/us_accent_cv:
              Mozilla Common Voice clips labelled "United States English". CC0.

    uv run python get_samples.py                          # 10 clips per set
    uv run python get_samples.py --sets us --per-set 20   # just the US set
"""

import argparse
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from listen import RATE

OUT = Path(__file__).parent.parent / "clips" / "samples"
VIEWER = "https://datasets-server.huggingface.co/rows"

SETS = {
    # name: (dataset, split, rows in the split, column with what was said, licence)
    "india": ("WillHeld/india_accent_cv", "train", 91_510, "sentence", "CC0 1.0 (Mozilla Common Voice)"),
    "hinglish": ("Trelis/CoSHE-500", "eval", 500, "transcription", "CC BY-NC 4.0"),
    "hesitation": ("amaai-lab/DisfluencySpeech", "test", 250, "transcript_a", "Apache 2.0"),
    "us": ("WillHeld/us_accent_cv", "train", 49_066, "sentence", "CC0 1.0 (Mozilla Common Voice)"),
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "voice-agent-latency-test"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    """Band-limited resampling of a whole clip, through its spectrum."""
    if rate == to:
        return audio
    n = int(round(len(audio) * to / rate))
    spectrum = np.fft.rfft(audio)
    keep = min(len(spectrum), n // 2 + 1)
    out = np.zeros(n // 2 + 1, dtype=complex)
    out[:keep] = spectrum[:keep]
    return np.fft.irfft(out, n) * (n / len(audio))


def main():
    args = argparse.ArgumentParser(description="Fetch test clips from open speech datasets")
    args.add_argument("--per-set", type=int, default=10)
    args.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    args = args.parse_args()

    index = OUT / "samples.json"
    refs, total = (json.loads(index.read_text()) if index.exists() else {}), 0  # keep earlier sets
    for name in args.sets:
        dataset, split, rows, text_column, licence = SETS[name]
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        # Spread across the split, for different speakers and topics.
        for i, row_number in enumerate(range(0, rows, rows // args.per_set)[: args.per_set]):
            query = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": split,
                                            "offset": row_number, "length": 1})
            row = json.loads(fetch(f"{VIEWER}?{query}"))["rows"][0]["row"]
            wav = fetch(row["audio"][0]["src"])  # a short-lived link to the one clip
            total += len(wav)
            audio, rate = sf.read(io.BytesIO(wav), dtype="float64", always_2d=True)
            audio = resample(audio.mean(axis=1), rate, RATE)
            path = folder / f"{name}_{i + 1:02d}.wav"
            sf.write(path, np.clip(audio * 32767, -32768, 32767).astype(np.int16), RATE, subtype="PCM_16")
            refs[f"samples/{name}/{path.stem}"] = {
                "said": row[text_column], "dataset": dataset, "split": split, "row": row_number,
                "licence": licence, "seconds": round(len(audio) / RATE, 1),
            }
            print(f"  {path.relative_to(OUT.parent)}  {len(audio) / RATE:5.1f} s  {row[text_column][:70]}")
            time.sleep(0.3)  # be gentle with the viewer
    index.write_text(json.dumps(refs, indent=1, ensure_ascii=False))
    print(f"\nDownloaded {total / 1e6:.1f} MB; {len(refs)} clips listed in {index}")


if __name__ == "__main__":
    sys.exit(main())
