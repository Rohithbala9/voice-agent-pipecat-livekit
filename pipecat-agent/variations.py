"""Piece 6: the agent with different callers and lines.

One call per variation (call_test.run_call), then a comparison:

  yours, clean        your five recordings on a clean line: the baseline
  yours, busy room    the same, with several people talking in the background, 15 dB below you
  yours, loud room    the same babble, only 5 dB below you
  yours, phone line   your recordings as a phone line carries them: 300-3,400 Hz, 8-bit mu-law
  Indian accents      10 Common Voice clips (get_samples.py)
  Hinglish            10 Hindi-English clips
  hesitations         10 clips full of "uh", "you know" and restarts (one American speaker)
  US accents          20 Common Voice clips: the agent's real callers
  US, phone line      the same 20 as a phone line carries them

For each: how often Flux cut the caller off, how often a draft's reply was kept,
turn over and first word at p50/p95 (from turns that weren't cut off, leaving
out the run's very first LLM request), and the share of words Flux got wrong
(word error rate): against what was really said for the downloaded clips, and
against what Flux heard on the clean line for your noisy recordings.

    uv run python variations.py
    uv run python variations.py --sets clean india

Sends the clips to Deepgram and the transcripts to the LLM.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger

from call_test import CLIPS, TURNS, load_clip, need_keys, print_report, run_call

SAMPLES = CLIPS / "samples"
OUT = Path(__file__).parent / "out" / "variations"
RATE = 16_000

# Background talkers in the babble. More voices blur into a murmur, fewer
# sound like one competing conversation. 6 is a busy room.
BABBLE_VOICES = 6

# Words a transcript may keep or drop without changing what the caller meant.
FILLERS = {"uh", "um", "uhm", "hmm", "mm", "mhm", "er", "ah"}


def speech_level(clips: list[np.ndarray]) -> float:
    """RMS of the caller's speech, over the 10 ms blocks louder than -45 dB."""
    blocks = np.concatenate([c[: len(c) // 160 * 160].reshape(-1, 160) for c in clips]).astype(np.float64)
    rms = np.sqrt((blocks ** 2).mean(axis=1))
    return float(np.sqrt((rms[rms > 32768 * 10 ** (-45 / 20)] ** 2).mean()))


def babble(seconds: float = 30.0) -> np.ndarray:
    """Several strangers talking at once, from the downloaded clips, at unit RMS."""
    rng = np.random.default_rng(7)  # the same room every run
    voices = [load_clip(f"samples/{s}/{s}_{i:02d}").astype(np.float64)
              for s in ("india", "hesitation") for i in range(1, 11)]
    n, room = int(seconds * RATE), np.zeros(int(seconds * RATE))
    for _ in range(BABBLE_VOICES):
        stream = np.concatenate([voices[i] / (np.sqrt((voices[i] ** 2).mean()) + 1e-9)
                                 for i in rng.permutation(len(voices))])
        start = rng.integers(0, len(stream) - n)
        room += stream[start:start + n]
    return room / np.sqrt((room ** 2).mean())


def phone_line(audio: np.ndarray) -> np.ndarray:
    """What a phone call carries: 300-3,400 Hz, then 8-bit mu-law (G.711)."""
    spectrum = np.fft.rfft(audio.astype(np.float64))
    hz = np.fft.rfftfreq(len(audio), 1 / RATE)
    spectrum[(hz < 300) | (hz > 3400)] = 0
    x = np.clip(np.fft.irfft(spectrum, len(audio)) / 32768, -1, 1)
    mu = 255.0
    y = np.round(np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu) * 127) / 127
    return (np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu * 32767).astype(np.int16)


def words(text: str) -> list[str]:
    text = re.sub(r"[-\u2013\u2014]", " ", text.lower()).replace("'", "").replace("\u2019", "")
    return [w for w in re.sub(r"[^\w\s]", " ", text).split() if w not in FILLERS]


def word_error_rate(said: str, heard: str) -> tuple[int, int]:
    """(words wrong, words said): substitutions, deletions and insertions."""
    ref, hyp = words(said), words(heard)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def variations() -> dict[str, dict]:
    """name -> {label, clips, noise, reference}; built lazily so a missing set only fails itself."""
    mine = lambda: {name: load_clip(name) for name in TURNS}
    level = lambda: speech_level(list(mine().values()))
    samples = lambda folder: {f"samples/{folder}/{p.stem}": load_clip(f"samples/{folder}/{p.stem}")
                              for p in sorted((SAMPLES / folder).glob("*.wav"))}
    return {
        "clean": {"label": "yours, clean", "clips": mine, "reference": "clean"},
        "busy": {"label": "yours, busy room (15 dB)", "clips": mine, "reference": "clean",
                 "noise": lambda: babble() * level() / 10 ** (15 / 20)},
        "loud": {"label": "yours, loud room (5 dB)", "clips": mine, "reference": "clean",
                 "noise": lambda: babble() * level() / 10 ** (5 / 20)},
        "phone": {"label": "yours, phone line", "reference": "clean",
                  "clips": lambda: {name: phone_line(audio) for name, audio in mine().items()}},
        "india": {"label": "Indian accents", "clips": lambda: samples("india"), "reference": "said"},
        "hinglish": {"label": "Hinglish", "clips": lambda: samples("hinglish"), "reference": None},
        "hesitation": {"label": "hesitations", "clips": lambda: samples("hesitation"), "reference": "said"},
        "us": {"label": "US accents", "clips": lambda: samples("us"), "reference": "said"},
        "us_phone": {"label": "US accents, phone line", "reference": "said",
                     "clips": lambda: {name: phone_line(audio) for name, audio in samples("us").items()}},
    }


def summarise(calls: dict[str, dict], refs: dict) -> None:
    pct = lambda v, q: f"{np.percentile(v, q):5.0f}" if v else "    -"
    print(f"\n{'variation':26} {'turns':>5} {'cut off':>8} {'no reply':>9} {'draft kept':>11} "
          f"{'turn over p50/p95':>18} {'first word p50/p95':>19} {'words wrong':>12}")
    first = True
    clean_heard = {t["turn"]: " ".join(t["heard"]) for t in calls.get("clean", {}).get("turns", [])}
    for name, call in calls.items():
        turns = call["turns"]
        timed = [t for i, t in enumerate(turns)
                 if not t["cut_off"] and t["first_word_ms"] is not None and not (first and i == 0)]
        first = False
        wrong = total = 0
        for t in turns:
            reference = call["reference"]
            said = refs.get(t["turn"], {}).get("said") if reference == "said" else \
                clean_heard.get(t["turn"].split("/")[-1]) if reference == "clean" else None
            if said:
                w, n = word_error_rate(said, " ".join(t["heard"]))
                wrong, total = wrong + w, total + n
        over = [t["turn_over_ms"] for t in timed]
        heard = [t["first_word_ms"] for t in timed]
        print(f"{call['label']:26} {len(turns):5} {sum(t['cut_off'] for t in turns):8} "
              f"{sum(t['first_word_ms'] is None for t in turns):9} "
              f"{sum(t['draft'] == 'kept' for t in turns):6} of {len(turns):<2} "
              f"{pct(over, 50)} / {pct(over, 95)}     {pct(heard, 50)} / {pct(heard, 95)}  "
              f"{(f'{wrong / total:10.0%}' if total else '         -')}")
    print("Times in ms from the caller's last sound, over turns that weren't cut off. With 4-10 turns "
          "a set, p95 is close to the worst turn.")


async def main():
    args = argparse.ArgumentParser(description="Run the agent with different callers and lines")
    args.add_argument("--sets", nargs="+", choices=list(variations()), default=list(variations()))
    args.add_argument("--llm", choices=["haiku", "qwen"], default="haiku")
    args = args.parse_args()
    need_keys(args.llm)

    refs_path = SAMPLES / "samples.json"
    refs = json.loads(refs_path.read_text()) if refs_path.exists() else {}
    calls = {}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"variations_{args.llm}_{time.strftime('%H%M%S')}.json"
    for name in args.sets:
        v = variations()[name]
        print(f"\n=== {v['label']}")
        try:
            noise = v["noise"]() if "noise" in v else None
            call = await run_call(v["clips"](), args.llm, label=v["label"], noise=noise)
        except Exception as e:  # one broken set shouldn't lose the others
            print(f"  {v['label']} failed: {e!r}")
            continue
        call["reference"] = v["reference"]
        calls[name] = call
        print_report(call)
        path.write_text(json.dumps(calls, indent=1, ensure_ascii=False))  # saved after every set

    summarise(calls, refs)
    if "hinglish" in calls:
        print("\nHinglish, what was said and what Flux heard (English-only model):")
        for t in calls["hinglish"]["turns"][:3]:
            print(f"  said:  {refs.get(t['turn'], {}).get('said', '')[:110]}")
            print(f"  heard: {' '.join(t['heard'])[:110]}\n")
    print(f"Results saved in {path}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    asyncio.run(main())
