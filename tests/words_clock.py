"""Re-times a us_run.py run from its recordings: caller's last word -> agent's first word.

The call tests start the clock at the last sound above -45 dB. Five of the 20 US
clips have a click or noise 0.5-1.6 s after the last word, so that clock starts
late and every wait on them comes out too short. Here both ends use one rule:
speech is within 25 dB of that speaker's loudest 150 ms (caller: for 60 ms or
more, so a click doesn't count).

    python words_clock.py <run folder> <clips folder>   (prints one JSON line)
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np


def level(samples, rate):
    step = rate // 100
    blocks = samples[:len(samples) // step * step].reshape(-1, step).astype(np.float32) / 32768
    return 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) + 1e-9)


def speaking(db, min_run):
    loudest = np.convolve(db, np.ones(15) / 15, "valid").max()
    on, out, run = db > loudest - 25, np.zeros(len(db), bool), 0
    for i, v in enumerate(np.append(on, False)):
        if v:
            run += 1
        else:
            if run >= min_run:
                out[i - run:i] = True
            run = 0
    return out


def read(path):
    with wave.open(str(path)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), np.int16).reshape(-1, f.getnchannels()), f.getframerate()


run, clips, found = Path(sys.argv[1]), Path(sys.argv[2]), {}
ends = {}
for p in sorted(clips.glob("us_*.wav")):
    audio, rate = read(p)
    ends[p.stem] = int(np.flatnonzero(speaking(level(audio[:, 0], rate), 6))[-1] + 1) * 10
for text in sorted(run.glob("*.txt")):
    line = next((x for x in text.read_text().splitlines() if x.startswith("ROWS ")), None)
    wavs = list((run / text.stem).glob("*.wav"))
    if not line or len(wavs) != 1:
        print("SKIPPED", text.name, len(wavs)); continue
    rows, (audio, rate) = json.loads(line[5:])["rows"], read(wavs[0])
    agent = np.flatnonzero(speaking(level(audio[:, 1], rate), 2)) * 10
    for i, r in enumerate(rows):
        start = r["start"] * 1000
        stop = rows[i + 1]["start"] * 1000 if i + 1 < len(rows) else 1e12
        said = agent[(agent >= start) & (agent < stop)] - start
        after = said[said >= ends[r["clip"]]]
        # Any agent sound at all while the caller is still going, however faint: a
        # reply that starts and backs off at once is still a cut-in.
        sound = level(audio[:, 1], rate)[int(start / 10):int((start + ends[r["clip"]]) / 10)]
        during = np.flatnonzero(sound > -60) * 10
        found[f"{text.stem} {r['clip']}"] = {"end": ends[r["clip"]], "over_caller_ms": int(len(during) * 10),
            "over_at": [int(during[0]), int(during[-1])] if len(during) else None,
            "total": int(round(after[0] - ends[r["clip"]])) if len(after) else None}
print("TIMES " + json.dumps(found))
