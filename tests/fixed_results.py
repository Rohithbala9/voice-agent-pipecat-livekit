"""Turns a run of us_run.py into the page's "Server test" tab (web/server_test.json).

    python3 fixed_results.py out/us_server/fixed_run_2026-12-22.txt out/us_server/fixed_run_times.txt

Waits come from words_clock.py: caller's last word -> agent's first word, both read
off the recording. Nothing slow is dropped. A clip isn't counted only when there
was no reply or the agent cut in.
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = {("pipecat", "haiku", "flux"): "Pipecat, Claude Haiku 5.5", ("pipecat", "qwen", "flux"): "Pipecat, Qwen 3.8 27B",
         ("pipecat", "flash-lite", "flux"): "Pipecat, Gemini 3.5 Flash-Lite", ("pipecat", "flash-3.8", "flux"): "Pipecat, Gemini 3.8 Flash",
         ("livekit", "haiku", "livekit"): "LiveKit, own detector, Claude Haiku 5.5", ("livekit", "haiku", "flux"): "LiveKit, Flux, Claude Haiku 5.5",
         ("s2s", "gemini-live", "-"): "Speech-to-speech, Gemini 3.8 Live"}
def last_sound_ms(clip: str) -> float:
    """The call tests' clock, which turn_over_ms is measured from: the last 10 ms above -45 dB."""
    with wave.open(str(ROOT / f"clips/samples/us/{clip}.wav")) as f:
        rate, audio = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), np.int16)
    step = rate // 100
    level = np.sqrt(((audio[:len(audio) // step * step].reshape(-1, step) / 32768) ** 2).mean(axis=1))
    return (np.flatnonzero(level > 10 ** (-45 / 20))[-1] + 1) * 10


def main():
    setups, times, tag = {name: [] for name in NAMES.values()}, json.loads(Path(sys.argv[2]).read_text()[6:]), None
    for line in Path(sys.argv[1]).read_text().splitlines():
        if line.startswith("## "):
            tag = line.split()[1]
        if not line.startswith("ROWS "):
            continue
        for r in json.loads(line[5:])["rows"]:
            new = times[f"{tag} {r['clip']}"]
            last, said = last_sound_ms(r["clip"]), lambda kind: [s for s in r["steps"] if s[1] == kind]
            turn = r["turn"]
            if turn is None and said("turn"):  # LiveKit's detector: when the turn joined the conversation
                turn = round(said("turn")[-1][0] - new["end"])
            elif turn is not None:
                turn = round(turn + last - new["end"])
            cut = new["over_at"] is not None
            out = "the agent cut in" if cut else "no reply" if new["total"] is None else None
            setups[NAMES[r["agent"], r["llm"], r["detector"]]].append({
                "clip": r["clip"][3:], "total": new["total"], "turn": turn, "cut": cut, "out": out,
                "llm": said("llm")[-1][2] if said("llm") else None,  # the last request: earlier ones were thrown-away drafts
                "voice": said("voice")[0][2] if said("voice") else None,
                "thrown": r["thrown"]})
    samples = json.loads((ROOT / "clips/samples/samples.json").read_text())
    page = {"setups": [{"name": n, "clips": sorted(c, key=lambda c: c["clip"])} for n, c in setups.items() if c],
            "said": {f"{i:02d}": samples[f"samples/us/us_{i:02d}"]["said"] for i in range(1, 21)},
            **json.loads((Path(__file__).parent / "fixed_words.json").read_text())}
    (ROOT / "web/server_test.json").write_text(json.dumps(page, ensure_ascii=False))
    for s in page["setups"]:
        ok = [c for c in s["clips"] if not c["out"]]
        mid = lambda k: (lambda v: round(np.median(v)) if v else None)([c[k] for c in ok if c[k] is not None])
        t = [c["total"] for c in ok]
        print(f"{s['name']:42} clips {len(s['clips'])} timed {len(ok)} cut {sum(bool(c['cut']) for c in s['clips'])} turn {mid('turn')} "
              f"llm {mid('llm')} voice {mid('voice')} total {mid('total')} p95 {np.percentile(t, 95):.0f} min {min(t)} max {max(t)} "
              f"gaps {[(c['clip'], k) for c in ok for k in ('turn', 'llm', 'voice') if c[k] is None]} thrown {sum(c['thrown'] for c in s['clips'])}")


main()
