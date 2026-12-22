"""One call with US clips, timed step by step: the page's "Server test" tab is made from this.

    python us_run.py <pipecat|livekit|s2s> <llm> <flux|livekit|-> <first clip> <last clip> <out folder>

Run from the agent's own folder with its own Python. It uses the agents as they
are (same settings as the live page) and the call tests' clock: from the
caller's last sound to the agent's first word, read off the recording. It adds
what the services report for each reply: the LLM's first word and the voice's
first audio. Nothing is dropped here; every clip gets a row.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

agent, llm, detector, first, last, out = sys.argv[1:7]
out = Path(out)
sys.path.insert(0, os.getcwd())
if agent == "livekit" and detector == "livekit":
    os.environ["AUDIO_TURN_DETECTOR"] = "v1"  # what the live page uses
clips = [f"samples/us/us_{i:02d}" for i in range(int(first), int(last) + 1)]
steps, lines, starts = [], [], []  # (time on the call's clock, "llm"/"voice"/"turn", ms)


def watch_line(module):
    """Keep hold of the call's line, and when each clip starts."""
    original = module.PhoneLine

    def make(*args, **kwargs):
        line = original(*args, **kwargs)
        lines.append(line)
        say = line.say

        async def noted(audio):
            started = await say(audio)
            starts.append(started)
            return started
        line.say = noted
        return line
    module.PhoneLine = make


def note(kind, ms=None):
    if lines:
        steps.append((lines[0].now(), kind, ms))


async def main():
    if agent == "s2s":
        import s2s_call
        watch_line(s2s_call)
        s2s_call.OUT = out
        whole = s2s_call.CLIPS
        half = "1/2" if int(first) == 1 else "2/2"
        sys.argv = ["s2s_call.py", "--part", half] if int(last) - int(first) == 9 else ["s2s_call.py", "--clips", last]
        await s2s_call.main()
        return json.loads(max(out.glob("s2s_*.json"), key=os.path.getmtime).read_text())["results"]
    import call_test
    watch_line(call_test)
    call_test.OUT = out
    if agent == "pipecat":
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="ERROR")

        def ttfb(message):
            m = re.search(r"(LLM|TTS)Service#\d+ TTFB: ([\d.]+)s", message.record["message"])
            if m:
                note("llm" if m[1] == "LLM" else "voice", round(float(m[2]) * 1000))
        logger.add(ttfb, level="DEBUG", filter=lambda r: " TTFB: " in r["message"])
    else:
        build = call_test.build_session

        def watched(*args, **kwargs):
            session = build(*args, **kwargs)
            # Timed by the LLM and voice plugins themselves, not by the reply's own
            # metrics: our quiet trimmer drops the mark LiveKit uses for the voice there.
            session.llm.on("metrics_collected", lambda m: note("llm", round(m.ttft * 1000)))
            session.tts.on("metrics_collected", lambda m: note("voice", round(m.ttfb * 1000)))
            session.on("conversation_item_added", lambda e: note("turn") if getattr(e.item, "role", "") == "user" else None)
            return session
        call_test.build_session = watched
    call_test.need_keys(llm)
    return (await call_test.run_call({c: call_test.load_clip(c) for c in clips}, llm, label="us"))["turns"]


results = asyncio.run(main())
rows = []
for i, r in enumerate(results):
    ends = starts[i + 1] if i + 1 < len(starts) else float("inf")
    rows.append({"agent": agent, "llm": llm, "detector": detector, "clip": r["turn"].split("/")[-1],
                 "turn": r.get("turn_over_ms"), "draft": r.get("draft_ms"), "fate": r.get("draft"),
                 "thrown": len(r.get("thrown", [])) + r.get("carried_on", 0), "total": r["first_word_ms"],
                 "cut_off": r["cut_off"], "heard": r.get("heard"), "start": round(starts[i], 3),
                 "steps": [(round((t - starts[i]) * 1000), k, v) for t, k, v in sorted(steps, key=lambda s: s[0]) if starts[i] <= t < ends]})
print("ROWS " + json.dumps({"rows": rows, "lasts": None}))
