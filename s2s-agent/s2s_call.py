"""Time the speech-to-speech agent on the same clips, line and clock as the others.

    ../pipecat-agent/.venv/bin/python s2s_call.py            # the 20 US clips
    ../pipecat-agent/.venv/bin/python s2s_call.py --clips 3

One number per turn: caller's last sound -> agent's first word. Gemini doesn't say
when it decided the turn was over, so the wait can't be split into steps.
"""

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

from s2s_agent import MODEL, PIPECAT, SILENCE_MS, build_agent  # first: sets the path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import EndFrame, LLMRunFrame
from pipecat.workers.runner import WorkerRunner

from call_test import CALLER_RATE, CLIPS, REPLY_DONE_SECS, VOICE_RATE, load_clip, word_times
from listen import last_sound
from phone_line import PhoneLine

OUT = Path(__file__).parent / "out"


async def main():
    args = argparse.ArgumentParser()
    args.add_argument("--clips", type=int, default=20)
    args.add_argument("--part", default="1/1", help="e.g. 2/2: only the second half of the clips")
    args = args.parse_args()
    load_dotenv(PIPECAT / ".env")
    names = [f"samples/us/{p.stem}" for p in sorted((CLIPS / "samples/us").glob("*.wav"))][:args.clips]
    part, parts = map(int, args.part.split("/"))
    names = names[(part - 1) * len(names) // parts: part * len(names) // parts]
    line = PhoneLine(CALLER_RATE, VOICE_RATE)
    worker, context = build_agent(line)
    turns = []

    async def caller():
        await worker.queue_frame(LLMRunFrame())
        if not await line.wait_for_reply(after=0, quiet_secs=REPLY_DONE_SECS):
            print("The agent never greeted the caller.")
            await worker.cancel()
            return
        for name in names:
            audio = load_clip(name)
            started = await line.say(audio)
            last = started + last_sound(audio)
            turns.append((name, started, last))
            ok = await line.wait_for_reply(after=last, quiet_secs=REPLY_DONE_SECS)
            print(f"  {name}: {'replied' if ok else 'no finished reply in 15 s'}", flush=True)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), caller())
    if not turns:
        return

    recording = line.recording()
    OUT.mkdir(exist_ok=True)
    stem = OUT / f"s2s_{time.strftime('%H%M%S')}_{part}of{parts}"
    with wave.open(f"{stem}.wav", "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(VOICE_RATE)
        f.writeframes(recording.tobytes())
    words = word_times(recording[:, 1], VOICE_RATE)
    results = []
    for i, (name, started, last) in enumerate(turns):
        ends = turns[i + 1][1] if i + 1 < len(turns) else float("inf")
        starts = [t for t in line.reply_starts if started <= t < ends]
        answer = next((t for t in starts if t >= last), None)
        word = next((t for t in words if answer is not None and answer <= t < ends), None)
        results.append({"turn": name, "first_word_ms": None if word is None else round((word - last) * 1000),
                        "cut_off": any(t < last for t in starts)})
        print(results[-1])
    timed = [r["first_word_ms"] for r in results if r["first_word_ms"] is not None and not r["cut_off"]]
    said = [m for m in context.get_messages() if isinstance(m, dict)]
    summary = {"model": MODEL, "silence_ms": SILENCE_MS, "turns": len(results), "timed": len(timed),
               "cut_off": sum(r["cut_off"] for r in results),
               "no_reply": sum(r["first_word_ms"] is None for r in results),
               "p50": round(np.percentile(timed, 50)) if timed else None,
               "p95": round(np.percentile(timed, 95)) if timed else None}
    print(json.dumps(summary))
    Path(f"{stem}.json").write_text(json.dumps({**summary, "results": results, "conversation": said}, indent=1))


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    asyncio.run(main())
