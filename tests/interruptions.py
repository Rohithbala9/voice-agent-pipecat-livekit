"""What each agent does when the caller makes a sound while it's talking.

    cut-in    "Wait, actually, what time does it leave?"  should stop, then answer
    uh-huh    "Uh-huh."                                   should keep talking
    cough     a short burst of noise                      should keep talking
    nothing   the control: how long the reply runs untouched

The sound starts 1.2 s into the agent's reply. "Went quiet after" is from the
start of the sound to the agent's next silence of 0.7 s or more.
The clips are synthetic (Deepgram voice; shaped noise for the cough).

    pipecat-agent/.venv/bin/python tests/interruptions.py pipecat   (or: s2s)
    livekit-agent/.venv/bin/python tests/interruptions.py livekit
"""

import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHICH = sys.argv[1]
LLM = os.getenv("AGENT_LLM", "haiku")
sys.path.insert(0, str(ROOT / {"pipecat": "pipecat-agent", "s2s": "s2s-agent", "livekit": "livekit-agent"}[WHICH]))

import numpy as np
from dotenv import load_dotenv

load_dotenv(ROOT / "pipecat-agent" / ".env")
CASES = ["nothing", "cut-in", "uh-huh", "cough"]
INTO_REPLY = 1.2
QUIET = 0.7


def clip(name):
    with wave.open(str(ROOT / "clips" / "interrupt" / f"{name}.wav")) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


async def drive(line, greet):
    await greet()
    await line.wait_for_reply(after=0, quiet_secs=1.5)
    marks = []
    for case in CASES * 2:
        asked = await line.say(clip("question"))
        ended = line.now()
        while line.agent_last_spoke < ended and line.now() < ended + 10:
            await asyncio.sleep(0.02)
        began = line.now()
        await asyncio.sleep(INTO_REPLY)
        sound = line.now() if case == "nothing" else await line.say(clip(case))
        await line.wait_for_reply(after=line.now(), quiet_secs=2.0, timeout=14)
        marks.append((case, began, sound, line.now()))
    return marks


def report(line, marks, said):
    from call_test import word_times
    rec = line.recording()
    words = word_times(rec[:, 1], line.agent_rate)
    rows = []
    for case, began, sound, end in marks:
        mine = words[(words >= sound - 0.3) & (words < end)]
        gaps = np.flatnonzero(np.diff(mine) > QUIET)
        quiet = mine[gaps[0]] if len(gaps) else (mine[-1] if len(mine) else sound)
        again = mine[gaps[0] + 1] if len(gaps) else None
        rows.append({"case": case, "went_quiet_after_ms": round((quiet - sound) * 1000),
                     "spoke_again_after_ms": None if again is None else round((again - sound) * 1000)})
        print(WHICH, rows[-1])
    out = ROOT / "tests" / "out"
    out.mkdir(exist_ok=True)
    stem = out / f"interrupt_{WHICH}_{time.strftime('%H%M%S')}"
    with wave.open(f"{stem}.wav", "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(line.agent_rate)
        f.writeframes(rec.tobytes())
    Path(f"{stem}.json").write_text(json.dumps({"rows": rows, "said": said}, indent=1))
    for s in said:
        print("   ", s[:170])


async def pipecat_like():
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    from pipecat.frames.frames import EndFrame, LLMRunFrame, TTSSpeakFrame
    from pipecat.workers.runner import WorkerRunner
    if WHICH == "s2s":
        from s2s_agent import CALLER_RATE, VOICE_RATE, build_agent
        from phone_line import PhoneLine
        line = PhoneLine(CALLER_RATE, VOICE_RATE)
        worker, context = build_agent(line)
        first = LLMRunFrame()
    else:
        from agent import CALLER_RATE, GREETING, VOICE_RATE, build_agent
        from phone_line import PhoneLine
        line = PhoneLine(CALLER_RATE, VOICE_RATE)
        worker, _, context = build_agent(line, LLM)
        first = TTSSpeakFrame(GREETING)
    marks = []

    async def caller():
        await asyncio.sleep(1.5)
        marks.extend(await drive(line, lambda: worker.queue_frame(first)))
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), caller())
    said = [f"{m['role']}: {m['content']}" for m in context.get_messages() if isinstance(m, dict)]
    report(line, marks, said)


async def livekit():
    from livekit.agents.utils import http_context
    from agent import DemoAirAgent, build_session
    from phone_line import PhoneLine
    from same_as_pipecat import CALLER_RATE, GREETING, VOICE_RATE
    line = PhoneLine(CALLER_RATE, VOICE_RATE)
    session = build_session(LLM)
    session.input.audio, session.output.audio = line.input, line.output

    async def greet():
        session.say(GREETING)

    async with http_context.open():
        await session.start(DemoAirAgent(), record=False)
        marks = await drive(line, greet)
        said = [f"{i.role}: {i.text_content}" for i in session.history.items if getattr(i, "role", None)]
        await session.aclose()
    await line.input.aclose()
    report(line, marks, said)


asyncio.run(livekit() if WHICH == "livekit" else pipecat_like())
