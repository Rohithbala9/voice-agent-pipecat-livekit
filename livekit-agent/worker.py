"""The LiveKit agent in LiveKit Cloud rooms, for calls from the demo page (web/).

The agent is build_session() and DemoAirAgent from agent.py, with the LLM, voice
and quiet trimmer the call tests measured. Instead of the test phone line, this worker connects out to your
LiveKit Cloud project and joins each room a caller opens, for example from
the demo page. Nothing connects in to the machine it runs on.

    uv run python worker.py dev      # on your Mac, while trying things
    uv run python worker.py start    # on the VM (deploy/voice-livekit.service)

Needs LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET (from the LiveKit
Cloud project) in pipecat-agent/.env, next to the model keys.

Settings chosen here, matching bot.py where they overlap:
  record=False: LiveKit Cloud keeps no recording or transcript of the call.
  AGENT_LLM: Haiku by default, as in bot.py. The page can pick another from
    PAGE_LLMS for one call: web/server.py puts it in the room's name, demo_<llm>_<detector>_<use case>_<random>.
  DETECTORS: LiveKit's own turn detector (with Nova-3 for the words) by default;
    the page can pick Flux instead. Why: see AUDIO_TURN_DETECTOR in agent.py.
  MAX_CALL_SECS 180 and MAX_CALLS 2: the same limits as the Pipecat page,
    because each call spends Deepgram and LLM credit.
  num_idle_processes 1: LiveKit keeps processes warm for the next call; each
    holds the models' libraries in memory, and the VM (4 GB) also runs Pipecat.
  host 127.0.0.1: the worker's health-check port stays private to the VM.
"""

import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, JobProcess, JobRequest, cli
from livekit.plugins import silero

from agent import DemoAirAgent, build_session
from same_as_pipecat import AIRLINE, USE_CASES, instructions

load_dotenv(Path(__file__).parent.parent / "pipecat-agent" / ".env")
LLM = os.getenv("AGENT_LLM", "haiku")
PAGE_LLMS = ("haiku", "qwen", "flash-lite", "flash-3.8")  # the same as bot.py
DETECTORS = {"livekit": "v1", "flux": ""}  # the page's names -> build_session's
MAX_CALL_SECS = 180
MAX_CALLS = 2
GOODBYE = "That's the three-minute limit for this demo. Thanks for calling, goodbye."
log = logging.getLogger("demo-air")


async def take_call(request: JobRequest):
    if len(server.active_jobs) >= MAX_CALLS:
        log.warning(f"Turned a call away: {len(server.active_jobs)} already running")
        await request.reject()
    else:
        await request.accept()


def load_vad(process: JobProcess):
    """Load the silence detector before a call arrives, not during it."""
    process.userdata["vad"] = silero.VAD.load()


server = AgentServer(num_idle_processes=1, host="127.0.0.1", setup_fnc=load_vad)


@server.rtc_session(on_request=take_call)
async def call(ctx: JobContext):
    _, llm, detector, use, *_ = ctx.job.room.name.split("_") + [""] * 4
    llm = llm if llm in PAGE_LLMS else LLM
    detector = detector if detector in DETECTORS else "livekit"
    use = use if use in USE_CASES else AIRLINE
    greeting, system = instructions(use)
    session = build_session(llm, DETECTORS[detector], ctx.proc.userdata["vad"], local_fallback=True)

    # Step times for the page (web/index.html): when the turn is over, then each
    # reply's LLM and voice times in ms. Times only, no words.
    @session.on("conversation_item_added")
    def item_added(event):
        m = dict(getattr(event.item, "metrics", None) or {})
        if getattr(event.item, "role", "") == "user":  # added once the turn is over, whoever decided it
            send({"turn": (m.get("end_of_turn_delay") or 0) * 1000 or True})
            return
        send({name: m[key] * 1000 for key, name in
              (("llm_node_ttft", "llm"), ("tts_node_ttfb", "voice")) if key in m})

    @session.on("error")
    def failed(event):
        if not getattr(event.error, "recoverable", False):
            send({"error": True})

    def send(steps):
        if steps and ctx.room.isconnected():
            task = asyncio.create_task(ctx.room.local_participant.publish_data(json.dumps(steps), topic="steps"))
            sending.add(task)
            task.add_done_callback(sending.discard)

    sending = set()
    await session.start(room=ctx.room, agent=DemoAirAgent(system), record=False)
    log.info(f"Call started with {llm}, turns by {detector}, {use}")
    session.say(greeting)

    async def time_limit():
        await asyncio.sleep(MAX_CALL_SECS)
        log.info("Call reached the time limit")
        await session.say(GOODBYE).wait_for_playout()
        ctx.shutdown(reason="time limit")

    limit = asyncio.create_task(time_limit())

    async def stop_limit():
        limit.cancel()

    ctx.add_shutdown_callback(stop_limit)


if __name__ == "__main__":
    cli.run_app(server)
