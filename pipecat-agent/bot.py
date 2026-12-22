"""The Pipecat agent in a browser: Pipecat's runner and its ready-made page.

The agent is build_agent() from agent.py, unchanged: the same Flux, LLM, voice
and quiet trimmer the call tests measured. Only the way in differs. Instead of
the test phone line playing recordings, Pipecat's runner accepts a browser over
WebRTC and serves a page with a mic button and the transcript.

    uv run python bot.py                    # then open http://localhost:7860
    AGENT_LLM=qwen uv run python bot.py     # haiku, qwen, flash-lite, flash or flash-3.8

Settings chosen here:
  Audio in and out only (no video). The browser sends 48 kHz Opus; Pipecat
    converts it to the 16 kHz Flux expects (PipelineParams in agent.py).
  RTVI on: the protocol the ready-made page speaks. It shows the transcript, and
    tells us when the page is ready to play audio, so the greeting isn't clipped.
  AGENT_LLM: Haiku by default; the page (web/index.html) can pick another from
    PAGE_LLMS for one call. It's steady, and not limited to 100 requests a
    day like Qwen on Groq's free tier (each turn can use two: draft and final).
  Hang up when the browser leaves, so a closed tab doesn't keep a call open.
  Limits, because each call spends Deepgram and LLM credit and the hosted page
    is open to anyone with the link (no password):
    MAX_CALL_SECS 180: a call ends after three minutes, with a goodbye. Long
      enough to try a booking; short enough that a forgotten tab costs little.
    MAX_CALLS 2: at most two calls at once; a third
      is turned away. A small VM, and a cap on spending if the link leaks.
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from agent import AIRLINE, build_agent, instructions
from usecases import USE_CASES

load_dotenv(Path(__file__).parent / ".env")
LLM = os.getenv("AGENT_LLM", "haiku")
PAGE_LLMS = ("haiku", "qwen", "flash-lite", "flash-3.8")  # 3.6 Flash isn't on Vertex AI
MAX_CALL_SECS = 180
MAX_CALLS = 2
GOODBYE = "That's the three-minute limit for this demo. Thanks for calling, goodbye."
_calls = 0


def private_logs():
    """Keep callers' words out of the server log: Pipecat's debug lines include
    them. Keeps its notices and errors, and the debug lines that are only timings.
    Set per call because Pipecat's runner resets logging when it starts."""
    logger.remove()
    logger.add(sys.stderr, level="DEBUG",
               filter=lambda r: r["level"].no >= 20 or " TTFB: " in r["message"])


async def bot(runner_args: RunnerArguments):
    global _calls
    private_logs()
    if _calls >= MAX_CALLS:
        logger.warning(f"Turned a call away: {_calls} already running")
        if connection := getattr(runner_args, "webrtc_connection", None):
            await connection.disconnect()
        return
    _calls += 1
    try:
        await _call(runner_args)
    finally:
        _calls -= 1


async def _call(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    })
    asked = runner_args.body if isinstance(runner_args.body, dict) else {}
    llm = asked.get("llm") if asked.get("llm") in PAGE_LLMS else LLM
    use = asked.get("use") if asked.get("use") in USE_CASES else AIRLINE
    greeting, system = instructions(use)
    worker, _flux, _context = build_agent(transport, llm=llm, rtvi=True, system=system)

    async def time_limit():
        await asyncio.sleep(MAX_CALL_SECS)
        logger.info("Call reached the time limit")
        await worker.queue_frames([TTSSpeakFrame(GOODBYE), EndFrame()])

    limit = None

    @worker.rtvi.event_handler("on_client_ready")
    async def greet(_rtvi):
        nonlocal limit
        await worker.queue_frame(TTSSpeakFrame(greeting))
        limit = asyncio.create_task(time_limit())

    @transport.event_handler("on_client_disconnected")
    async def hang_up(_transport, _client):
        await worker.cancel()

    logger.info(f"Call started with {llm}, {use}")
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        if limit:
            limit.cancel()


if __name__ == "__main__":
    missing = [k for k in ("DEEPGRAM_API_KEY",) if not os.getenv(k)]
    if missing:
        sys.exit(f"Missing in .env: {' '.join(missing)}")
    from pipecat.runner.run import main

    main()
