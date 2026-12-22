"""The speech-to-speech agent in the browser, on Pipecat's ready-made page.

    ../pipecat-agent/.venv/bin/python s2s_bot.py -t webrtc --port 7861

The same limits as pipecat-agent/bot.py: 3 minutes a call, 2 calls at once.
"""

import asyncio
import sys

from s2s_agent import PIPECAT, build_agent  # first: puts pipecat-agent on the path

from agent import AIRLINE, instructions
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import EndFrame, LLMRunFrame
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner
from usecases import USE_CASES

load_dotenv(PIPECAT / ".env")
MAX_CALL_SECS = 180
MAX_CALLS = 2
_calls = 0


async def bot(runner_args: RunnerArguments):
    global _calls
    logger.remove()  # no callers' words in the log; see private_logs in pipecat-agent/bot.py
    logger.add(sys.stderr, level="DEBUG", filter=lambda r: r["level"].no >= 20 or " TTFB: " in r["message"])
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
    asked = runner_args.body.get("use") if isinstance(runner_args.body, dict) else None
    use = asked if asked in USE_CASES else AIRLINE
    greeting, system = instructions(use)
    worker, _context = build_agent(transport, rtvi=True, greeting=greeting, system=system)
    logger.info(f"Call started, {use}")
    limit = None

    async def time_limit():
        await asyncio.sleep(MAX_CALL_SECS)
        logger.info("Call reached the time limit")
        await worker.queue_frame(EndFrame())

    @worker.rtvi.event_handler("on_client_ready")
    async def greet(_rtvi):
        nonlocal limit
        await worker.queue_frame(LLMRunFrame())
        limit = asyncio.create_task(time_limit())

    @transport.event_handler("on_client_disconnected")
    async def hang_up(_transport, _client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        if limit:
            limit.cancel()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
