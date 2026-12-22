"""Piece 2: speech to text with Deepgram Flux, which also decides when your turn ends.

Plays a recording to Flux at live speed, through Pipecat, and prints what Flux
says and when:

  started     Flux heard you start talking
  ...         its transcript so far
  DRAFT       "probably finished": the agent starts the LLM here, but holds the reply
  CANCELLED   you carried on, so the draft is thrown away
  TURN OVER   "finished": the held reply is released here

    uv run python transcribe.py ../clips/me_*.wav

Needs DEEPGRAM_API_KEY in .env. This sends the recordings to Deepgram.
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.workers.runner import WorkerRunner

from listen import CHUNK, RATE, last_sound, load

# How sure Flux must be before the agent starts a draft reply (held, not played).
#   Higher: fewer wasted drafts, but a smaller head start.
#   Lower:  a bigger head start, but more drafts thrown away.
#   Why 0.3 (2026-12-22; it was 0.5, Pipecat's default): on 20 US clips the
#   head start doubled (241 -> 481 ms) and the median wait fell from 1311 to 951 ms,
#   with no new cut-offs, for 6 thrown-away drafts instead of 2. (That test's
#   clock read too low on 5 of the clips, so trust the difference, not the 951;
#   tests/words_clock.py is the stricter clock used for the final numbers.) It can't cause
#   cut-offs by itself: the reply is still held until EOT_THRESHOLD.
EAGER_EOT_THRESHOLD = 0.3

# How sure Flux must be before the turn is over and the reply can play.
# Must stay above EAGER_EOT_THRESHOLD: the gap between them is the head start.
#   Higher: fewer cut-offs, but slower.
#   Lower:  faster, but more cut-offs.
#   Why 0.7: Flux's default. Our baseline.
EOT_THRESHOLD = 0.7

# If Flux still isn't sure, end the turn anyway after this much silence.
#   Why 5000: Flux's default. Our baseline. Smart Turn's was 3 s.
EOT_TIMEOUT_MS = 5000

EXTRA_QUIET_SECS = 2.0  # load() adds 4 s of quiet; the 5 s timeout needs more


def make_stt(key: str, turn_over: float) -> DeepgramFluxSTTService:
    return DeepgramFluxSTTService(
        api_key=key,
        enable_eager_end_of_turn=True,
        mip_opt_out=True,  # don't let Deepgram use these recordings to train models
        settings=DeepgramFluxSTTService.Settings(
            model="flux-general-en",
            eager_eot_threshold=EAGER_EOT_THRESHOLD,
            eot_threshold=turn_over,
            eot_timeout_ms=EOT_TIMEOUT_MS,
        ),
    )


async def transcribe(path: str, key: str, turn_over: float, brief: bool) -> None:
    audio = np.concatenate([load(path), np.zeros(int(EXTRA_QUIET_SECS * RATE), np.int16)])
    finished = last_sound(audio)
    print(f"\n{path}  (caller really stops at {finished:.2f}s)")

    stt = make_stt(key, turn_over)
    task = PipelineWorker(
        Pipeline([stt]),
        params=PipelineParams(audio_in_sample_rate=RATE),
        enable_rtvi=False,
        idle_timeout_secs=None,
    )
    connected, failed, started_at = asyncio.Event(), [False], [0.0]
    last_text = [""]

    def connection_failed(*_):
        failed[0] = True
        connected.set()  # stop waiting

    def show(label: str, timed: bool):
        async def handler(_service, *args):
            text = next((a for a in args if isinstance(a, str)), "")
            if label == "..." and (brief or text == last_text[0]):
                return
            last_text[0] = text or last_text[0]
            now = time.monotonic() - started_at[0]
            when = f"{(now - finished) * 1000:+6.0f} ms" if timed else " " * 9
            print(f"  {now:5.2f}s  {label:<10} {when}  {text}")

        return handler

    stt.add_event_handler("on_connected", lambda *_: connected.set())
    stt.add_event_handler("on_connection_error", connection_failed)
    stt.add_event_handler("on_start_of_turn", show("started", False))
    stt.add_event_handler("on_update", show("...", False))
    stt.add_event_handler("on_eager_end_of_turn", show("DRAFT", True))
    stt.add_event_handler("on_turn_resumed", show("CANCELLED", True))
    stt.add_event_handler("on_end_of_turn", show("TURN OVER", True))

    async def play():
        try:
            await asyncio.wait_for(connected.wait(), timeout=15)
        except TimeoutError:
            failed[0] = True
        if failed[0]:
            print("  Couldn't connect to Deepgram. Is the key in .env right?")
            await task.cancel()
            return
        started_at[0] = time.monotonic()
        for i, start in enumerate(range(0, len(audio) - CHUNK + 1, CHUNK)):
            chunk = audio[start : start + CHUNK].tobytes()
            await task.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=RATE, num_channels=1))
            # Keep to live speed: each 20 ms chunk is sent 20 ms after the last.
            await asyncio.sleep(max(0, started_at[0] + (i + 1) * CHUNK / RATE - time.monotonic()))
        await task.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(task)
    await asyncio.gather(runner.run(), play())


async def main():
    args = argparse.ArgumentParser(description="Speech to text with Deepgram Flux")
    args.add_argument("clips", nargs="+")
    args.add_argument("--turn-over", nargs="+", type=float, default=[EOT_THRESHOLD],
                      help="one or more turn-over thresholds to try")
    args.add_argument("--brief", action="store_true", help="hide the transcript-so-far lines")
    args = args.parse_args()

    load_dotenv(Path(__file__).parent / ".env")
    key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not key:
        sys.exit("No Deepgram key yet. Run: open -e .env   then paste it after DEEPGRAM_API_KEY=")

    for turn_over in args.turn_over:
        if turn_over <= EAGER_EOT_THRESHOLD:
            sys.exit(f"Turn-over must be above the draft threshold ({EAGER_EOT_THRESHOLD}).")
        print(f"\n===== Flux: draft at {EAGER_EOT_THRESHOLD}, turn over at {turn_over}, "
              f"timeout {EOT_TIMEOUT_MS} ms. Times are from your last sound.")
        for path in args.clips:
            await transcribe(path, key, turn_over, args.brief)


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")  # show Pipecat's errors, hide its chatter
    asyncio.run(main())
