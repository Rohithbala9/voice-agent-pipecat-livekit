"""Piece 4: the voice. When does the caller first *hear* the reply?

Feeds LLM-style replies into Pipecat's Deepgram voice service and times:

  first byte   the first audio arrives (what most dashboards report)
  first sound  the first audio louder than -45 dB, the rule listen.py uses for
               your microphone. In a voice's audio it also catches breaths and
               hiss around -40 dB before the first word.
  first word   the first audio within 25 dB of the voice's loudest moment.
               Syllables sit within ~25 dB of it; breaths and hiss sit further
               down. Relative, so a quieter voice isn't marked down.

The gap between first byte and first word is quiet at the start of the audio:
time the caller waits that "time to first byte" never shows.

Two kinds of reply are tried, because Pipecat only tells Deepgram "say it now"
(Flush) once the LLM's whole reply is finished:

  fast  the whole reply arrives at once, then Flush
  slow  the first sentence arrives, the rest 1.5 s later, then Flush.
        If Deepgram waited for Flush, the first sound would come ~1.5 s late.

    uv run python tts_test.py
    uv run python tts_test.py --runs 10

Needs DEEPGRAM_API_KEY in .env. Saves the first run's audio to out/tts/ to listen to.
"""

import argparse
import asyncio
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.workers.runner import WorkerRunner

from trimmer import QuietTrimmer

# Pipecat's default output rate, and LiveKit's Deepgram default too, so both
# platforms ask for the same audio. Deepgram makes it directly, so nothing has
# to be converted. (A phone line would use 8000; WebRTC plays 48000 and Pipecat
# converts up from 24000.)
RATE = 24_000

# The voice for both platforms. Pipecat defaults to helena and LiveKit to
# andromeda; set it explicitly on both. Helena won: the same first byte as
# andromeda, but its first word came ~300 ms sooner (quiet before word 60-140 ms
# against ~330 ms, measured with this test on 2026-12-21).
VOICE = "aura-2-helena-en"

# What to compare, by name: (voice, trim the quiet at the start of each reply?)
SETUPS = {
    "helena": (VOICE, False),
    "helena, trimmed": (VOICE, True),
}

# Replies in the shape our prompt asks for: a short first sentence, then more.
REPLIES = [
    ["Sure.", " Your flight leaves at nine forty in the morning."],
    ["Let me check.", " You're on flight DA 482 to Mumbai on the twenty-fourth."],
    ["It leaves at nine forty in the morning.", " Anything else I can help with?"],
]

SLOW_REST_SECS = 1.5  # how long the rest of a "slow" reply takes to arrive
SOUND_DB = -45.0      # "first sound": louder than this, like listen.py
WORD_BELOW_PEAK_DB = 25.0  # "first word": within this much of the loudest 50 ms
BLOCK_SECS = 0.01     # judged in 10 ms blocks
OUT = Path(__file__).parent / "out" / "tts"


class Listener(FrameProcessor):
    """Sits after the voice service and notes when each piece of audio arrives."""

    def __init__(self):
        super().__init__()
        self.refused = None  # an error before any reply, e.g. a rejected key on connecting
        self.start()

    def start(self):
        self.sent, self.chunks, self.error = time.monotonic(), [], self.refused
        self.flushed = False  # a pause mid-reply can also end in a stop frame
        self.done = asyncio.Event()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        now = time.monotonic() - self.sent
        if isinstance(frame, TTSAudioRawFrame) and frame.audio:
            self.chunks.append((now, frame.audio))
        elif isinstance(frame, TTSStoppedFrame) and self.flushed:
            self.done.set()
        elif isinstance(frame, ErrorFrame):
            self.error = str(frame.error)
            self.done.set()
        await self.push_frame(frame, direction)

    def timings(self) -> tuple[float, float, float, float, float]:
        """First byte, first sound, first word, the quiet before the first word, and
        stalls in the first second, in seconds from the first sentence reaching the voice.

        The caller hears audio in order from the moment the first byte arrives,
        so a block is heard at the later of: when its chunk arrived, and when
        playback reaches it (first byte + the audio before it)."""
        audio = np.frombuffer(b"".join(a for _, a in self.chunks), dtype=np.int16).astype(np.float32)
        ends = np.cumsum([len(a) // 2 for _, a in self.chunks])  # sample where each chunk ends
        first_byte = self.chunks[0][0]
        db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) / 32768 + 1e-12)

        def heard(threshold: float) -> tuple[float, float]:
            block = int(RATE * BLOCK_SECS)
            for i in range(0, len(audio) - block + 1, block):
                if db(audio[i:i + block]) > threshold:
                    arrived = self.chunks[int(np.searchsorted(ends, i, side="right"))][0]
                    return max(arrived, first_byte + i / RATE), i / RATE
            return float("nan"), float("nan")

        window = int(RATE * 0.05)
        peak = max(db(audio[i:i + window]) for i in range(0, max(1, len(audio) - window), window))
        first_sound, _ = heard(SOUND_DB)
        first_word, quiet = heard(peak - WORD_BELOW_PEAK_DB)

        # Stalls: playing from the first byte, how long would the player run out
        # of audio and wait for the next chunk, during the first second of audio?
        # (After that, a slow reply's 1.5 s pause between sentences would count.)
        clock, played, stalled = first_byte, 0.0, 0.0
        for arrived, chunk in self.chunks:
            if played >= 1.0:
                break
            stalled += max(0.0, arrived - clock)
            clock = max(clock, arrived) + len(chunk) / 2 / RATE
            played += len(chunk) / 2 / RATE
        return first_byte, first_sound, first_word, quiet, stalled

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(b"".join(audio for _, audio in self.chunks))


class ErrorCatcher(FrameProcessor):
    """Sits before the voice service: its errors travel back up the pipeline."""

    def __init__(self, listener: Listener):
        super().__init__()
        self.listener = listener

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, ErrorFrame) and direction == FrameDirection.UPSTREAM:
            self.listener.error = self.listener.refused = str(frame.error)
            self.listener.done.set()
        await self.push_frame(frame, direction)


async def main():
    args = argparse.ArgumentParser(description="Time the voice: first byte vs first word, with and without trimming")
    args.add_argument("--runs", type=int, default=5, help="timed runs of each reply")
    args = args.parse_args()

    load_dotenv(Path(__file__).parent / ".env")
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        sys.exit("No Deepgram key yet. Run: open -e .env   and add DEEPGRAM_API_KEY=")

    listeners, workers = {}, {}
    for setup, (voice, trim) in SETUPS.items():
        tts = DeepgramTTSService(api_key=key, mip_opt_out=True, sample_rate=RATE,
                                 settings=DeepgramTTSService.Settings(voice=voice))
        listeners[setup] = Listener()
        steps = [ErrorCatcher(listeners[setup]), tts] + ([QuietTrimmer()] if trim else [])
        workers[setup] = PipelineWorker(
            Pipeline(steps + [listeners[setup]]),
            params=PipelineParams(audio_out_sample_rate=RATE), enable_rtvi=False,
            idle_timeout_secs=None)

    results = {(v, kind): [] for v in SETUPS for kind in ("fast", "slow")}
    cold, failed = {}, {}
    missed = {setup: 0 for setup in SETUPS}  # replies that never finished, counted not fatal

    async def say(setup: str, reply: list[str], kind: str) -> tuple | None:
        worker, listener = workers[setup], listeners[setup]
        listener.start()
        if listener.refused:
            failed[setup] = listener.refused[:300]
            print(f"  {setup} failed, skipping it from now on: {failed[setup]}")
            return None
        await worker.queue_frame(LLMFullResponseStartFrame())
        # Pipecat's splitter releases the first sentence once the next word starts,
        # so send the first sentence and the next word together...
        next_word, *rest = reply[1].split()
        await worker.queue_frame(LLMTextFrame(reply[0]))
        await worker.queue_frame(LLMTextFrame(" " + next_word))
        # ...and the rest of the reply now (fast) or after a pause (slow).
        if kind == "slow":
            await asyncio.sleep(SLOW_REST_SECS)
        await worker.queue_frame(LLMTextFrame(" " + " ".join(rest)))
        listener.flushed = True
        await worker.queue_frame(LLMFullResponseEndFrame())  # Pipecat sends Flush here
        try:
            await asyncio.wait_for(listener.done.wait(), timeout=15)
        except TimeoutError:
            # Not an error from Deepgram, just no end: count it, let any late
            # audio drain so it can't land in the next reply, and carry on.
            missed[setup] += 1
            print(f"  {setup}: a {kind} reply never finished "
                  f"({len(listener.chunks)} chunks arrived); counted as missed")
            await asyncio.sleep(3)
            return None
        if listener.error or not listener.chunks:
            failed[setup] = (listener.error or "no audio")[:300]
            print(f"  {setup} failed, skipping it from now on: {failed[setup]}")
            return None
        return listener.timings()

    async def drive():
        await asyncio.sleep(1)  # let the pipelines start and connect
        # Run 0 is each setup's first request. Later runs interleave setups and
        # kinds, so they share the same network moments.
        for run in range(args.runs + 1):
            for n, reply in enumerate(REPLIES):
                for kind in ("fast", "slow"):
                    for setup in [v for v in SETUPS if v not in failed]:
                        timing = await say(setup, reply, kind)
                        if timing and run == 0 and setup not in cold:
                            cold[setup] = timing
                        elif timing and run > 0:
                            results[(setup, kind)].append(timing)
                        if timing and run == 1:
                            listeners[setup].save(OUT / f"{setup.replace(', ', '_')}_{kind}_{n + 1}.wav")
                        await asyncio.sleep(0.3)
            print(f"  run {run}/{args.runs} done" + ("  (first requests)" if run == 0 else ""))
        for worker in workers.values():
            await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(*workers.values())
    await asyncio.gather(runner.run(), drive())

    ms = lambda values, q: f"{np.nanpercentile(values, q) * 1000:5.0f}"
    print(f"\nTimes in ms from the first sentence reaching the voice, p50 / p95 "
          f"over {args.runs} runs of {len(REPLIES)} replies.")
    print(f"{'':30} {'first byte':>13} {'first sound':>13} {'first word':>13} {'quiet before word':>19} {'stalls, 1st second':>20}")
    for (setup, kind), rows in results.items():
        label = f"{setup}, {kind} reply"
        if not rows:
            print(f"{label:30} no audio" + (f": {failed[setup]}" if setup in failed else ""))
            continue
        cols = [np.array([r[i] for r in rows]) for i in range(5)]
        print(f"{label:30} " + "  ".join(f"{ms(c, 50)} / {ms(c, 95)}" for c in cols[:4])
              + f"      {ms(cols[4], 50)} / {ms(cols[4], 95)}")
    for setup, (byte, sound, word, *_) in cold.items():
        print(f"First request, {setup}: first byte {byte * 1000:.0f} ms, "
              f"first sound {sound * 1000:.0f} ms, first word {word * 1000:.0f} ms")
    for setup, n in missed.items():
        if n:
            print(f"Missed (never finished, left out): {setup}, {n} of {args.runs * len(REPLIES) * 2 + len(REPLIES) * 2}")
    if any(results.values()):
        print(f"\nAudio from run 1 saved in {OUT}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    asyncio.run(main())
