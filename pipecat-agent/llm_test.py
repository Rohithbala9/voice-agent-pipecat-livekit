"""Piece 3: the LLM. How long until the first sentence is ready to speak?

Pipecat sends text to speech one sentence at a time, and a sentence ends at
. ! ? or ;  So the end of the first sentence is the earliest the caller can
start hearing the reply. The test uses Pipecat's own text splitter, so it times
exactly what the voice would get (it doesn't split "9.40" at the dot). This sends the same caller turns to each model,
through Pipecat, and times three moments:

  first word      the first word of the reply arrives
  first sentence  the first sentence is complete, so speech can start
  whole reply     the last word arrives

    uv run python llm_test.py
    uv run python llm_test.py --runs 10
    uv run python llm_test.py --only qwen haiku-low     # some models only

Needs ANTHROPIC_API_KEY and/or GROQ_API_KEY in .env. Models without a key are skipped.
"""

import argparse
import asyncio
import logging
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    LLMThoughtStartFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.google.vertex.llm import GoogleVertexLLMService
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.anthropic.llm import AnthropicLLMService, AnthropicThinkingConfig
from pipecat.services.groq.llm import GroqLLMService
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator
from pipecat.workers.runner import WorkerRunner

# What the agent is told (chosen 2026-12-21 after quality_test.py; the earlier
# prompt had no booking rules, and both models then confirmed unpriced bookings).
#   Short first sentence: a latency setting. Speech can't start until the first
#     sentence ends, so a short one starts speech sooner.
#   Numbers spelled as spoken: the voice reads text as written ("9:40" can come
#     out wrong); Qwen said "ninety forty" without the examples.
#   "What you know, and nothing more" + "Never guess": without it, Qwen invented
#     seat numbers, a card on file and a confirmation SMS.
#   Fare and non-refundable before booking: the caller must hear the price and
#     the condition before agreeing. Both models skipped it without this rule.
#   "Go on." on unfinished words: Flux sometimes ends a turn mid-sentence ("it's").
#     A two-word reply hands the turn back quickly instead of guessing.
#   Read numbers back: a misheard phone or booking number is caught at once.
SYSTEM = """You are the voice of Demo Air's booking line, speaking to a caller on the phone.
Everything you write is read aloud, so never use lists, markdown or emoji.
Start every reply with a short first sentence of at most five words, such as "Sure." or "Let me check."
After that, add at most one short sentence, or two when you state a fare. Answer only what was asked. If it isn't about flights or bookings, just say you can only help with bookings.
Say numbers the way a person would say them aloud: 9:40 is "nine forty", 4,500 is "four thousand five hundred".

What you know, and nothing more:
The caller's current booking: flight DA 482 from Delhi to Mumbai on 24 December, leaving at 9:40 in the morning.
A new seat on that flight costs 4,500 rupees and is non-refundable.
If you don't know something, say you'll need to check. Never guess.

Rules:
Before booking anything, tell the caller the fare and that it is non-refundable, and ask them to confirm. Only after they say yes to that may you say it is booked.
The caller's words come from speech recognition and can be cut off mid-sentence. If their message looks unfinished, such as "it's" or "my number is", reply only "Go on." and nothing else. A ten-digit phone number is finished, not cut off.
When the caller gives a number, read it back digit by digit so they can check it."""

# The caller turns, as Flux transcribed your recordings.
TURNS = {
    "question": [{"role": "user", "content": "What time does the flight leave?"}],
    "book": [{"role": "user", "content": "I would like to book a flight to Mumbai."}],
    "confirm": [
        {"role": "user", "content": "I'd like the morning flight to Mumbai on the 24th."},
        {"role": "assistant", "content": "That's the 9:40 flight on the 24th. Shall I book it?"},
        {"role": "user", "content": "Yes. That's right."},
    ],
    "number": [{"role": "user", "content": "My number is nine eight four five five two one zero seven."}],
}

# A safety limit, not a style control. Thinking counts towards it, so set it too
# low and replies are cut off mid-sentence. The instructions keep replies short.
MAX_TOKENS = 1024

# Gemini, the backup for Qwen (chosen 2026-12-21; Groq's paid tier was closed).
# Thinking happens before the first word, so each model runs at the least thinking
# Google allows for it. Gemini 3 can't switch thinking fully off, as Qwen can.
#   flash-lite  gemini-3.5-flash-lite: Google's low-latency model; "minimal" is its default.
#   flash       gemini-3.6-flash: larger, so likely better at the rules; "minimal"
#               is "near-off thinking, lowest latency".
#   flash-3.8   gemini-3.8-flash: the newest and smartest Flash, but "low" is its
#               least thinking, so it's here to measure that cost, not to be chosen.
GEMINI = {
    "flash-lite": ("gemini-3.5-flash-lite", "minimal"),
    "flash": ("gemini-3.6-flash", "minimal"),
    "flash-3.8": ("gemini-3.8-flash", "low"),
}

# Two ways to reach Gemini, picked by what's in the environment:
#   Vertex AI, when GOOGLE_CLOUD_PROJECT is set (on the VM: install.sh sets it).
#     The VM's own Google identity (service account voice-agent-vm, role Vertex
#     AI User) signs each request, so there's no key to leak, and usage is billed
#     to the Cloud account and its credits. Location "global": the only Vertex
#     location that serves Gemini 3.
#   The Gemini API with GOOGLE_API_KEY otherwise (the Mac). Keys from AI Studio
#     are paid from AI Studio's own prepaid balance, not the Cloud credits.
GEMINI_LOCATION = "global"


def gemini_via() -> str | None:
    """"vertex", "key", or None when neither is set up."""
    if os.getenv("GOOGLE_CLOUD_PROJECT", "").strip():
        return "vertex"
    if os.getenv("GOOGLE_API_KEY", "").strip():
        return "key"
    return None


def gemini_llm(model: str, level: str, system: str = SYSTEM) -> GoogleLLMService:
    """Pipecat's Gemini service, through Vertex AI or with the key (see above)."""
    settings = GoogleLLMService.Settings(
        model=model, system_instruction=system, max_tokens=MAX_TOKENS,
        thinking=GoogleLLMService.ThinkingConfig(thinking_level=level),
    )
    if gemini_via() == "vertex":
        return GoogleVertexLLMService(project_id=os.environ["GOOGLE_CLOUD_PROJECT"].strip(),
                                      location=GEMINI_LOCATION, settings=settings)
    return GoogleLLMService(api_key=os.environ["GOOGLE_API_KEY"].strip(), settings=settings)


def make_models(only: list[str]) -> dict[str, FrameProcessor]:
    """The models to compare, keyed by a short name for --only. Thinking happens
    before the first word, so it adds straight to the wait; each model is tried
    with as little of it as it allows."""
    makers = {}
    if os.getenv("ANTHROPIC_API_KEY"):
        client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY
        haiku = lambda **thinking: AnthropicLLMService(
            api_key=None,
            client=client,
            settings=AnthropicLLMService.Settings(
                model="claude-haiku-5-5", system_instruction=SYSTEM, max_tokens=MAX_TOKENS,
                effort="low", **thinking,
            ),
        )
        # Pipecat's own default for Haiku 5.5: it may think, but only briefly.
        makers["haiku-low"] = ("Haiku 5.5, thinking low", lambda: haiku())
        # No thinking at all: faster, but weaker on harder requests.
        makers["haiku-off"] = ("Haiku 5.5, thinking off",
                               lambda: haiku(thinking=AnthropicThinkingConfig(type="disabled")))
    if os.getenv("GROQ_API_KEY"):
        groq = lambda model, reasoning: GroqLLMService(
            api_key=os.environ["GROQ_API_KEY"],
            settings=GroqLLMService.Settings(
                model=model, system_instruction=SYSTEM,
                max_completion_tokens=MAX_TOKENS, reasoning_effort=reasoning,
            ),
        )
        # Pipecat's default model on Groq. It always reasons; "low" is its least.
        makers["gpt"] = ("Groq gpt-oss-120b, reasoning low", lambda: groq("openai/gpt-oss-120b", "low"))
        # The most accurate model inside the ~700 ms budget in Pipecat's voice
        # benchmark (Aug 2026), there run on another host. "none" turns its reasoning
        # off; without it Groq streams the reasoning inside the reply, in <think>
        # tags, and the voice would read its thoughts aloud.
        makers["qwen"] = ("Groq qwen3.8-27b, reasoning none", lambda: groq("qwen/qwen3.8-27b", "none"))
    if via := gemini_via():
        for name, (model, level) in GEMINI.items():
            makers[name] = (f"Gemini {model}, thinking {level} ({'Vertex AI' if via == 'vertex' else 'key'})",
                            lambda m=model, lv=level: gemini_llm(m, lv))
    unknown = set(only) - set(makers)
    if unknown:
        sys.exit(f"Unknown or keyless model(s) in --only: {' '.join(sorted(unknown))}. Choose from: {' '.join(makers)}")
    return {label: make() for short, (label, make) in makers.items() if not only or short in only}


# Google sometimes answers 503 "This model is currently experiencing high demand"
# (seen for half an hour on 2026-12-21). That says nothing about the model's speed,
# so the request is asked again rather than the model dropped.
BUSY_SIGNS = ("503", "UNAVAILABLE", "high demand")
BUSY_RETRIES = 4
BUSY_WAIT_SECS = 10.0


class Stopwatch(FrameProcessor):
    """Sits after the LLM and notes when each part of the reply arrives."""

    def __init__(self):
        super().__init__()
        self.start()  # Pipecat sends frames through before the first request

    def start(self):
        self.sent, self.text, self.thought, self.error = time.monotonic(), "", False, None
        self.first_word = self.first_sentence = self.whole = None
        self.splitter = SimpleTextAggregator()  # what Pipecat puts in front of the voice
        self.done = asyncio.Event()

    def failed(self, error: str):
        self.error = error
        self.done.set()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        now = time.monotonic() - self.sent
        if isinstance(frame, LLMThoughtStartFrame):
            self.thought = True
        elif isinstance(frame, LLMTextFrame):
            self.text += frame.text
            self.first_word = self.first_word or now
            async for _ in self.splitter.aggregate(frame.text):
                self.first_sentence = self.first_sentence or now
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.whole = now
            self.first_sentence = self.first_sentence or now  # one sentence, no full stop
            self.done.set()
        await self.push_frame(frame, direction)


class ErrorCatcher(FrameProcessor):
    """Sits before the LLM: errors travel back up the pipeline, not down."""

    def __init__(self, stopwatch: Stopwatch):
        super().__init__()
        self.stopwatch = stopwatch

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, ErrorFrame) and direction == FrameDirection.UPSTREAM:
            self.stopwatch.failed(str(frame.error))
        await self.push_frame(frame, direction)


class RetryCounter(logging.Handler):
    """The Anthropic and OpenAI clients (Groq uses the OpenAI one) retry quietly
    when a provider says "too many requests", which hides a wait of seconds
    inside the timing. They log each retry, so count them, and leave any request
    that was retried out of the timings."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.count = 0
        for name in ("anthropic", "openai"):
            client_log = logging.getLogger(name)
            client_log.setLevel(logging.INFO)
            client_log.addHandler(self)
            client_log.propagate = False

    def emit(self, record):
        if "Retrying request" in record.getMessage():
            self.count += 1


def connect_ms(host: str) -> float:
    """The quickest of three connections to the host. This only reaches the
    nearest edge server; the model may be much farther away."""
    times = []
    for _ in range(3):
        start = time.monotonic()
        socket.create_connection((host, 443), timeout=5).close()
        times.append((time.monotonic() - start) * 1000)
    return min(times)


async def main():
    args = argparse.ArgumentParser(description="Time each LLM to its first sentence")
    args.add_argument("--runs", type=int, default=5, help="timed runs of each caller turn")
    # Groq's free tier throttles bursts of requests; real caller turns are seconds apart anyway.
    args.add_argument("--gap", type=float, default=2.0, help="seconds between requests")
    args.add_argument("--only", nargs="+", default=[],
                      help="models to run: haiku-low haiku-off gpt qwen (default: all with a key)")
    args = args.parse_args()

    load_dotenv(Path(__file__).parent / ".env")
    models = make_models(args.only)
    if not models:
        sys.exit("No LLM keys yet. Run: open -e .env   and add ANTHROPIC_API_KEY= and/or GROQ_API_KEY=")

    for host in ["api.anthropic.com", "api.groq.com"]:
        print(f"Connect time to {host} (nearest edge server, not the model): {connect_ms(host):.0f} ms")

    stopwatches, workers = {}, {}
    for name, llm in models.items():
        stopwatches[name] = Stopwatch()
        pipeline = Pipeline([ErrorCatcher(stopwatches[name]), llm, stopwatches[name]])
        workers[name] = PipelineWorker(pipeline, params=PipelineParams(), enable_rtvi=False,
                                       idle_timeout_secs=None)

    results = {name: [] for name in models}  # (turn, first word, first sentence, whole, text)
    cold, failed, throttled = {}, {}, {name: 0 for name in models}
    retries = RetryCounter()

    async def ask(name: str, messages: list) -> tuple | None:
        watch = stopwatches[name]
        await asyncio.sleep(args.gap)
        retried_before = retries.count
        for attempt in range(BUSY_RETRIES + 1):
            watch.start()
            await workers[name].queue_frame(LLMContextFrame(LLMContext(messages=list(messages))))
            try:
                await asyncio.wait_for(watch.done.wait(), timeout=30)
            except TimeoutError:
                watch.error = "no reply within 30 s"
            busy = watch.error and any(sign in watch.error for sign in BUSY_SIGNS)
            if not busy or attempt == BUSY_RETRIES:
                break
            # The provider is overloaded, not refusing us: wait, then ask again. Only
            # the attempt that's answered is timed.
            wait = BUSY_WAIT_SECS * (attempt + 1)
            print(f"  {name}: provider busy ({watch.error[:60]}...), asking again in {wait:.0f} s")
            await asyncio.sleep(wait)
        if watch.error:
            # Pipecat switches a service off after an error it can't recover from
            # (a rejected key, say), so further requests would just wait out the limit.
            failed[name] = watch.error[:300]
            print(f"  {name} failed, skipping it from now on: {failed[name]}")
            return None
        if retries.count > retried_before:
            throttled[name] += 1
            print(f"  {name}: throttled by the provider and retried, not timed")
            return None
        return watch.first_word, watch.first_sentence, watch.whole, watch.text, watch.thought

    async def drive():
        await asyncio.sleep(1)  # let the pipelines start
        # Run 0 is each model's first request, which also opens its connection.
        # Later runs interleave the models, so they share the same network moments.
        for run in range(args.runs + 1):
            for turn, messages in TURNS.items():
                for name in [n for n in models if n not in failed]:
                    reply = await ask(name, messages)
                    if reply and run == 0 and name not in cold:
                        cold[name] = reply
                    elif reply and run > 0:
                        results[name].append((turn, *reply))
            print(f"  run {run}/{args.runs} done" + ("  (first requests)" if run == 0 else ""))
        for worker in workers.values():
            await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(*workers.values())
    await asyncio.gather(runner.run(), drive())

    ms = lambda values, q: f"{np.percentile(values, q) * 1000:5.0f}"
    print(f"\nTimes in ms from sending the turn, p50 / p95 over {args.runs} runs of {len(TURNS)} turns.")
    print(f"{'':34} {'first word':>13} {'first sentence':>15} {'whole reply':>13}   first request")
    for name, rows in results.items():
        if not rows:
            print(f"{name:34} no successful replies" + (f": {failed[name]}" if name in failed else ""))
            continue
        cols = [np.array([r[i] for r in rows]) for i in (1, 2, 3)]
        thought = sum(r[5] for r in rows)
        first = f"{cold[name][1] * 1000:.0f} ms to first sentence" if name in cold else ""
        print(f"{name:34} " + "  ".join(f"{ms(c, 50)} / {ms(c, 95)}" for c in cols) + f"   {first}")
        if thought:
            print(f"{'':34} (thought before answering in {thought} of {len(rows)} replies)")
        if throttled[name]:
            print(f"{'':34} ({throttled[name]} more replies throttled by the provider, left out)")

    print("\nOne reply per turn, to check they make sense:")
    for turn in TURNS:
        print(f"\n  [{turn}] caller: {TURNS[turn][-1]['content']}")
        for name, rows in results.items():
            reply = next((r[4] for r in rows if r[0] == turn), None)
            if reply:
                print(f"    {name}: {' '.join(reply.split())}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    asyncio.run(main())
