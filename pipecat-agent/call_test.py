"""Piece 5: the whole agent on a call. How long does the caller wait?

Calls the agent (agent.py) through the stand-in phone line (phone_line.py),
plays your recordings in as the caller's turns, and saves the call as a
two-channel recording in out/calls/ (caller left, agent right). For each turn,
times are from the caller's last sound:

  draft       Flux's draft: the LLM starts here
  turn over   Flux confirms: a matching draft's reply is released here
  first word  the agent's first word is heard (the "first word" rule from
              tts_test.py: within 25 dB of the agent's loudest moment)

    uv run python call_test.py
    uv run python call_test.py --llm qwen

Sends your recordings to Deepgram and the transcripts to the LLM.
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
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.workers.runner import WorkerRunner

from agent import CALLER_RATE, GREETING, VOICE_RATE, build_agent
from listen import last_sound
from phone_line import PhoneLine

CLIPS = Path(__file__).parent.parent / "clips"
# Your recordings, in an order a call could go in.
TURNS = ["me_question", "me_flight", "me_booking", "me_phone", "me_yes"]
REPLY_DONE_SECS = 1.5  # the agent counts as finished after this long quiet
WORD_BELOW_PEAK_DB = 25.0  # the "first word" rule from tts_test.py
OUT = Path(__file__).parent / "out" / "calls"


from llm_test import GEMINI

def load_clip(name: str) -> np.ndarray:
    with wave.open(str(CLIPS / f"{name}.wav")) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (CALLER_RATE, 1, 2):
            sys.exit(f"{name}: need 16 kHz, mono, 16-bit audio")
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


def word_times(agent: np.ndarray, rate: int) -> np.ndarray:
    """Start times of every 10 ms block where the agent is speaking a word."""
    block = rate // 100
    blocks = agent[: len(agent) // block * block].reshape(-1, block).astype(np.float32)
    db = 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) / 32768 + 1e-12)
    window = 5  # loudest 50 ms, as in tts_test.py
    peak = max(db[i:i + window].mean() for i in range(0, max(1, len(db) - window), window))
    return np.flatnonzero(db > peak - WORD_BELOW_PEAK_DB) * block / rate


async def run_call(clips: dict[str, np.ndarray], llm: str = "haiku", label: str = "call",
                   noise: np.ndarray | None = None) -> dict:
    """One call: the greeting, then each clip as a caller turn, waiting for each reply.

    clips: turn name -> 16 kHz audio, played in order. noise: background noise
    on the line for the whole call (see phone_line.py). Returns each turn's times
    in ms from the caller's last sound, what Flux heard, and what the agent said.
    """
    line = PhoneLine(CALLER_RATE, VOICE_RATE, noise=noise)
    worker, flux, context = build_agent(line, llm)

    # What happened when, on the call's clock.
    events: list[tuple[float, str, str]] = []

    def note(kind: str):
        async def handler(_service, *details):
            text = next((d for d in details if isinstance(d, str)), "")
            events.append((line.now(), kind, text))
        return handler

    connected, refused = asyncio.Event(), []
    flux.add_event_handler("on_connected", lambda *_: connected.set())
    flux.add_event_handler("on_connection_error", lambda *_: (refused.append(1), connected.set()))
    flux.add_event_handler("on_eager_end_of_turn", note("draft"))
    flux.add_event_handler("on_turn_resumed", note("carried on"))
    flux.add_event_handler("on_end_of_turn", note("turn over"))

    # Whether each draft's reply was kept or thrown away is only in Pipecat's log.
    def draft_fate(message):
        text = message.record["message"].split(": ", 1)[-1]
        if "User stopped speaking (trigger=" in text:  # why Flux ended the turn
            events.append((line.now(), "trigger", text.split("trigger=", 1)[1].rstrip(")").strip("'\"")))
        elif "keeping" in text:  # "eager end of turn held, keeping the speculative response"
            events.append((line.now(), "kept", text))
        elif "discarding" in text:  # "...missed, discarding... (eager: [..], committed: [..])"
            events.append((line.now(), "thrown", text))
    sink = logger.add(draft_fate, level="DEBUG", filter=lambda r: "speculative response" in r["message"]
                      or "User stopped speaking (trigger=" in r["message"])

    turns = []  # (name, started, last sound)

    async def caller():
        try:
            await asyncio.wait_for(connected.wait(), timeout=15)
        except TimeoutError:
            refused.append(1)
        if refused:
            print("Couldn't connect to Deepgram Flux. Is the key in .env right?")
            await worker.cancel()
            return
        await worker.queue_frame(TTSSpeakFrame(GREETING))
        await line.wait_for_reply(after=0, quiet_secs=REPLY_DONE_SECS)
        for name, audio in clips.items():
            started = await line.say(audio)
            last = started + last_sound(audio)
            turns.append((name, started, last))
            print(f"  {name} played", end="", flush=True)
            if await line.wait_for_reply(after=last, quiet_secs=REPLY_DONE_SECS):
                print(", agent replied")
            elif line.agent_last_spoke > last:
                print(", agent replied (still talking after 15 s)")
            else:
                print(", no reply within 15 s")
        await worker.queue_frame(EndFrame())

    try:
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), caller())
    finally:
        logger.remove(sink)
    if not turns:
        return {"label": label, "turns": [], "said": [], "recording": None}

    recording = line.recording()
    OUT.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")
    path = OUT / f"{slug}_{llm}_{time.strftime('%H%M%S')}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(VOICE_RATE)
        f.writeframes(recording.tobytes())

    words = word_times(recording[:, 1], VOICE_RATE)
    ms = lambda t, last: None if t is None else round((t - last) * 1000)
    results = []
    for i, (name, started, last) in enumerate(turns):
        ends = turns[i + 1][1] if i + 1 < len(turns) else float("inf")
        mine = [(t, kind, text) for t, kind, text in events if started <= t < ends]
        over = [t for t, kind, _ in mine if kind == "turn over"]
        drafts = [t for t, kind, _ in mine if kind == "draft"]
        replies = [t for t in line.reply_starts if started <= t < ends]
        answer = next((t for t in replies if t >= last), None)  # the reply after the caller finished
        first_word = next((t for t in words if answer is not None and answer <= t < ends), None)
        # The draft for the turn that ended: the last one before the final turn over.
        draft = max((t for t in drafts if over and t <= over[-1]), default=None)
        fate = [kind for _, kind, _ in mine if kind in ("kept", "thrown")]
        results.append({
            "turn": name,
            "draft_ms": ms(draft, last),
            "turn_over_ms": ms(over[-1] if over else None, last),
            "first_word_ms": ms(first_word, last),
            "cut_off": len(over) > 1 or any(t < last for t in replies),
            "draft": fate[-1] if fate else None,
            "thrown": [text for _, kind, text in mine if kind == "thrown"],
            "carried_on": sum(kind == "carried on" for _, kind, _ in mine),
            "heard": [text for _, kind, text in mine if kind == "turn over"],
            "triggers": [text for _, kind, text in mine if kind == "trigger"],  # why Flux ended each turn
        })

    said = []
    for message in context.get_messages():
        # Provider-specific entries (e.g. Anthropic's own message format) wrap a dict.
        message = getattr(message, "message", message)
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            said.append(content if isinstance(content, str) else " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)))
    return {"label": label, "turns": results, "said": said, "recording": str(path)}


def print_report(call: dict):
    show = lambda v: "     -" if v is None else f"{v:+6d}"
    print(f"\n{call['label']}: times in ms from the caller's last sound (negative = before it).")
    print(f"{'turn':16} {'draft':>7} {'turn over':>10} {'first word':>11}   draft reply   what Flux heard")
    for i, t in enumerate(call["turns"]):
        print(f"{t['turn'][-16:]:16} {show(t['draft_ms']):>7} {show(t['turn_over_ms']):>10} "
              f"{show(t['first_word_ms']):>11}   {(t['draft'] or '-'):11}   {' | '.join(t['heard'])[:60]}")
        notes = (["CUT OFF: the agent replied before the caller had finished"] if t["cut_off"] else []) + \
                [f"draft thrown away: {why[:150]}" for why in t["thrown"]] + \
                ([f"{t['carried_on']} draft(s) dropped as the caller carried on"] if t["carried_on"] else []) + \
                (["first LLM request of the call"] if i == 0 else [])
        for n in notes:
            print(f"{'':16} ^ {n}")
        if t.get("triggers"):
            print(f"{'':16}   Flux ended the turn because: {', '.join(t['triggers'])}")
    print("\nWhat the agent said:")
    for text in call["said"]:
        print(f"  - {text}")
    print(f"\nCall recording (caller left, agent right): {call['recording']}")


def need_keys(llm: str):
    load_dotenv(Path(__file__).parent / ".env")
    needed = ["DEEPGRAM_API_KEY", {"haiku": "ANTHROPIC_API_KEY", "qwen": "GROQ_API_KEY"}.get(
        llm, "GOOGLE_CLOUD_PROJECT" if os.getenv("GOOGLE_CLOUD_PROJECT") else "GOOGLE_API_KEY")]
    if missing := [k for k in needed if not os.getenv(k)]:
        sys.exit(f"Missing in .env: {' '.join(missing)}")


async def main():
    args = argparse.ArgumentParser(description="Call the agent with your recordings and time each turn")
    args.add_argument("--llm", choices=["haiku", "qwen", *GEMINI], default="haiku")
    args.add_argument("--turns", nargs="+", default=TURNS, help="recordings in clips/, in order")
    args = args.parse_args()
    need_keys(args.llm)
    print(f"Calling the agent ({args.llm})...")
    call = await run_call({name: load_clip(name) for name in args.turns}, args.llm, label="your recordings")
    if call["turns"]:
        print_report(call)


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")  # show Pipecat's errors, hide its chatter
    asyncio.run(main())
