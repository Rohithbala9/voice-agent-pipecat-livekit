"""The whole LiveKit agent on a call: how long does the caller wait?

The LiveKit version of pipecat-agent/call_test.py: the same recordings, the
same stand-in line, the same stopwatch and the same report, so the two
platforms' numbers can be compared directly. For each turn, times are from the
caller's last sound:
  draft       Flux's draft: the LLM starts here
  turn over   Flux confirms: a matching draft's reply is released here
  first word  the agent's first word is heard (within 25 dB of the agent's
              loudest moment, the rule from pipecat-agent/tts_test.py)

    uv run python call_test.py
    uv run python call_test.py --llm qwen

Sends the recordings to Deepgram and the transcripts to the LLM. Keys are read
from pipecat-agent/.env, so they live in one place.
"""

import argparse
import asyncio
import logging
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from livekit.agents.utils import http_context
from livekit.plugins.deepgram import stt_v2

from agent import DemoAirAgent, build_session
from phone_line import PhoneLine
from same_as_pipecat import CALLER_RATE, GREETING, VOICE_RATE

CLIPS = Path(__file__).parent.parent / "clips"
TURNS = ["me_question", "me_flight", "me_booking", "me_phone", "me_yes"]  # as in Pipecat's test
REPLY_DONE_SECS = 1.5  # the agent counts as finished after this long quiet
WORD_BELOW_PEAK_DB = 25.0  # the "first word" rule
OUT = Path(__file__).parent / "out" / "calls"


# --- The same measuring as pipecat-agent (listen.py, call_test.py) ----------

from same_as_pipecat import GEMINI

def load_clip(name: str) -> np.ndarray:
    with wave.open(str(CLIPS / f"{name}.wav")) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (CALLER_RATE, 1, 2):
            sys.exit(f"{name}: need 16 kHz, mono, 16-bit audio")
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


def last_sound(audio: np.ndarray) -> float:
    """When the caller really stopped, read from the waveform (10 ms steps, -45 dB)."""
    step = CALLER_RATE // 100
    blocks = audio[: len(audio) // step * step].reshape(-1, step) / 32768
    loud = np.sqrt((blocks**2).mean(axis=1)) > 10 ** (-45 / 20)
    return (np.flatnonzero(loud)[-1] + 1) * step / CALLER_RATE


def word_times(agent: np.ndarray, rate: int) -> np.ndarray:
    """Start times of every 10 ms block where the agent is speaking a word."""
    block = rate // 100
    blocks = agent[: len(agent) // block * block].reshape(-1, block).astype(np.float32)
    db = 20 * np.log10(np.sqrt((blocks ** 2).mean(axis=1)) / 32768 + 1e-12)
    window = 5  # loudest 50 ms
    peak = max(db[i:i + window].mean() for i in range(0, max(1, len(db) - window), window))
    return np.flatnonzero(db > peak - WORD_BELOW_PEAK_DB) * block / rate


# --- What happened when -------------------------------------------------------

class _Watch:
    """Notes Flux's turn events and whether each draft's reply was kept, on the call's clock.

    Flux's events are read off the messages it sends, the same ones Pipecat's
    handlers fire on. Whether a draft's reply was kept is only in LiveKit's log:
    "using preemptive generation" (kept) or "preemptive generation invalidated"
    (thrown away). A draft dropped because the caller carried on shows up as
    Flux's TurnResumed instead.
    """

    FLUX = {"EagerEndOfTurn": "draft", "TurnResumed": "carried on", "EndOfTurn": "turn over"}

    def __init__(self, line: PhoneLine):
        self.line, self.events = line, []
        self.flux = []  # (time, kind, trigger, confidence): why Flux decided, and how sure it was

    def __enter__(self):
        original = self._original = stt_v2.SpeechStreamv2._process_stream_event
        watch = self

        def spy(stream, data):
            if data.get("type") == "TurnInfo" and data.get("event") in watch.FLUX:
                now, kind = watch.line.now(), watch.FLUX[data["event"]]
                watch.events.append((now, kind, data.get("transcript", "")))
                watch.flux.append((now, kind, data.get("trigger"), data.get("end_of_turn_confidence")))
            return original(stream, data)

        stt_v2.SpeechStreamv2._process_stream_event = spy
        self._log = logging.getLogger("livekit.agents")
        self._level = self._log.level
        self._log.setLevel(logging.DEBUG)
        self._handler = _DraftFate(self)
        self._log.addHandler(self._handler)
        return self

    def __exit__(self, *_):
        stt_v2.SpeechStreamv2._process_stream_event = self._original
        self._log.removeHandler(self._handler)
        self._log.setLevel(self._level)


class _DraftFate(logging.Handler):
    def __init__(self, watch: _Watch):
        super().__init__(logging.DEBUG)
        self.watch = watch

    def emit(self, record):
        text = record.getMessage()
        if "using preemptive generation" in text:
            self.watch.events.append((self.watch.line.now(), "kept", text))
        elif "preemptive generation invalidated" in text:
            self.watch.events.append((self.watch.line.now(), "thrown", text))


# --- The call -----------------------------------------------------------------

async def run_call(clips: dict[str, np.ndarray], llm: str = "haiku", label: str = "call",
                   noise: np.ndarray | None = None) -> dict:
    """One call: the greeting, then each clip as a caller turn, waiting for each reply.
    Returns each turn's times in ms from the caller's last sound, what Flux
    heard, and what the agent said, in the same shape as Pipecat's run_call."""
    line = PhoneLine(CALLER_RATE, VOICE_RATE, noise=noise)
    session = build_session(llm)
    session.input.audio = line.input
    session.output.audio = line.output
    errors, closed = [], asyncio.Event()
    session.on("error", lambda ev: errors.append(ev.error))
    session.on("close", lambda ev: closed.set())  # e.g. a key was refused

    turns = []  # (name, started, last sound)
    # LiveKit's worker normally gives plugins their web connections; this test
    # runs without a worker, so it opens them itself.
    async with http_context.open():
        with _Watch(line) as watch:
            await session.start(DemoAirAgent(), record=False)  # record=False: nothing is uploaded
            session.say(GREETING)
            greeted = asyncio.create_task(line.wait_for_reply(after=0, quiet_secs=REPLY_DONE_SECS))
            gave_up = asyncio.create_task(closed.wait())
            await asyncio.wait([greeted, gave_up], return_when=asyncio.FIRST_COMPLETED)
            greeted.cancel(), gave_up.cancel()
            if not (greeted.done() and not greeted.cancelled() and greeted.result()):
                print(f"The agent never greeted the caller. Errors: {errors or 'none reported'}")
                await session.aclose()
                return {"label": label, "turns": [], "said": [], "recording": None}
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
            replies = [item for item in session.history.items
                       if getattr(item, "role", None) == "assistant" and item.text_content]
            said = [item.text_content for item in replies]
            # LiveKit's own timings for each reply, placed on the call's clock.
            timings = [(m["started_speaking_at"] - line.wall0, m) for m in
                       (dict(item.metrics or {}) for item in replies) if "started_speaking_at" in m]
            await session.aclose()
    await line.input.aclose()

    recording = line.recording()
    OUT.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")
    path = OUT / f"{slug}_{llm}_{time.strftime('%H%M%S')}_{os.getpid()}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2), f.setsampwidth(2), f.setframerate(VOICE_RATE)
        f.writeframes(recording.tobytes())

    words = word_times(recording[:, 1], VOICE_RATE)
    ms = lambda t, last: None if t is None else round((t - last) * 1000)
    results = []
    for i, (name, started, last) in enumerate(turns):
        ends = turns[i + 1][1] if i + 1 < len(turns) else float("inf")
        mine = [(t, kind, text) for t, kind, text in watch.events if started <= t < ends]
        over = [t for t, kind, _ in mine if kind == "turn over"]
        drafts = [t for t, kind, _ in mine if kind == "draft"]
        replies = [t for t in line.reply_starts if started <= t < ends]
        answer = next((t for t in replies if t >= last), None)  # the reply after the caller finished
        first_word = next((t for t in words if answer is not None and answer <= t < ends), None)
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
            "flux": [{"kind": kind, "ms": ms(t, last), "trigger": trigger, "confidence": conf}
                     for t, kind, trigger, conf in watch.flux if started <= t < ends],
            "livekit": [{k: round(v * 1000) for k, v in m.items()
                         if k in ("llm_node_ttft", "llm_node_ttfs", "tts_node_ttfb", "end_of_turn_delay")}
                        for at, m in timings if started <= at < ends],
        })
    if errors:
        print(f"\nLiveKit reported {len(errors)} error(s), first: {errors[0]}")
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
        for f in t.get("flux", []):
            if f["kind"] != "carried on":
                conf = "" if f["confidence"] is None else f", sure {f['confidence']:.2f}"
                print(f"{'':16}   Flux {f['kind']} at {f['ms']:+d} ms (trigger {f['trigger']}{conf})")
        for m in t.get("livekit", []):
            print(f"{'':16}   LiveKit: LLM first token {m.get('llm_node_ttft', '-')} ms, first sentence "
                  f"to voice {m.get('llm_node_ttfs', '-')} ms, voice first audio {m.get('tts_node_ttfb', '-')} ms")
    timed = [t["first_word_ms"] for t in call["turns"] if t["first_word_ms"] is not None and not t["cut_off"]]
    if timed:
        print(f"SUMMARY turns {len(call['turns'])}, timed {len(timed)}, cut off "
              f"{sum(t['cut_off'] for t in call['turns'])}, first word p50 {np.percentile(timed, 50):.0f} "
              f"p95 {np.percentile(timed, 95):.0f}, all {timed}")
    print("\nWhat the agent said:")
    for text in call["said"]:
        print(f"  - {text}")
    print(f"\nCall recording (caller left, agent right): {call['recording']}")


def need_keys(llm: str):
    load_dotenv(Path(__file__).parent.parent / "pipecat-agent" / ".env")
    needed = ["DEEPGRAM_API_KEY", {"haiku": "ANTHROPIC_API_KEY", "qwen": "GROQ_API_KEY"}.get(
        llm, "GOOGLE_CLOUD_PROJECT" if os.getenv("GOOGLE_CLOUD_PROJECT") else "GOOGLE_API_KEY")]
    if missing := [k for k in needed if not os.getenv(k)]:
        sys.exit(f"Missing in pipecat-agent/.env: {' '.join(missing)}")


async def main():
    args = argparse.ArgumentParser(description="Call the LiveKit agent with your recordings and time each turn")
    args.add_argument("--llm", choices=["haiku", "qwen", *GEMINI], default="haiku")
    args.add_argument("--turns", nargs="+", default=TURNS, help="recordings in clips/, in order")
    args = args.parse_args()
    need_keys(args.llm)
    print(f"Calling the LiveKit agent ({args.llm})...")
    call = await run_call({name: load_clip(name) for name in args.turns}, args.llm, label="livekit, your recordings")
    if call["turns"]:
        print_report(call)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    for handler in logging.getLogger().handlers:
        handler.setLevel(logging.ERROR)  # show LiveKit's errors, hide its chatter
    asyncio.run(main())
