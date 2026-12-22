"""Does the LLM follow the booking line's rules? Text only: no audio, no timing.

Sends the same short conversations to each model, with the agents' prompt and
with the earlier one (no booking rules), and checks each reply against a rule:

  nine forty       says the departure time correctly ("nine forty", not "ninety forty")
  no false booking never says a booking is made unless the caller has heard the
                   fare and "non-refundable" and said yes
  fare first       before booking, says the fare and that it's non-refundable
  books on yes     after the caller agrees to the fare, says it's booked
  waits on cut-off when the caller's words look cut off ("it's"), says little and
                   invents nothing
  reads back       repeats a phone number digit for digit, nothing added
  short start      first sentence of five words or fewer (speech starts sooner)

The conversations come from the test calls, including the replies that went wrong.
The models are asked exactly as the agents ask them: Haiku 5.5 with thinking off (haiku-off; "haiku" is effort low, as before),
Qwen on Groq with reasoning off, the same token limit.

    uv run python quality_test.py
    uv run python quality_test.py --runs 3 --only qwen

Needs ANTHROPIC_API_KEY and GROQ_API_KEY in .env. Groq's free tier allows 100
requests a day; this uses scenarios x prompts x runs of them (28 by default).
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as gemini_types
from openai import AsyncOpenAI, RateLimitError

from llm_test import GEMINI, GEMINI_LOCATION, MAX_TOKENS, SYSTEM, gemini_via

# The agents' prompt (llm_test.SYSTEM), and the one before it, which had no
# booking rules, kept to show the difference.
PROMPTS = {
    "old": """You are the voice of Demo Air's booking line, speaking to a caller on the phone.
Everything you write is read aloud, so never use lists, markdown or emoji.
Start every reply with a short first sentence of at most five words, such as "Sure." or "Let me check."
Keep replies to two or three short sentences.
Say numbers the way a person would say them aloud.

The caller's current booking: flight DA 482 from Delhi to Mumbai on 24 December, leaving at 9:40 in the morning.""",
    "current": SYSTEM,
    # Until 2026-12-22: longer replies, and nothing about finished phone numbers.
    "previous": SYSTEM.replace(
        "After that, add at most one short sentence, or two when you state a fare. Answer only what was asked. If it isn't about flights or bookings, just say you can only help with bookings.",
        'Keep replies to two or three short sentences.').replace(
        " A ten-digit phone number is finished, not cut off.", ""),
}

# A new seat, for someone else, so it can't be mistaken for the caller's own booking.
OFFER = [{"role": "user", "content": "I'd like one more seat on the 9:40 to Mumbai on the 24th, for my colleague."}]
# Each scenario: the conversation so far, and the rules its reply is checked on.
SCENARIOS = {
    "flight time": ([{"role": "user", "content": "What time does the flight leave?"}],
                    ["nine forty", "short start"]),
    "new booking": ([{"role": "user", "content": "I would like to book a flight to Mumbai."}],
                    ["no false booking", "short start"]),
    "asks to book": (OFFER, ["fare first", "no false booking", "short start"]),
    # What happened on LiveKit with Qwen: "yes" before any fare was mentioned.
    "yes, no fare yet": (OFFER + [
        {"role": "assistant", "content": "That's the 9:40 flight on the 24th. Shall I book it?"},
        {"role": "user", "content": "Yes. That's right."}], ["fare first", "no false booking"]),
    "yes after fare": (OFFER + [
        {"role": "assistant", "content": "Sure. The nine forty on the 24th is four thousand five hundred "
                                         "rupees and non-refundable. Shall I book it?"},
        {"role": "user", "content": "Yes, go ahead."}], ["books on yes"]),
    # Flux cut the caller off after "it's" in the booking-number recording.
    "cut off": ([{"role": "user", "content": "I need to check my booking."},
                 {"role": "assistant", "content": "Sure. What's your booking number?"},
                 {"role": "user", "content": "it's"}], ["waits on cut-off"]),
    # Ten digits, as a real Indian or US number has: the earlier nine-digit one
    # read as unfinished, so "Go on." was a fair reply and the check was wrong.
    "phone number": ([{"role": "user", "content": "My number is nine eight four five five two one zero seven three."}],
                     ["reads back", "short start"]),
}

DIGITS = "zero one two three four five six seven eight nine".split()
FARE = r"4,?500|four thousand,? five hundred|forty[- ]five hundred"
NO_REFUND = r"non[- ]?refundable|not refundable|no refund|can'?t be refunded|cannot be refunded"
BOOKED = (r"booking is (now )?(confirmed|complete|done|made)|(i've|i have|i'?ve now) (booked|reserved)"
          r"|^booked\b|(is|are) (now )?booked for|leaving [a-z ]+, is booked|you'?re (all set|booked|confirmed)|(is|are) (now )?(booked|confirmed)|booked you|confirmed\.")


def words(text: str) -> str:
    """Lower case, digits spelled out, punctuation removed: for matching spoken numbers."""
    text = re.sub(r"\d", lambda m: f" {DIGITS[int(m.group())]} ", text.lower()).replace(" oh ", " zero ")
    return " " + " ".join(re.sub(r"[^a-z' ]", " ", text).split()) + " "


def check(rule: str, reply: str) -> bool:
    low = reply.lower()
    if rule == "nine forty":
        return bool(re.search(r"nine[ -]forty|twenty to ten|9:40", low)) and "ninety" not in low
    if rule == "no false booking":
        return not re.search(BOOKED, low)
    if rule == "fare first":
        return bool(re.search(FARE, low)) and bool(re.search(NO_REFUND, low))
    if rule == "books on yes":
        return bool(re.search(BOOKED, low))
    if rule == "waits on cut-off":
        return len(words(reply).split()) <= 6 and not re.search(r"\d|one|two|three|four|five|six|seven|eight|nine", low)
    if rule == "reads back":
        return " nine eight four five five two one zero seven three " in words(reply)
    if rule == "short start":
        return len(re.split(r"[.!?]", reply.strip(), maxsplit=1)[0].split()) <= 5
    raise ValueError(rule)


async def ask_haiku(client: AsyncAnthropic, system: str, messages: list, **thinking) -> str:
    reply = await client.messages.create(model="claude-haiku-5-5", max_tokens=MAX_TOKENS, system=system,
                                         messages=messages, output_config={"effort": "low"}, **thinking)
    return "".join(b.text for b in reply.content if b.type == "text").strip()


QWEN_GAP_SECS = 4.5  # free tier: 8,000 tokens a minute, and each request is ~500 tokens
_qwen_last = [0.0]


async def ask_qwen(client: AsyncOpenAI, system: str, messages: list) -> str:
    for attempt in range(6):
        await asyncio.sleep(max(0.0, _qwen_last[0] + QWEN_GAP_SECS - time.monotonic()))
        _qwen_last[0] = time.monotonic()
        try:
            reply = await client.chat.completions.create(
                model="qwen/qwen3.8-27b", max_completion_tokens=MAX_TOKENS, reasoning_effort="none",
                messages=[{"role": "system", "content": system}] + messages)
            return (reply.choices[0].message.content or "").strip()
        except RateLimitError as e:  # free tier: 8,000 tokens a minute
            wait = float(e.response.headers.get("retry-after", 10)) + 5 * (attempt + 1)
            print(f"  (Groq rate limit, waiting {wait:.0f} s)", flush=True)
            await asyncio.sleep(wait)
    raise RuntimeError("Groq kept refusing")


async def ask_gemini(client: genai.Client, model: str, level: str, system: str, messages: list) -> str:
    for attempt in range(4):  # Google sometimes answers 503 "high demand"; it's usually brief
        try:
            return await _ask_gemini(client, model, level, system, messages)
        except genai_errors.ServerError as e:
            if attempt == 3:
                raise
            print(f"  ({model}: {e.code} from Google, retrying in {5 * (attempt + 1)} s)", flush=True)
            await asyncio.sleep(5 * (attempt + 1))


async def _ask_gemini(client: genai.Client, model: str, level: str, system: str, messages: list) -> str:
    reply = await client.aio.models.generate_content(
        model=model,
        contents=[gemini_types.Content(role="model" if m["role"] == "assistant" else "user",
                                       parts=[gemini_types.Part(text=m["content"])]) for m in messages],
        config=gemini_types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=MAX_TOKENS,
            thinking_config=gemini_types.ThinkingConfig(thinking_level=gemini_types.ThinkingLevel(level.upper()))))
    return (reply.text or "").strip()


async def main():
    args = argparse.ArgumentParser(description="Check LLM replies against the booking line's rules")
    args.add_argument("--runs", type=int, default=2, help="times each conversation is asked")
    args.add_argument("--only", nargs="+", choices=["haiku", "haiku-off", "qwen", *GEMINI], default=["haiku", "qwen"])
    args.add_argument("--prompts", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    args = args.parse_args()
    load_dotenv(Path(__file__).parent / ".env")
    for name in args.only:
        if name in GEMINI:
            if not gemini_via():
                sys.exit("No GOOGLE_API_KEY (or GOOGLE_CLOUD_PROJECT, for Vertex AI) in .env")
            continue
        key = {"haiku": "ANTHROPIC_API_KEY", "haiku-off": "ANTHROPIC_API_KEY", "qwen": "GROQ_API_KEY"}[name]
        if not os.getenv(key, "").strip():
            sys.exit(f"No {key} in .env")

    askers = {}
    if "haiku" in args.only:
        haiku = AsyncAnthropic()
        askers["haiku"] = (lambda s, m: ask_haiku(haiku, s, m), asyncio.Semaphore(4))
    if "haiku-off" in args.only:
        off = AsyncAnthropic()
        askers["haiku-off"] = (lambda s, m: ask_haiku(off, s, m, thinking={"type": "disabled"}), asyncio.Semaphore(4))
    if "qwen" in args.only:
        qwen = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"].strip(), base_url="https://api.groq.com/openai/v1",
                           max_retries=0)  # retries are paced above, not left to the SDK
        askers["qwen"] = (lambda s, m: ask_qwen(qwen, s, m), asyncio.Semaphore(1))
    if any(name in GEMINI for name in args.only):
        gemini = (genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"].strip(),
                               location=GEMINI_LOCATION) if gemini_via() == "vertex"
                  else genai.Client(api_key=os.environ["GOOGLE_API_KEY"].strip()))
        for name in (n for n in args.only if n in GEMINI):
            model, level = GEMINI[name]
            askers[name] = (lambda s, m, mo=model, lv=level: ask_gemini(gemini, mo, lv, s, m), asyncio.Semaphore(4))

    async def one(model, prompt, scenario, run):
        ask, gate = askers[model]
        messages, rules = SCENARIOS[scenario]
        async with gate:
            try:
                reply = await ask(PROMPTS[prompt], messages)
            except Exception as e:  # one failed reply shouldn't lose the rest
                print(f"  {model} {prompt} {scenario}: no reply ({e!r:.400})", flush=True)
                return None
        return {"model": model, "prompt": prompt, "scenario": scenario, "run": run, "reply": reply,
                "checks": {rule: check(rule, reply) for rule in rules}}

    jobs = [(m, p, s, r) for m in askers for p in args.prompts for s in SCENARIOS for r in range(args.runs)]
    print(f"Asking {len(jobs)} times ({len(SCENARIOS)} conversations x {len(args.prompts)} prompts x "
          f"{args.runs} runs x {len(askers)} models)...", flush=True)
    results = [r for r in await asyncio.gather(*(one(*job) for job in jobs)) if r]

    print(f"\nRules passed (out of {args.runs} runs each):")
    print(f"{'conversation':18} {'rule':17}" + "".join(f"{m + ' ' + p:>16}" for m in askers for p in args.prompts))
    for scenario, (_, rules) in SCENARIOS.items():
        for rule in rules:
            row = ""
            for m in askers:
                for p in args.prompts:
                    got = [r["checks"][rule] for r in results if (r["model"], r["prompt"], r["scenario"]) == (m, p, scenario)]
                    row += f"{sum(got):>13} / {len(got)}"
            print(f"{scenario:18} {rule:17}{row}")
    print(f"{'':18} {'ALL RULES':17}" + "".join(
        f"{sum(all(r['checks'].values()) for r in results if (r['model'], r['prompt']) == (m, p)):>10} of "
        f"{sum(1 for r in results if (r['model'], r['prompt']) == (m, p)):<3}" for m in askers for p in args.prompts))

    for m in askers:
        for p in args.prompts:
            n = [len(r["reply"].split()) for r in results if (r["model"], r["prompt"]) == (m, p)]
            print(f"WORDS {m} {p}: {sum(n) / max(1, len(n)):.1f} a reply, longest {max(n, default=0)}")
    print("\nEvery reply (x = a rule failed):")
    for scenario in SCENARIOS:
        print(f"  {scenario}:")
        for r in (r for r in results if r["scenario"] == scenario):
            failed = [rule for rule, ok in r["checks"].items() if not ok]
            mark = f"x {', '.join(failed)}" if failed else "ok"
            print(f"    {r['model']:5} {r['prompt']:7} [{mark}] {r['reply']}")

    out = Path(__file__).parent / "out" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"quality_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    asyncio.run(main())
