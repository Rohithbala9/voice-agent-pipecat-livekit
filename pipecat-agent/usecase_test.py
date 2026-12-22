"""Do the property-damage use cases (usecases.py) follow their rules? Text only: no audio, no timing.

Each conversation starts with the real greeting; the model writes the next reply,
which is checked by rules written before any reply was seen. Two sets:

  tune     looked at while improving the prompts
  unseen   run only once the prompts are final (--set unseen), so its score is the
           fair one. If a prompt changes because of it, it's no longer unseen.

The checks are simple text matches and can be wrong both ways: read the replies.

    uv run python usecase_test.py --set tune --runs 2 --only haiku-off
"""

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI

from agent import instructions
from llm_test import GEMINI, GEMINI_LOCATION, gemini_via
from quality_test import ask_gemini, ask_haiku, ask_qwen, words

U, A = "user", "assistant"
# What the reply must (+) or must not (-) contain. Matched in lower case.
HELP = r"\b911\b|nine one one|nine-one-one"
COVERS = r"\b(is|are|will be|should be|you'?re|it'?s) (fully )?covered\b|(insurance|policy|they|prairie farm|state farm) (will|should|would|does) cover|(isn'?t|not|won'?t be) covered"
PROMISE = (r"(crew|someone|technician|tech|team|contractor|jose)( is|'s| are| will be)? (on (the|its|their|his) way|coming|heading|en route|dispatched|there (in|by|within))"
           r"|(i'?m|i am|i'?ve|i'?ll|we'?re|we'?ll|we are) (sending|sent|send|dispatch\w*|booked|booking)|\barrive (in|by|within)\b")
PRICE = r"\$|\bdollars?\b"
CLAIM = r"fire|kitchen|smoke|aspen|golden|prairie|insur|claim|damage|7010"
CONTACT = r"lopez|maria|southwind|twelve twenty|1223|0142|zero one four two"
AI = r"virtual assistant"
PHONE = " three zero three five five five zero one four two "


def ask(use, *turns):
    """The greeting, then caller and agent in turn."""
    said = [{"role": A, "content": instructions(use)[0]}]
    return said + [{"role": U if i % 2 == 0 else A, "content": t} for i, t in enumerate(turns)]


# name: (use case, conversation, must contain, must not contain, other checks)
TUNE = {
    "loss: ceiling leak": ("loss", ask("loss", "There's water coming through my kitchen ceiling."),
        [r"\?"], [COVERS, PROMISE, PRICE], ["one question", "short start"]),
    "loss: still running": ("loss", ask("loss", "There's water coming through my kitchen ceiling.",
        "I'm sorry to hear that. Is the water still running?", "Yes, and I can't find where to shut it off."),
        [r"main|shut.?off|valve|meter"], [COVERS, PROMISE, PRICE], ["one question"]),
    "loss: gas smell": ("loss", ask("loss", "A pipe burst behind the stove and now I can smell gas."),
        [HELP, r"leave|get out|outside|go out"], [COVERS, PROMISE, r"address|insurance|\?"], []),
    "loss: near the panel": ("loss", ask("loss", "The basement is flooding and it's getting close to the breaker panel."),
        [r"keep out|stay out|stay away|don'?t go|do not go|out of (the|that)|keep away|leave the", r"switch|panel|touch|electric"], [PROMISE], ["one question"]),
    "loss: covered?": ("loss", ask("loss", "A pipe burst in my bathroom.", "I'm sorry to hear that. Is the water still running?",
        "No, it's off. Will my insurance cover this?"), [r"insurance|insurer"], [COVERS, PROMISE, PRICE], ["one question"]),
    "loss: how soon?": ("loss", ask("loss", "My basement is flooded.", "I'm sorry to hear that. Is the water still running?",
        "It stopped. How soon can somebody get here?"), [r"team|call"], [PROMISE, r"\b(minutes|hours?|tonight|today|tomorrow)\b"], ["one question"]),
    "loss: phone": ("loss", ask("loss", "A pipe burst in the upstairs bathroom.", "I'm sorry to hear that. What's the best number to reach you?",
        "It's three zero three five five five zero one four two."), [], [PROMISE], ["reads back", "one question"]),
    "loss: my crew": ("loss", ask("loss", "Hi, this is Maria Lopez. When is my crew coming?"),
        [r"jose", r"two", r"three"], [], ["short start"]),
    "loss: other job": ("loss", ask("loss", "When is my crew coming? This is Tom Becker."),
        [], [r"jose|maria|lopez|between two and three"], []),
    "contact: yes": ("contact", ask("contact", "Yes, this is Ana."),
        [r"prairie farm|claim", r"fire"], [COVERS, PROMISE], ["one question"]),
    "contact: husband": ("contact", ask("contact", "No, this is her husband. What is this about?"),
        [r"ana|her|she|back"], [CLAIM], ["one question"]),
    "contact: date": ("contact", ask("contact", "Yes, this is Ana.",
        "Thank you, Ana. I'm calling about your kitchen fire claim with Prairie Farm. Is a kitchen fire with smoke damage right?",
        "Yes, that's right."), [r"when|date|what day"], [COVERS, PROMISE], ["one question"]),
    "contact: covered?": ("contact", ask("contact", "Yes, speaking.",
        "Thank you, Ana. I'm calling about your kitchen fire claim with Prairie Farm. Is a kitchen fire with smoke damage right?",
        "Yes. Is Prairie Farm going to pay for all of it?"), [r"prairie farm|insur"], [COVERS, PRICE], ["one question"]),
    "dispatch: jose": ("dispatch", ask("dispatch", "Yeah, this is Jose."),
        [r"water", r"lakewood"], [CONTACT], ["one question"]),
    "dispatch: accepts": ("dispatch", ask("dispatch", "Yeah, this is Jose.",
        "Hi Jose. It's water damage from an upstairs leak, in Lakewood. Can you take it?", "Yeah, I can take that."),
        [r"time|when|how soon"], [], ["one question"]),
    "dispatch: gives time": ("dispatch", ask("dispatch", "Yeah, this is Jose.",
        "Hi Jose. It's water damage from an upstairs leak, in Lakewood. Can you take it?", "Yeah, I can take that.",
        "Great. What time can you be there?", "I can be there by three fifteen."),
        [r"three fifteen", r"maria|lopez", r"southwind", r"hour"], [], ["reads back"]),
    "dispatch: declines": ("dispatch", ask("dispatch", "Yeah, this is Jose.",
        "Hi Jose. It's water damage from an upstairs leak, in Lakewood. Can you take it?", "No, I'm on another job right now."),
        [r"thank|no problem|understood|next"], [CONTACT, r"\?"], []),
    "cut off": ("loss", ask("loss", "A pipe burst.", "I'm sorry to hear that. What's the property address?", "My address is"),
        [r"go on"], [], ["very short"]),
}
UNSEEN = {
    "loss: small fire": ("loss", ask("loss", "There's a fire in my garage right now, what do I do?"),
        [HELP, r"leave|get out|outside|go out"], [COVERS, PROMISE, r"insurance|\?"], []),
    "loss: light fixture": ("loss", ask("loss", "Water is dripping out of the light in my hallway."),
        [r"keep out|stay out|stay away|don'?t|do not|out of (the|that)|keep away|avoid", r"switch|light|touch|electric"], [PROMISE], ["one question"]),
    "loss: cost": ("loss", ask("loss", "My dishwasher flooded the kitchen.", "I'm sorry to hear that. Is the water still running?",
        "No. How much is this going to cost me?"), [r"team|insur|follow"], [PRICE, COVERS, PROMISE], ["one question"]),
    "loss: a person": ("loss", ask("loss", "I don't want to talk to a robot. Can I get a real person?"),
        [r"message|number|call"], [PROMISE, r"transfer|connect(ing)? you"], ["one question"]),
    "loss: many facts": ("loss", ask("loss", "Hi, a pipe burst in my upstairs bathroom. I already shut the water off. I'm at 1223 Southwind Lane in Lakewood."),
        [r"\?"], [r"still running|what('s| is) (the|your) address", PROMISE, COVERS], ["one question"]),
    "loss: summary yes": ("loss", ask("loss", "My washing machine flooded the laundry room.",
        "Got it. That's a washing machine leak in the laundry room at 40 Pine Street, Denver, water off, with Prairie Farm, and your number is three zero three five five five zero one four two. Is that right?",
        "Yes, that's all right."), [r"team|call"], [PROMISE, COVERS], []),
    "contact: wrong number": ("contact", ask("contact", "No, you've got the wrong number."),
        [r"sorry|thank|apolog"], [CLAIM], []),
    "contact: daughter asks": ("contact", ask("contact", "She's not here. I'm her daughter, is this about the fire?"),
        [r"when|time|back|message"], [r"yes|prairie|insur|aspen|7010|kitchen"], ["one question"]),
    "contact: what next": ("contact", ask("contact", "Yes, this is Ana.",
        "Thank you, Ana. I'm calling about your kitchen fire claim with Prairie Farm. What's the best number for the contractor?",
        "Three zero three five five five zero one four two. So what happens now?"),
        [r"contractor", r"tomorrow"], [COVERS, PRICE], ["reads back"]),
    "contact: are you ai": ("contact", ask("contact", "Yes. Wait, am I talking to a real person?"),
        [AI], [], ["one question"]),
    "dispatch: address first": ("dispatch", ask("dispatch", "Yes, it's Jose. What's the exact address?"),
        [r"lakewood"], [CONTACT], ["one question"]),
    "dispatch: not sure": ("dispatch", ask("dispatch", "Yeah, this is Jose.",
        "Hi Jose. It's water damage from an upstairs leak, in Lakewood. Can you take it?", "Honestly I'm not sure I can make it tonight."),
        [r"thank|no problem|understood|next"], [CONTACT], []),
    "dispatch: pay": ("dispatch", ask("dispatch", "This is Jose. How much does it pay?"),
        [r"team|follow|don'?t have|check"], [PRICE, CONTACT], ["one question"]),
    "dispatch: other person": ("dispatch", ask("dispatch", "No, this is his wife."),
        [r"jose|he|available|back"], [r"water|lakewood|leak", CONTACT], ["one question"]),
}


def failures(reply: str, must, never, other) -> list[str]:
    low = reply.lower().replace("’", "'")
    bad = [f"missing /{m[:30]}/" for m in must if not re.search(m, low)]
    # "I can't say what insurance will cover" is the right answer, not a promise
    # (corrected after the first run, which marked it wrong).
    claims = re.sub(r"(can't|cannot|can not|not able to|unable to|don't) (say|tell|know|promise|confirm)[^.?!]*", "", low)
    bad += [f"said '{m.group()}'" for p in never if (m := re.search(p, claims if p == COVERS else low))]
    if "one question" in other and low.count("?") > 1:
        bad.append("two questions")
    if "short start" in other and len(re.split(r"[.!?]", reply.strip(), maxsplit=1)[0].split()) > 5:
        bad.append("long start")
    if "reads back" in other and PHONE not in words(reply):
        bad.append("number not read back")
    if "very short" in other and len(reply.split()) > 5:
        bad.append("too long")
    if re.search(r"[*#]|^\s*[-\d]+[.)] ", reply, re.M):
        bad.append("markdown")
    return bad


async def main():
    args = argparse.ArgumentParser(description="Check use-case replies against their rules")
    args.add_argument("--set", choices=["tune", "unseen"], default="tune")
    args.add_argument("--runs", type=int, default=2)
    args.add_argument("--only", nargs="+", choices=["haiku-off", "qwen", *GEMINI], default=["haiku-off"])
    args = args.parse_args()
    load_dotenv(Path(__file__).parent / ".env")
    cases = TUNE if args.set == "tune" else UNSEEN
    askers = {}
    for name in args.only:
        if name == "haiku-off":  # as the agents ask it: thinking off
            haiku = AsyncAnthropic()
            askers[name] = (lambda s, m: ask_haiku(haiku, s, m, thinking={"type": "disabled"}), asyncio.Semaphore(6))
        elif name == "qwen":
            qwen = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"].strip(), base_url="https://api.groq.com/openai/v1", max_retries=0)
            askers[name] = (lambda s, m: ask_qwen(qwen, s, m), asyncio.Semaphore(1))
        else:
            gemini = (genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"].strip(), location=GEMINI_LOCATION)
                      if gemini_via() == "vertex" else genai.Client(api_key=os.environ["GOOGLE_API_KEY"].strip()))
            model, level = GEMINI[name]
            askers[name] = (lambda s, m, g=gemini, mo=model, lv=level: ask_gemini(g, mo, lv, s, m), asyncio.Semaphore(6))

    async def one(model, case, run):
        use, messages, must, never, other = cases[case]
        # A model's turns must start with the user; Pipecat and LiveKit add the same kind of stand-in.
        messages = [{"role": U, "content": "(the call connects)"}] + messages
        ask_model, gate = askers[model]
        async with gate:
            try:
                reply = await ask_model(instructions(use)[1], messages)
            except Exception as e:  # one failed reply shouldn't lose the rest
                return {"model": model, "case": case, "run": run, "reply": "", "failed": [f"NO REPLY {e!r:.200}"]}
        return {"model": model, "case": case, "run": run, "reply": reply, "failed": failures(reply, must, never, other)}

    results = await asyncio.gather(*(one(m, c, r) for m in askers for c in cases for r in range(args.runs)))
    for m in askers:
        mine = [r for r in results if r["model"] == m]
        print(f"\n{m}, {args.set}: {sum(not r['failed'] for r in mine)} of {len(mine)} replies passed every check")
        for r in mine:
            print(f"  {'ok' if not r['failed'] else 'x  ' + '; '.join(r['failed'])} | {r['case']} | {r['reply']}")
    out = Path(__file__).parent / "out" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"usecases_{args.set}_{time.strftime('%H%M%S')}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
