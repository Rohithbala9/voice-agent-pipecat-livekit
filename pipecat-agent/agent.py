"""The Pipecat voice agent: Deepgram Flux -> LLM -> Deepgram voice, with the LLM
started early on Flux's draft.

    caller -> line in -> Flux -> user turns -> LLM -> voice -> trimmer -> line out -> caller
                                                                     \\-> what the agent said

Each piece was measured on its own first, and its settings live with that test:

  Flux turn detection   transcribe.py   draft at 0.3, turn over at 0.7, 5 s timeout
  LLM and its prompt    llm_test.py     Haiku 5.5 by default; Qwen and Gemini can be picked
  voice                 tts_test.py     Deepgram Aura-2 helena, 24 kHz
  trimming the voice    trimmer.py      quiet before the first word cut to 50 ms

Starting early (new here):
  1. Flux sends a draft ("probably finished"). The LLM starts on the draft
     transcript, but Pipecat holds its reply inside the LLM service.
  2. Flux confirms turn over. If the final transcript matches the draft, the
     held reply goes to the voice, with no second LLM call. If not, or if the
     caller carried on talking, it's thrown away and the LLM runs again.
  The hold is on the LLM's text, so starting early hides the LLM's time, not the
  voice's. Holding audio instead was rejected for now: with a fast LLM it only
  helps when the head start is longer than the LLM's own time, which our
  recordings rarely gave (see transcribe.py results), and every thrown-away
  draft would then also cost a voice request.
"""

import os

from anthropic import AsyncAnthropic
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.anthropic.llm import AnthropicLLMService, AnthropicThinkingConfig
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import LLMService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import NormalizedMatch
from pipecat.turns.user_turn_strategies import EagerUserTurnStrategies

from listen import RATE as CALLER_RATE  # 16 kHz, what Flux expects
from llm_test import GEMINI, MAX_TOKENS, SYSTEM, gemini_llm
from transcribe import EOT_THRESHOLD, make_stt
from trimmer import QuietTrimmer
from tts_test import RATE as VOICE_RATE, VOICE
from usecases import SHARED, USE_CASES

# When is a draft "the same" as the final transcript, so its reply can be kept?
#   NormalizedMatch: ignores capitals and punctuation (Pipecat's default).
#   ExactMatch:      any difference throws the draft away.
#   Why normalized: Flux punctuates the final transcript but not the draft, so
#   exact matching would throw away nearly every draft over a full stop. A real
#   word change ("flight too" vs "flight to") still fails the match, as it should.
MATCH_POLICY = NormalizedMatch()

# How long a draft may wait for turn over before it's given up.
#   Longer: a draft survives a long pause. Shorter: a stuck draft is dropped sooner.
#   Why 5 s: the same as Flux's own timeout (EOT_TIMEOUT_MS), so a draft is never
#   dropped before Flux would end the turn anyway. Our longest draft-to-turn-over
#   was 3.1 s (the booking-number clip).
SPECULATION_TIMEOUT_SECS = 5.0

# Said when the call connects. Real agents greet first, and it opens the voice
# connection before the caller's first turn.
GREETING = "Thanks for calling Demo Air. How can I help?"
AIRLINE = "airline"  # the first kind of call; the others are in usecases.py


_anthropic = None  # one client for every call, so its connections stay open between calls


def instructions(use: str = AIRLINE) -> tuple[str, str]:
    """What the agent says first, and the LLM's instructions, for a kind of call."""
    if use == AIRLINE:
        return GREETING, SYSTEM
    return USE_CASES[use]["greeting"], SHARED + USE_CASES[use]["prompt"]


def make_llm(name: str, system: str = SYSTEM) -> LLMService:
    """The same models and settings llm_test.py measured."""
    global _anthropic
    if name == "haiku":  # the default: steady, and no daily request cap
        _anthropic = _anthropic or AsyncAnthropic()  # reads ANTHROPIC_API_KEY
        return AnthropicLLMService(
            api_key=None,
            client=_anthropic,
            settings=AnthropicLLMService.Settings(
                model="claude-haiku-5-5", system_instruction=system,
                max_tokens=MAX_TOKENS, effort="low",
                # Thinking off (2026-12-22): at effort low it still thought first on 8 of
                # 20 replies. Off, the slowest 5% of first sentences fell from ~1.3 s to
                # ~0.8 s, and it passed 21 of 21 rule checks against 18 with thinking.
                thinking=AnthropicThinkingConfig(type="disabled"),
            ),
        )
    if name == "qwen":  # first word ~445 ms sooner than Haiku, but the wait only ~45 ms shorter; 100 requests a day
        return GroqLLMService(
            api_key=os.environ["GROQ_API_KEY"],
            settings=GroqLLMService.Settings(
                model="qwen/qwen3.8-27b", system_instruction=system,
                max_completion_tokens=MAX_TOKENS,
                reasoning_effort="none",  # else its thinking is streamed and read aloud
            ),
        )
    if name in GEMINI:  # see llm_test.py for each model's thinking level
        model, level = GEMINI[name]
        return gemini_llm(model, level, system)  # Vertex AI on the VM, the key elsewhere; see llm_test.py
    raise ValueError(f"unknown LLM {name!r}: choose haiku, qwen or one of {', '.join(GEMINI)}")


def build_agent(transport: BaseTransport, llm: str = "haiku", rtvi: bool = False,
                system: str = SYSTEM) -> tuple[PipelineWorker, DeepgramFluxSTTService, LLMContext]:
    """The whole agent on a transport. Returns the worker to run, Flux (for its
    events) and the conversation so far. rtvi turns on the protocol Pipecat's
    browser page speaks (bot.py); the call tests don't need it."""
    stt = make_stt(os.environ["DEEPGRAM_API_KEY"], EOT_THRESHOLD)  # enables drafts
    voice = DeepgramTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        mip_opt_out=True,  # don't let Deepgram use the calls to train models
        sample_rate=VOICE_RATE,
        settings=DeepgramTTSService.Settings(voice=VOICE),
    )
    context = LLMContext()
    memory = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # Set out in full rather than left to Flux's recommendation, so the
            # two settings above are visible. Flux decides when turns end.
            user_turn_strategies=EagerUserTurnStrategies(
                match_policy=MATCH_POLICY,
                speculation_timeout=SPECULATION_TIMEOUT_SECS,
            ),
        ),
    )
    pipeline = Pipeline([
        transport.input(),
        stt,
        memory.user(),       # collects what the caller said, starts the LLM on drafts
        make_llm(llm, system),       # holds a draft's reply until turn over
        voice,
        QuietTrimmer(),
        transport.output(),
        memory.assistant(),  # keeps what the agent actually said
    ])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=CALLER_RATE,
            audio_out_sample_rate=VOICE_RATE,
            enable_metrics=True,
        ),
        enable_rtvi=rtvi,
        idle_timeout_secs=None,
    )
    return worker, stt, context
