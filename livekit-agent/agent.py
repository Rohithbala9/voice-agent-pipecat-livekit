"""The LiveKit voice agent: Deepgram Flux -> LLM -> Deepgram voice, with the LLM
started early on Flux's draft. The same models and settings as
pipecat-agent/agent.py, so the two platforms can be compared fairly.

    caller -> line in -> Flux -> turn handling -> LLM -> voice -> trimmer -> line out -> caller

Shared with Pipecat (values read from its files by same_as_pipecat.py, reasons
written down there):
  Flux                  draft at 0.3, turn over at 0.7, 5 s timeout
  LLM and its prompt    Haiku 5.5 (effort low, thinking off) by default; Qwen and Gemini can be picked
  voice                 Deepgram Aura-2 helena, 24 kHz (LiveKit's default is
                        andromeda, which had ~330 ms of quiet before its first word)
  trimming the voice    quiet before the first word cut to 50 ms

Starting early works as in Pipecat: the LLM starts on Flux's draft and its text
is held; at turn over the held reply is kept if the final transcript matches,
or thrown away and the LLM runs again. The voice only starts once the turn is
over (preemptive_tts off), as chosen for Pipecat.

The settings below are LiveKit's own.
"""

import os

from livekit.agents import Agent, AgentSession, llm as lk_llm
from google.genai import types as gemini_types
from livekit.plugins import anthropic, deepgram, google, groq

from same_as_pipecat import (
    CALLER_RATE, EAGER_EOT_THRESHOLD, EOT_THRESHOLD, EOT_TIMEOUT_MS, GEMINI, GEMINI_LOCATION, MAX_TOKENS, SYSTEM,
    VOICE, VOICE_RATE,
)
from trimmer import trim_quiet

# Who decides the caller has finished.
#   "stt":  Flux does, as in Pipecat.
#   A turn-detector model (LiveKit's own): reads the transcript and judges whether
#           the sentence is complete. Needs a voice-activity detector and adds its
#           own wait. Live calls use one: see AUDIO_TURN_DETECTOR below.
#   Why "stt" in the call tests: both platforms then use the same turn decision, so any difference
#   in the wait comes from the platform.
TURN_DETECTION = "stt"

# LiveKit's own audio turn detector instead of Flux.
#   Live calls use it (2026-12-22; the page can switch back to Flux). On
#   20 US clips it was 207 ms faster than Flux at the median clip, but cut off 1
#   caller where Flux cut off none. The call tests use Flux unless this is set:
#   AUDIO_TURN_DETECTOR=v1 (LiveKit Cloud) or v1-mini (on this machine).
#   Flux only sends its final transcript once *it* calls the turn over, so a
#   faster detector would still wait for Flux. This run therefore transcribes
#   with Nova-3, which sends finished words as it goes, and uses Silero to
#   notice silence, which is when the detector is asked.
AUDIO_TURN_DETECTOR = os.getenv("AUDIO_TURN_DETECTOR", "")

# After Flux says the turn is over, LiveKit waits until at least this long has
# passed since the caller's last word. If the caller speaks again inside that
# window, their words join the same turn. Pipecat has nothing like it.
#   Higher (say 1.0 s): catches mid-sentence pauses, so fewer cut-offs, but
#                       every turn waits at least that long.
#   0:                  trusts Flux completely, exactly like Pipecat.
#   Why 0 (2026-12-21): Flux already says "turn over" at least ~0.5 s
#   after the last word, so LiveKit's 0.5 s default changes almost nothing, and
#   only much higher values would catch long pauses. Cut-offs are fixed in one
#   place for both platforms, by raising Flux's threshold. 0.5 is to be run once
#   as a comparison: two benchmarks found LiveKit slower than Pipecat but
#   barging in less, and this default may be part of why.
MIN_DELAY_SECS = 0.0

# How much caller audio goes to Flux in each message.
#   Bigger: fewer messages (Deepgram suggests 80 ms), but Flux hears the caller's
#           last sound up to one chunk later.
#   Why 20 ms: what Pipecat sends (it forwards each 20 ms chunk as it arrives);
#   LiveKit's default of 50 ms would add up to 30 ms that Pipecat doesn't have.
FLUX_CHUNK_MS = 20


def make_stt() -> deepgram.STTv2:
    return deepgram.STTv2(
        model="flux-general-en",
        sample_rate=CALLER_RATE,
        audio_chunk_duration_ms=FLUX_CHUNK_MS,
        eager_eot_threshold=EAGER_EOT_THRESHOLD,  # off by default here: no drafts, no early start
        eot_threshold=EOT_THRESHOLD,
        eot_timeout_ms=EOT_TIMEOUT_MS,
        mip_opt_out=True,  # don't let Deepgram use the calls to train models
    )


class HaikuNoThinking(anthropic.LLM):
    """LiveKit's Haiku with thinking off. The plugin has no setting for it, so it's
    added to each request. Why off: see make_llm in pipecat-agent/agent.py."""

    def chat(self, **kwargs):
        extra = kwargs.pop("extra_kwargs", None)
        extra = {**extra} if isinstance(extra, dict) else {}
        return super().chat(**kwargs, extra_kwargs={**extra, "thinking": {"type": "disabled"}})


def make_llm(name: str) -> lk_llm.LLM:
    """The same models and settings as pipecat-agent/agent.py."""
    if name == "haiku":  # the default: steady, and no daily request cap
        return HaikuNoThinking(model="claude-haiku-5-5", max_tokens=MAX_TOKENS, effort="low")
    if name == "qwen":  # first word ~445 ms sooner than Haiku, but the wait only ~45 ms shorter; 100 requests a day
        return groq.LLM(
            model="qwen/qwen3.8-27b",
            max_completion_tokens=MAX_TOKENS,
            reasoning_effort="none",  # else its thinking is streamed and read aloud
        )
    if name in GEMINI:  # thinking levels explained in pipecat-agent/llm_test.py
        model, level = GEMINI[name]
        # Vertex AI when GOOGLE_CLOUD_PROJECT is set (the VM), the key otherwise;
        # the same choice as Pipecat's, explained in pipecat-agent/llm_test.py.
        project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        reach = ({"vertexai": True, "project": project, "location": GEMINI_LOCATION} if project
                 else {"api_key": os.environ["GOOGLE_API_KEY"].strip()})
        return google.LLM(
            model=model,
            **reach,
            max_output_tokens=MAX_TOKENS,
            thinking_config=gemini_types.ThinkingConfig(thinking_level=gemini_types.ThinkingLevel(level.upper())),
        )
    raise ValueError(f"unknown LLM {name!r}: choose haiku, qwen or one of {', '.join(GEMINI)}")


def make_voice() -> deepgram.TTS:
    return deepgram.TTS(
        model=VOICE,  # set explicitly: LiveKit's default voice is andromeda
        sample_rate=VOICE_RATE,
        mip_opt_out=True,
        api_key=os.environ["DEEPGRAM_API_KEY"],
    )


class DemoAirAgent(Agent):
    """The booking-line agent. Its only change to LiveKit's defaults is trimming
    the quiet before each reply's first word."""

    def __init__(self, system: str = SYSTEM) -> None:
        super().__init__(instructions=system)

    async def tts_node(self, text, model_settings):
        async for frame in trim_quiet(Agent.default.tts_node(self, text, model_settings)):
            yield frame


def build_session(llm: str = "haiku", detector: str = AUDIO_TURN_DETECTOR, vad=None,
                  local_fallback: bool = False) -> AgentSession:
    """detector: "" for Flux, or a LiveKit audio detector ("v1"). vad: an already
    loaded Silero, so a call doesn't wait for it. local_fallback: if LiveKit's
    cloud detector fails, use its small local one (live calls) rather than stop
    (tests, which must measure one detector only)."""
    extra = {}
    if detector:
        from livekit.agents import inference
        from livekit.plugins import silero
        turn_detection = inference.TurnDetector(version=detector, local_fallback=local_fallback)
        stt = deepgram.STT(model="nova-3", sample_rate=CALLER_RATE, mip_opt_out=True)
        extra["vad"] = vad or silero.VAD.load()
    else:
        turn_detection, stt = TURN_DETECTION, make_stt()
    return AgentSession(
        stt=stt,
        **extra,
        llm=make_llm(llm),
        tts=make_voice(),
        turn_handling={
            "turn_detection": turn_detection,
            "endpointing": {"min_delay": MIN_DELAY_SECS},
            "preemptive_generation": {
                "enabled": True,          # LiveKit's default, written out to be visible
                "preemptive_tts": False,  # hold the LLM's text, not audio, as in Pipecat
            },
        },
    )
