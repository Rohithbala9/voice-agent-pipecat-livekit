"""The speech-to-speech agent: one Gemini Live model hears the caller and speaks back.

    caller -> line in -> Gemini Live -> line out -> caller

The other two agents chain Flux -> LLM -> voice. Here one model does all three
jobs, so there's no transcript to wait for, but also no draft to start early on,
no step to swap or time by itself, and no text to check before it's spoken.

Same instructions, greeting, audio rates and test phone line as pipecat-agent/
(imported from there), so any difference measured comes from the approach.

Settings:
  MODEL     gemini-3.8-live on Vertex AI: the only Live model that opened a session
            for this project (checked 2026-12-22). Gemini Live 1 ranks higher (90 vs
            76 on Artificial Analysis) but needs a Gemini API key with credit; set
            S2S_MODEL=models/gemini-live-1 to use it.
  LOCATION  us-central1: refused in "global"; also where our server is.
  VOICE     Charon, Pipecat's default. Not tuned.
  LANGUAGE  en-US: the callers.
  SILENCE_MS / turn detection
            How long Gemini waits in silence before it answers. Lower: faster, but
            cuts off callers who pause. Higher: safer, slower. None = Google's own
            default, the honest starting point; it's the one speed knob here, the
            counterpart of Flux's 0.7. S2S_SILENCE_MS sets it for a test.
"""

import os
import sys
from pathlib import Path

PIPECAT = Path(__file__).resolve().parent.parent / "pipecat-agent"
sys.path.append(str(PIPECAT))  # share its settings; append, so files here win

from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService, GeminiVADParams
from pipecat.services.google.gemini_live.vertex.llm import GeminiLiveVertexLLMService
from pipecat.transports.base_transport import BaseTransport

from agent import CALLER_RATE, GREETING, VOICE_RATE
from llm_test import MAX_TOKENS, SYSTEM

MODEL = os.getenv("S2S_MODEL", "google/gemini-3.8-live")
LOCATION = "us-central1"
VOICE = "Charon"
LANGUAGE = "en-US"
SILENCE_MS = int(os.environ["S2S_SILENCE_MS"]) if os.getenv("S2S_SILENCE_MS") else None


def make_live(system: str = SYSTEM) -> GeminiLiveLLMService:
    settings = dict(model=MODEL, voice=VOICE, language=LANGUAGE,
                    system_instruction=system, max_tokens=MAX_TOKENS)
    if SILENCE_MS is not None:
        settings["vad"] = GeminiVADParams(silence_duration_ms=SILENCE_MS)
    if MODEL.startswith("models/"):  # Gemini API key
        return GeminiLiveLLMService(api_key=os.environ["GOOGLE_API_KEY"].strip(),
                                    settings=GeminiLiveLLMService.Settings(**settings))
    return GeminiLiveVertexLLMService(  # signs in as the server's own Google identity
        project_id=os.environ["GOOGLE_CLOUD_PROJECT"].strip(), location=LOCATION,
        settings=GeminiLiveVertexLLMService.Settings(**settings))


def build_agent(transport: BaseTransport, rtvi: bool = False, greeting: str = GREETING,
                system: str = SYSTEM) -> tuple[PipelineWorker, LLMContext]:
    """Queue an LLMRunFrame on the worker to make it greet the caller."""
    context = LLMContext([{"role": "user", "content":
                           f'The call has just connected. Say exactly this and nothing else: "{greeting}"'}])
    memory = LLMContextAggregatorPair(context)
    worker = PipelineWorker(
        Pipeline([transport.input(), memory.user(), make_live(system), transport.output(), memory.assistant()]),
        params=PipelineParams(audio_in_sample_rate=CALLER_RATE, audio_out_sample_rate=VOICE_RATE,
                              enable_metrics=True),
        enable_rtvi=rtvi,
        idle_timeout_secs=None,
    )
    return worker, context
