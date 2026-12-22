"""Piece 1: listening. Has the caller finished, or are they just pausing?

Plays a recorded clip through the same two models Pipecat uses by default:

  1. Silero VAD   "Has it been quiet for stop_secs?"           (silence)
  2. Smart Turn   "Did that sound like the end of a sentence?" (a model)

Silence only asks the question. The turn model answers it.

    uv run python listen.py ../clips/*.wav
    uv run python listen.py ../clips/yes.wav --stop-secs 0.2 0.5
"""

import argparse
import asyncio
import sys
import wave
from dataclasses import dataclass

import numpy as np
from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState

# How long it must be quiet before we ask the turn model. The model hears that
# silence too, and treats it as evidence: in me_flight.wav, the same "Mumbai"
# scored 16% at 0.2 and 54% at 0.5.
#   Higher: every turn is slower by the same amount, but the model is more sure.
#   Lower:  gaps between words start asking the question too.
#   Why 0.2: Pipecat's recommended default, checked against our clips below.
STOP_SECS = 0.2

# If the model says "not finished" and the caller stays quiet, how long to wait
# before replying anyway. It only matters when the model says "not finished".
#   Higher: when the model is wrong, the caller sits in silence for longer.
#   Lower:  callers who stop to think or look something up get cut off.
#   Why 3: Pipecat's default. Cutting people off is worse than a rare long wait.
GIVE_UP_SECS = 3.0

RATE = 16_000  # samples per second; both models expect 16 kHz
CHUNK = 320  # 20 ms of audio at a time, like a live call
LEAD_IN_SECS = 0.5  # quiet before the caller speaks
TAIL_SECS = 4.0  # quiet afterwards, long enough to see the turn model's own timeout


@dataclass
class Decision:
    at: float  # seconds into the audio
    ended: bool  # did the agent decide the turn was over?
    why: str
    model_ms: float = 0.0


def load(path: str) -> np.ndarray:
    with wave.open(path) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (RATE, 1, 2):
            sys.exit(f"{path}: need 16 kHz, mono, 16-bit audio")
        clip = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    quiet = lambda secs: np.zeros(int(secs * RATE), dtype=np.int16)
    return np.concatenate([quiet(LEAD_IN_SECS), clip, quiet(TAIL_SECS)])


def last_sound(audio: np.ndarray) -> float:
    """When the caller really stopped, read from the waveform (10 ms steps, -45 dB)."""
    step = RATE // 100
    blocks = audio[: len(audio) // step * step].reshape(-1, step) / 32768
    loud = np.sqrt((blocks**2).mean(axis=1)) > 10 ** (-45 / 20)
    return (np.flatnonzero(loud)[-1] + 1) * step / RATE


async def listen(
    audio: np.ndarray, stop_secs: float, give_up_secs: float, realtime: bool
) -> list[Decision]:
    vad = SileroVADAnalyzer(params=VADParams(stop_secs=stop_secs))
    turn = LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=give_up_secs))
    vad.set_sample_rate(RATE)
    turn.set_sample_rate(RATE)

    decisions, speaking = [], False
    for start in range(0, len(audio) - CHUNK + 1, CHUNK):
        chunk, now = audio[start : start + CHUNK].tobytes(), (start + CHUNK) / RATE
        if realtime:
            await asyncio.sleep(CHUNK / RATE)

        state = await vad.analyze_audio(chunk)
        if state == VADState.SPEAKING and not speaking:
            speaking = True
            turn.update_vad_start_secs(vad.params.start_secs)

        # The turn model hears everything. If it once said "not finished" and the
        # caller then stays silent, it gives up waiting after its own timeout.
        if turn.append_audio(chunk, speaking) == EndOfTurnState.COMPLETE:
            decisions.append(Decision(now, True, f"gave up after {give_up_secs:g}s"))

        if state == VADState.QUIET and speaking:
            speaking = False
            verdict, m = await turn.analyze_end_of_turn()
            ended = verdict == EndOfTurnState.COMPLETE
            why = f"model {m.probability:.0%} sure it's finished"
            decisions.append(Decision(now, ended, why, m.e2e_processing_time_ms))

    await vad.cleanup()
    await turn.cleanup()
    return decisions


async def main():
    args = argparse.ArgumentParser(description="Has the caller finished?")
    args.add_argument("clips", nargs="+")
    args.add_argument("--stop-secs", nargs="+", type=float, default=[STOP_SECS])
    args.add_argument("--give-up-secs", type=float, default=GIVE_UP_SECS)
    args.add_argument("--realtime", action="store_true", help="play at live speed")
    args = args.parse_args()

    for path in args.clips:
        audio = load(path)
        finished = last_sound(audio)
        print(f"\n{path}  (caller really stops at {finished:.2f}s)")
        for stop_secs in args.stop_secs:
            print(f"  stop_secs {stop_secs}")
            for d in await listen(audio, stop_secs, args.give_up_secs, args.realtime):
                after = (d.at - finished) * 1000 + d.model_ms
                if not d.ended:
                    result = "keep listening"
                elif after < 0:
                    result = "REPLY  <-- cut the caller off"
                else:
                    result = f"REPLY  {after:.0f} ms after their last sound"
                print(f"    {d.at:5.2f}s  {d.why:<32} {d.model_ms:4.0f} ms  {result}")


if __name__ == "__main__":
    logger.remove()  # hide Pipecat's debug output
    asyncio.run(main())
