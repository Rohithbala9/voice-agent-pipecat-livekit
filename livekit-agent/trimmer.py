"""Trims the quiet at the start of each spoken reply: the LiveKit version of
pipecat-agent/trimmer.py, with the same rule and the same settings (read from
that file by same_as_pipecat.py). The reasons and measurements are there.

In short: the voice's audio often starts with a breath or near-silence before
the first word (60-140 ms for helena, ~300 ms at p95). The audio arrives faster
than it plays, so that quiet adds straight to what the caller waits. This drops
it, keeping 50 ms before the first word so soft starts like the "S" in "Sure"
aren't clipped, and never trims more than 0.5 s.

LiveKit calls Agent.tts_node once per reply, so this wraps that one reply's
audio and needs no reply ids (Pipecat's version has to track them).
"""

from collections.abc import AsyncIterable, AsyncIterator

import numpy as np
from livekit import rtc

from same_as_pipecat import BLOCK_SECS, KEEP_BEFORE_SECS, MAX_TRIM_SECS, TRIM_DB


async def trim_quiet(
    frames: AsyncIterable[rtc.AudioFrame],
    trim_db: float = TRIM_DB,
    keep_before_secs: float = KEEP_BEFORE_SECS,
    max_trim_secs: float = MAX_TRIM_SECS,
) -> AsyncIterator[rtc.AudioFrame]:
    """One reply's audio, minus the quiet before its first word."""
    held = np.empty(0, dtype=np.int16)  # quiet kept back, at most keep_before_secs of it
    dropped = 0                          # samples dropped so far
    trimming = True
    async for frame in frames:
        if not trimming:
            yield frame
            continue
        rate, channels = frame.sample_rate, frame.num_channels
        audio = np.concatenate([held, np.frombuffer(bytes(frame.data), dtype=np.int16)])
        block = int(rate * BLOCK_SECS) * channels
        keep = int(rate * keep_before_secs) * channels
        cap = int(rate * max_trim_secs) * channels
        first_word = next((i for i in range(0, len(audio) - block + 1, block)
                           if _db(audio[i:i + block]) > trim_db), None)
        if first_word is not None:
            # The first word: let audio through from just before it.
            drop = min(max(0, first_word - keep), cap - dropped)
        else:
            # All quiet so far: hold back the last bit, drop the rest, up to the cap.
            drop = min(max(0, len(audio) - keep), cap - dropped)
            if dropped + drop < cap:
                dropped += drop
                held = audio[drop:]
                continue
        # Found the first word, or trimmed as much as allowed: stop trimming.
        trimming, held = False, held[:0]
        rest = audio[drop:]
        if len(rest):
            yield rtc.AudioFrame(rest.tobytes(), rate, channels, len(rest) // channels)


def _db(samples: np.ndarray) -> float:
    rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
    return 20 * np.log10(rms / 32768 + 1e-12)
