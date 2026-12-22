"""Trims the quiet at the start of each spoken reply, so the caller hears the
first word sooner.

The voice service's audio often starts with a breath or near-silence before the
first word: 60-140 ms typically for Deepgram's helena voice, ~300 ms at p95
(tts_test.py). The audio arrives faster than it plays, so that quiet adds
straight to what the caller waits. This step sits between the voice service and
the output, holds back the quiet at the start of each reply, and lets audio
through from just before the first word.

It only touches the start of a reply. Pauses between sentences are part of
natural speech and are left alone.

Measured with tts_test.py (2026-12-21, helena, 15 replies per row), first word
heard, p50 / p95:
  whole reply at once     409 / 609 ms  ->  364 / 580 ms
  rest of reply 1.5 s on  499 / 592 ms  ->  362 / 566 ms
The first *byte* gets ~30 ms later (quiet is held back until a word arrives),
which is why first byte is the wrong thing to optimise. The p95 barely moves:
there, the word's audio itself arrives late, and trimming can't fix that.
"""

import numpy as np
from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# A 10 ms block louder than this counts as the first word. Helena's loudest
# moments are around -12 dB, and syllables sit within ~25 dB of that, so -37.
# It's a fixed number because the voice is fixed; it's the same "first word"
# rule tts_test.py measures with.
#   Higher: trims more, but can cut into a soft first sound.
#   Lower:  breaths and hiss count as the first word, so less is trimmed.
TRIM_DB = -37.0

# Audio kept from just before the first word. Soft sounds like "s", "f" and "h"
# (the "S" in "Sure") start below the threshold and swell over tens of ms.
#   Higher: safer for soft starts, but every reply keeps that much quiet.
#   Lower:  faster, but risks a clipped first sound.
# Checked by ear on a trimmed "Sure." (2026-12-21): the "S" starts clean.
KEEP_BEFORE_SECS = 0.05

# Never trim more than this from one reply. Longer than any quiet we measured
# for helena (p95 ~300 ms), so it only matters if something's off, like a
# whispered start, and it can never swallow a reply.
MAX_TRIM_SECS = 0.5

BLOCK_SECS = 0.01  # judged in 10 ms blocks


class QuietTrimmer(FrameProcessor):
    """Drops the quiet at the start of each reply from the voice service."""

    def __init__(self, trim_db: float = TRIM_DB, keep_before_secs: float = KEEP_BEFORE_SECS,
                 max_trim_secs: float = MAX_TRIM_SECS, **kwargs):
        super().__init__(**kwargs)
        self._trim_db = trim_db
        self._keep_before_secs = keep_before_secs
        self._max_trim_secs = max_trim_secs
        self._context_id = None  # which reply we're in; each reply has its own
        self._trimming = False
        self._held = b""         # quiet kept back, at most KEEP_BEFORE_SECS of it
        self._dropped = 0        # samples dropped from the current reply
        self.trimmed_secs = 0.0  # how much the last reply lost, for tests and logs

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._context_id, self._trimming, self._held = None, False, b""
        elif isinstance(frame, TTSAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            if frame.context_id != self._context_id:  # a new reply starts
                self._context_id, self._trimming = frame.context_id, True
                self._held, self._dropped, self.trimmed_secs = b"", 0, 0.0
            if self._trimming:
                frame = self._trim(frame)
                if frame is None:  # still quiet: hold it back
                    return
        await self.push_frame(frame, direction)

    def _trim(self, frame: TTSAudioRawFrame) -> TTSAudioRawFrame | None:
        rate, channels = frame.sample_rate, frame.num_channels
        audio = self._held + frame.audio
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32)
        block = int(rate * BLOCK_SECS) * channels
        keep = int(rate * self._keep_before_secs) * channels
        cap = int(rate * self._max_trim_secs) * channels

        for i in range(0, len(samples) - block + 1, block):
            rms = np.sqrt(np.mean(samples[i:i + block] ** 2))
            if 20 * np.log10(rms / 32768 + 1e-12) > self._trim_db:
                # The first word: let audio through from just before it.
                drop = min(max(0, i - keep), cap - self._dropped)
                return self._release(frame, audio, drop)

        # All quiet so far: hold back the last bit, drop the rest, up to the cap.
        drop = min(max(0, len(samples) - keep), cap - self._dropped)
        if self._dropped + drop >= cap:
            return self._release(frame, audio, drop)  # trimmed enough: give up
        self._dropped += drop
        self._held = audio[drop * 2:]
        return None

    def _release(self, frame: TTSAudioRawFrame, audio: bytes, drop: int) -> TTSAudioRawFrame:
        """Send the audio from `drop` samples in, and stop trimming this reply."""
        self._dropped += drop
        self.trimmed_secs = self._dropped / (frame.sample_rate * frame.num_channels)
        self._trimming, self._held = False, b""
        frame.audio = audio[drop * 2:]
        frame.num_frames = len(frame.audio) // (frame.num_channels * 2)  # not updated by itself
        return frame
