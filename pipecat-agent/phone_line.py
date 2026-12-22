"""A stand-in phone line, for testing the agent with recordings instead of a person.

The agent can't tell it from a real line:

  in   the caller's recording is played in at live speed, 20 ms at a time, and
       silence the rest of the time, as on a real line (Flux needs that
       silence to hear that a turn is over)
  out  the agent's audio is played out at the speed it would sound, like a
       sound card: a chunk starts when it arrives or when the one before it
       finishes, whichever is later

Both sides are kept on one clock, so the line can be saved as a two-channel
call recording (caller left, agent right). The wait is then measured from that
recording, from the caller's last sound to the agent's first word, which is the
wait the caller would hear.

Optional background noise plays on the line all the time, between the caller's
sentences too, as it would on a real line. That matters: the quiet after the
caller stops is exactly where Flux decides whether they've finished.

What it leaves out: the trip from the server to a real caller's ear (phone
network or WebRTC, plus the caller's jitter buffer), typically 50-200 ms more.
"""

import asyncio
import time
from collections import deque

import numpy as np
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
)
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

CHUNK_SECS = 0.02  # the caller's audio goes in 20 ms at a time, like a live call
HEARD_DB = -45.0   # agent audio louder than this counts as speaking, for wait_for_reply()


class _LineIn(BaseInputTransport):
    def __init__(self, line: "PhoneLine", params: TransportParams):
        super().__init__(params)
        self._phone = line
        self._caller_task = None

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        if not self._caller_task:
            self._caller_task = self.create_task(self._phone._send_caller_audio(self))

    async def stop(self, frame):
        await self._stop_sending()
        await super().stop(frame)

    async def cancel(self, frame):
        await self._stop_sending()
        await super().cancel(frame)

    async def _stop_sending(self):
        if self._caller_task:
            await self.cancel_task(self._caller_task)
            self._caller_task = None


class _LineOut(BaseOutputTransport):
    def __init__(self, line: "PhoneLine", params: TransportParams):
        super().__init__(params)
        self._phone = line
        self._plays_until = 0.0  # when the audio already sent finishes playing

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if isinstance(frame, OutputAudioRawFrame):
            now = time.monotonic()
            starts = max(now, self._plays_until)
            await asyncio.sleep(starts - now)  # wait for the chunk before to finish
            self._plays_until = starts + len(frame.audio) / 2 / frame.sample_rate
            self._phone._heard(starts, frame.audio)
        elif isinstance(frame, BotStartedSpeakingFrame):
            # Pipecat sends this just before a reply's first audio: the reply
            # starts playing when the audio already queued has finished.
            self._phone.reply_starts.append(max(time.monotonic(), self._plays_until) - self._phone.t0)
        return True


class PhoneLine(BaseTransport):
    def __init__(self, caller_rate: int, agent_rate: int, noise: np.ndarray | None = None):
        """noise: background sound at the caller's rate, already at the level wanted,
        looped for the whole call."""
        super().__init__()
        self._noise = None if noise is None else noise.astype(np.float32)
        self._noise_at = 0
        params = TransportParams(
            audio_in_enabled=True, audio_in_sample_rate=caller_rate,
            audio_out_enabled=True, audio_out_sample_rate=agent_rate,
        )
        self.caller_rate, self.agent_rate = caller_rate, agent_rate
        self.t0 = time.monotonic()
        self.caller: list[tuple[float, np.ndarray]] = []  # (seconds into the call, audio)
        self.agent: list[tuple[float, np.ndarray]] = []
        self.agent_last_spoke = -1.0
        self.reply_starts: list[float] = []  # when each of the agent's replies starts playing
        self._to_send = deque()  # (chunk, future set when it starts, future set when it ends)
        self._in = _LineIn(self, params)
        self._out = _LineOut(self, params)

    def input(self) -> _LineIn:
        return self._in

    def output(self) -> _LineOut:
        return self._out

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def say(self, audio: np.ndarray) -> float:
        """Play the caller's audio into the line at live speed. Returns when it started."""
        step = int(self.caller_rate * CHUNK_SECS)
        chunks = [audio[at:at + step] for at in range(0, len(audio) - step + 1, step)]
        loop = asyncio.get_running_loop()
        started, finished = loop.create_future(), loop.create_future()
        for i, chunk in enumerate(chunks):
            self._to_send.append((chunk, started if i == 0 else None,
                                  finished if i == len(chunks) - 1 else None))
        await finished
        return started.result()

    async def _send_caller_audio(self, line_in: _LineIn):
        """Every 20 ms, send the caller's next chunk, or silence if they aren't talking."""
        step = int(self.caller_rate * CHUNK_SECS)
        silence = np.zeros(step, dtype=np.int16)
        start, sent = time.monotonic(), 0
        while True:
            chunk, on_start, on_end = self._to_send.popleft() if self._to_send else (silence, None, None)
            if self._noise is not None:
                index = (self._noise_at + np.arange(len(chunk))) % len(self._noise)
                self._noise_at = (self._noise_at + len(chunk)) % len(self._noise)
                chunk = np.clip(chunk + self._noise[index], -32768, 32767).astype(np.int16)
            at = time.monotonic() - self.t0
            self.caller.append((at, chunk))
            await line_in.push_audio_frame(
                InputAudioRawFrame(audio=chunk.tobytes(), sample_rate=self.caller_rate, num_channels=1))
            if on_start:
                on_start.set_result(at)
            if on_end:
                on_end.set_result(at)
            sent += 1
            await asyncio.sleep(max(0.0, start + sent * CHUNK_SECS - time.monotonic()))

    async def wait_for_reply(self, after: float, quiet_secs: float = 1.5, timeout: float = 15.0) -> bool:
        """Wait until the agent has spoken since `after`, then gone quiet for `quiet_secs`."""
        give_up = self.now() + timeout
        while self.now() < give_up:
            if self.agent_last_spoke > after and self.now() - self.agent_last_spoke > quiet_secs:
                return True
            await asyncio.sleep(0.05)
        return False

    def recording(self) -> np.ndarray:
        """The call so far as (samples, 2) int16 at the agent's rate: caller left, agent right."""
        rate = self.agent_rate
        ends = [t + len(a) / self.caller_rate for t, a in self.caller] + \
               [t + len(a) / rate for t, a in self.agent]
        out = np.zeros((int(max(ends, default=0) * rate) + 1, 2), dtype=np.int16)
        for t, a in self.caller:  # resample the caller up to the agent's rate
            n = int(round(len(a) * rate / self.caller_rate))
            up = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.int16)
            at = int(t * rate)
            out[at:at + n, 0] = up[: len(out) - at]
        for t, a in self.agent:
            at = int(t * rate)
            out[at:at + len(a), 1] = a[: len(out) - at]
        return out

    def _heard(self, starts: float, audio: bytes):
        samples = np.frombuffer(audio, dtype=np.int16)
        at = starts - self.t0
        self.agent.append((at, samples))
        rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2)) if len(samples) else 0.0
        if 20 * np.log10(rms / 32768 + 1e-12) > HEARD_DB:
            self.agent_last_spoke = at + len(samples) / self.agent_rate
