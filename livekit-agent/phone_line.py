"""A stand-in phone line for the LiveKit agent: the LiveKit version of
pipecat-agent/phone_line.py, so both agents are tested on the same line.

LiveKit normally talks to callers through a LiveKit room (WebRTC). Here the
session gets this line's audio in and out instead (no room, no LiveKit server):
  in   the caller's recording is played in at live speed, 20 ms at a time, and
       silence the rest of the time, as on a real line (Flux needs that
       silence to hear that a turn is over)
  out  the agent's audio plays at the speed it would sound, like a sound card:
       a chunk starts when it arrives or when the one before it finishes,
       whichever is later. As in LiveKit's room output, audio can arrive faster
       than it plays; it's queued, and an interruption drops what hasn't played.

Both sides are kept on one clock, so the line can be saved as a two-channel
call recording (caller left, agent right) and the wait measured from it, from
the caller's last sound to the agent's first word.

Optional background noise plays on the line all the time, between the caller's
sentences too, as on a real line.

What it leaves out, on both platforms alike: the trip from the server to a real
caller's ear (phone network or WebRTC), typically 50-200 ms more.
"""

import asyncio
import functools
import time
from collections import deque

import numpy as np
from livekit import rtc
from livekit.agents.voice import io

CHUNK_SECS = 0.02  # the caller's audio goes in 20 ms at a time, like a live call
HEARD_DB = -45.0   # agent audio louder than this counts as speaking, for wait_for_reply()


class _LineIn(io.AudioInput):
    """What the agent hears. The line starts sending when the agent starts listening."""

    def __init__(self, line: "PhoneLine"):
        super().__init__(label="stand-in phone line")
        self._phone = line
        self._frames: asyncio.Queue[rtc.AudioFrame] = asyncio.Queue()
        self._sender: asyncio.Task | None = None

    async def __anext__(self) -> rtc.AudioFrame:
        if self._sender is None:
            self._sender = asyncio.create_task(self._phone._send_caller_audio(self._frames))
        return await self._frames.get()

    async def aclose(self):
        if self._sender:
            self._sender.cancel()


class _LineOut(io.AudioOutput):
    """What the caller hears: the agent's audio, played out in real time."""

    def __init__(self, line: "PhoneLine"):
        super().__init__(label="stand-in phone line", capabilities=io.AudioOutputCapabilities(pause=False),
                         sample_rate=line.agent_rate)
        self._phone = line
        self._plays_until = 0.0  # when the audio already sent finishes playing (call clock)
        self._segment_start = None  # when this reply started playing
        self._pushed = 0.0          # seconds of this reply sent so far
        self._interrupted = asyncio.Event()
        self._playout: asyncio.Task | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if self._playout and not self._playout.done():
            await self._playout  # the reply before is still being reported
        now = self._phone.now()
        starts = max(now, self._plays_until)
        if self._segment_start is None:  # a new reply: it starts when what's queued has played
            self._segment_start = starts
            self._phone.reply_starts.append(starts)
            asyncio.get_running_loop().call_later(
                starts - now, functools.partial(self.on_playback_started, created_at=time.time() + starts - now))
        samples = np.frombuffer(bytes(frame.data), dtype=np.int16)
        self._phone._heard(starts, samples)
        self._plays_until = starts + len(samples) / frame.sample_rate
        self._pushed += len(samples) / frame.sample_rate

    def flush(self) -> None:
        super().flush()
        if self._pushed:
            self._playout = asyncio.create_task(self._wait_for_playout())

    def clear_buffer(self) -> None:
        if self._pushed:
            self._interrupted.set()

    async def _wait_for_playout(self):
        """Report the reply finished when it has played, or when it's interrupted."""
        played_out = asyncio.create_task(asyncio.sleep(max(0.0, self._plays_until - self._phone.now())))
        interrupted = asyncio.create_task(self._interrupted.wait())
        await asyncio.wait([played_out, interrupted], return_when=asyncio.FIRST_COMPLETED)
        played_out.cancel(), interrupted.cancel()
        was_interrupted = self._interrupted.is_set()
        if was_interrupted:
            now = self._phone.now()
            self._phone._cut_off_agent(now)  # the caller never hears what was still queued
            self._plays_until = now
            position = min(max(0.0, now - self._segment_start), self._pushed)
        else:
            position = self._pushed
        self._interrupted.clear()
        self._segment_start, self._pushed = None, 0.0
        self.on_playback_finished(playback_position=position, interrupted=was_interrupted)


class PhoneLine:
    def __init__(self, caller_rate: int, agent_rate: int, noise: np.ndarray | None = None):
        """noise: background sound at the caller's rate, already at the level wanted,
        looped for the whole call."""
        self._noise = None if noise is None else noise.astype(np.float32)
        self._noise_at = 0
        self.caller_rate, self.agent_rate = caller_rate, agent_rate
        self.t0 = time.monotonic()
        self.wall0 = time.time()  # the same moment on the wall clock, for LiveKit's timestamps
        self.caller: list[tuple[float, np.ndarray]] = []  # (seconds into the call, audio)
        self.agent: list[tuple[float, np.ndarray]] = []
        self.agent_last_spoke = -1.0
        self.reply_starts: list[float] = []  # when each of the agent's replies starts playing
        self._to_send = deque()  # (chunk, future set when it starts, future set when it ends)
        self.input = _LineIn(self)
        self.output = _LineOut(self)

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

    async def _send_caller_audio(self, frames: asyncio.Queue):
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
            at = self.now()
            self.caller.append((at, chunk))
            frames.put_nowait(rtc.AudioFrame(chunk.tobytes(), self.caller_rate, 1, len(chunk)))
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

    def _heard(self, at: float, samples: np.ndarray):
        self.agent.append((at, samples))
        self._update_last_spoke(at, samples)

    def _update_last_spoke(self, at: float, samples: np.ndarray):
        rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2)) if len(samples) else 0.0
        if 20 * np.log10(rms / 32768 + 1e-12) > HEARD_DB:
            self.agent_last_spoke = max(self.agent_last_spoke, at + len(samples) / self.agent_rate)

    def _cut_off_agent(self, now: float):
        """An interruption: drop the agent's audio that hadn't played yet."""
        kept = []
        for at, samples in self.agent:
            if at >= now:
                continue
            played = int((now - at) * self.agent_rate)
            kept.append((at, samples[:played]))
        self.agent = kept
        self.agent_last_spoke = -1.0
        for at, samples in kept:
            self._update_last_spoke(at, samples)
