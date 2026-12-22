# Voice agent on Pipecat and LiveKit

The same voice agent built twice, once on Pipecat and once on LiveKit, plus a
speech-to-speech version, to compare how long a caller waits for a reply.

    caller -> speech to text and turn detection -> LLM -> text to speech -> caller

## Result

Wait from the caller's last word to the agent's first word, on a US server with the same 20 US-accent clips, one run each (22 Dec 2026):

| Setup | Median | Slowest 5% | Callers cut off |
|---|---|---|---|
| Speech-to-speech, Gemini 3.8 Live | 1,190 ms | 1,418 ms | 0 of 20 |
| LiveKit, own turn detector, Haiku 5.5 | 1,227 ms | 1,740 ms | 1 of 20 |
| Pipecat, Flux, Qwen 3.8 27B on Groq | 1,281 ms | 1,792 ms | 0 of 20 |
| Pipecat, Flux, Gemini 3.5 Flash-Lite | 1,368 ms | 1,841 ms | 0 of 20 |
| Pipecat, Flux, Haiku 5.5 | 1,400 ms | 1,708 ms | 0 of 20 |
| LiveKit, Flux, Haiku 5.5 | 1,409 ms | 1,819 ms | 0 of 20 |
| Pipecat, Flux, Gemini 3.8 Flash | 2,142 ms | 3,600 ms | 0 of 20 |

Most of the wait is turn detection. With 20 clips per setup, gaps under about
100 ms could be chance. The test used the flight-booking prompt.

Times per step, every setting with its reason, and how it was measured: [RESULTS.md](RESULTS.md).

## Where to look

| File | What it holds |
|---|---|
| `pipecat-agent/agent.py` | The Pipecat agent |
| `livekit-agent/agent.py` | The LiveKit agent |
| `livekit-agent/same_as_pipecat.py` | Reads the shared settings from the Pipecat files, so the two can't drift apart |
| `s2s-agent/s2s_agent.py` | The speech-to-speech agent |
| `pipecat-agent/transcribe.py` | Turn-detection settings: early start 0.3, turn over 0.7, timeout 5 s |
| `pipecat-agent/trimmer.py` | Cuts the quiet before the first word |
| `pipecat-agent/usecases.py` | Property-damage calls: new damage, first contact, contractor dispatch |
| `web/` | The demo page: switch agent, LLM, detector and use case, with times per reply |
| `tests/us_run.py`, `tests/words_clock.py` | The server test and the clock it uses |
| `tests/out/us_server/fixed_run_*` | Raw output of the run in the table above |

Each setting has a comment beside it: what it does, what raising or lowering it
costs, and why it has this value.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. Copy `.env.example` to
`pipecat-agent/.env` and fill in your own keys; every agent reads that file.

Pipecat, then open http://localhost:7860/client:

    cd pipecat-agent && uv sync --python 3.12
    uv run python bot.py -t webrtc

LiveKit, which also needs LiveKit Cloud keys. Run each in its own terminal, then
open http://localhost:7870 and pick LiveKit:

    cd livekit-agent && uv sync --python 3.12 && uv run python worker.py dev
    livekit-agent/.venv/bin/python web/server.py

On the server, Caddy puts all three agents behind that one page (`deploy/`).

The test clips aren't included. This fetches the 20 US ones (Mozilla Common Voice, CC0):

    cd pipecat-agent && uv run python get_samples.py --sets us --per-set 20

Recordings of my own voice, used by some early tests such as `call_test.py`, are
left out, so those tests need your own clips (`record_clips.py`).

## Known limits

- The clips are read-aloud sentences played on the server. Real calls have more
  pauses, and add the trip to the caller's ear.
- All three agents stop talking when the caller says "uh-huh". They should carry on.
- Bookings and claims are only spoken: no tools or real systems are connected.
- Earlier tests (`call_test.py`, `variations.py`) start the clock at the caller's
  last sound, which can be a noise after the last word, so their waits read too low.
