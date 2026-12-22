"""Flux on its own: at each turn-over threshold, how often does it cut a caller
off, and how long does it make them wait?

Plays each downloaded clip (clips/samples/) through Flux alone, with no LLM or
voice, at live speed, once per threshold, and records every turn over:
  cut off     Flux split one caller turn into two or more: it decided they had
              finished, then they carried on
  turn over   when Flux decided the caller had finished, in ms from their last
              sound (on clips it didn't split)

Drafts are off. They don't decide when the turn ends, and at 0.5 (Flux's lowest
turn-over setting) there's no room for a draft threshold below it.

    uv run python flux_sweep.py --thresholds 0.5 0.7
    uv run python flux_sweep.py --thresholds 0.5 0.7 --sets us

Sends the clips to Deepgram.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.workers.runner import WorkerRunner

from listen import CHUNK, RATE, last_sound, load
from transcribe import EOT_TIMEOUT_MS, EXTRA_QUIET_SECS

SAMPLES = Path(__file__).parent.parent / "clips" / "samples"
SETS = ["us", "india", "hesitation", "hinglish"]
AT_ONCE = 5  # clips played at the same time, each on its own Flux connection
OUT = Path(__file__).parent / "out" / "flux_sweep"


async def play(path: Path, key: str, threshold: float) -> dict:
    """One clip through Flux at one threshold. Returns each turn over (ms from the
    caller's last sound) with what Flux heard."""
    audio = np.concatenate([load(str(path)), np.zeros(int(EXTRA_QUIET_SECS * RATE), np.int16)])
    finished = last_sound(audio)
    stt = DeepgramFluxSTTService(
        api_key=key,
        enable_eager_end_of_turn=False,
        mip_opt_out=True,
        settings=DeepgramFluxSTTService.Settings(
            model="flux-general-en", eot_threshold=threshold, eot_timeout_ms=EOT_TIMEOUT_MS),
    )
    worker = PipelineWorker(Pipeline([stt]), params=PipelineParams(audio_in_sample_rate=RATE),
                            enable_rtvi=False, idle_timeout_secs=None)
    connected, failed, started, turns = asyncio.Event(), [], [0.0], []

    async def turn_over(_service, transcript, *_):
        if transcript.strip():
            turns.append({"ms": round((time.monotonic() - started[0] - finished) * 1000), "heard": transcript})

    stt.add_event_handler("on_connected", lambda *_: connected.set())
    stt.add_event_handler("on_connection_error", lambda *_: (failed.append(1), connected.set()))
    stt.add_event_handler("on_end_of_turn", turn_over)

    async def feed():
        try:
            await asyncio.wait_for(connected.wait(), timeout=15)
        except TimeoutError:
            failed.append(1)
        if failed:
            await worker.cancel()
            return
        started[0] = time.monotonic()
        for i, start in enumerate(range(0, len(audio) - CHUNK + 1, CHUNK)):
            chunk = audio[start:start + CHUNK].tobytes()
            await worker.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=RATE, num_channels=1))
            await asyncio.sleep(max(0, started[0] + (i + 1) * CHUNK / RATE - time.monotonic()))
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), feed())
    return {"failed": bool(failed), "turns": turns}


def summarise(results: list[dict], thresholds: list[float]):
    print(f"\n{'set':11} {'threshold':>9} {'clips':>6} {'cut off':>8} {'turn over p50/p95':>18}   no turn over")
    for name in dict.fromkeys(r["set"] for r in results):
        for t in thresholds:
            rows = [r for r in results if r["set"] == name and r["threshold"] == t and not r["failed"]]
            split = [r for r in rows if len(r["turns"]) > 1]
            whole = [r["turns"][0]["ms"] for r in rows if len(r["turns"]) == 1]
            p = (lambda q: f"{np.percentile(whole, q):5.0f}") if whole else (lambda q: "    -")
            print(f"{name:11} {t:9.2f} {len(rows):6} {len(split):5} of {len(rows):<2} {p(50)} / {p(95)} ms"
                  f"   {sum(not r['turns'] for r in rows)}")
    print("\nTurn over: ms from the caller's last sound, on clips Flux didn't split.")
    print("Cut off: Flux split one caller turn into two or more.")


async def main():
    args = argparse.ArgumentParser(description="Flux alone at several turn-over thresholds")
    args.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.7])
    args.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    args = args.parse_args()
    load_dotenv(Path(__file__).parent / ".env")
    key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not key:
        sys.exit("No Deepgram key in .env")

    jobs = [(name, path, t) for t in args.thresholds for name in args.sets
            for path in sorted((SAMPLES / name).glob("*.wav"))]
    print(f"{len(jobs)} plays: {len(jobs) // len(args.thresholds)} clips x {len(args.thresholds)} thresholds, "
          f"{AT_ONCE} at a time, at live speed")
    gate, results, done = asyncio.Semaphore(AT_ONCE), [], [0]

    async def one(name, path, t):
        async with gate:
            result = await play(path, key, t)
        results.append({"set": name, "clip": path.stem, "threshold": t, **result})
        done[0] += 1
        if done[0] % 10 == 0 or done[0] == len(jobs):
            print(f"  {done[0]} of {len(jobs)} done", flush=True)

    await asyncio.gather(*(one(*job) for job in jobs))
    results.sort(key=lambda r: (SETS.index(r["set"]), r["clip"], r["threshold"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"flux_sweep_{time.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    summarise(results, args.thresholds)
    print(f"\nEvery turn over is in {path}")


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    asyncio.run(main())
