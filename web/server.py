"""The page with all three agents on it, and the two things it needs a server for:
  - a pass into a LiveKit room (signed with the LiveKit secret, so never in the page);
  - the history: every reply's times, added to one file that is never cleared,
    so they survive restarts, deploys and a change of browser. Times and names of
    models only, no words. Anyone with the link can read and add to it, so rows
    are checked and the file is capped.

    livekit-agent/.venv/bin/python web/server.py      # http://127.0.0.1:7870

Each pass opens one new, randomly named room for 10 minutes and lets the caller
publish their microphone only. The worker enforces the real limits (3 minutes a
call, 2 calls at once). Pipecat and speech-to-speech calls don't come through
here: Caddy sends /pipecat and /s2s straight to those agents.
"""

import ast
import json
import os
import secrets
from datetime import timedelta
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / "pipecat-agent" / ".env")
def read(file: str, name: str):
    """One plain value from a Pipecat file, read as text (Pipecat isn't installed here)."""
    for node in ast.parse((HERE.parent / "pipecat-agent" / file).read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return ast.literal_eval(node.value)
    raise RuntimeError(f"{file} no longer sets {name}")


EARLY = read("transcribe.py", "EAGER_EOT_THRESHOLD")  # saved with each reply, so results at different settings don't mix
USES = {"airline": {"name": "Demo Air booking line", "you": "You’re a passenger. Ask about your flight, or book a seat"},
        **{key: {"name": u["name"], "you": u["you"]} for key, u in read("usecases.py", "USE_CASES").items()}}
LLMS = ("haiku", "qwen", "flash-lite", "flash-3.8")  # as PAGE_LLMS in the two agents
DETECTORS = ("livekit", "flux")  # who ends turns on the LiveKit agent, as in worker.py; the first is the default
WHY = ("talking", "quiet")  # why a reply couldn't be timed; such a row has no total
HISTORY = HERE.parent / "results" / "replies.jsonl"  # outside the folders a deploy replaces
MAX_ROWS = 50_000
MAX_BYTES = 30_000_000
history: dict[str, dict] = {}  # reply id -> its row; a later line for an id replaces the earlier one
if HISTORY.exists():
    for line in HISTORY.read_text().splitlines():
        try:
            saved = json.loads(line)
            history[saved["id"]] = saved
        except (ValueError, KeyError):
            pass  # a line cut short by a crash


def clean(row) -> dict | None:
    """The row with only the fields we keep, or None if it isn't a real one."""
    number = lambda v, top: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= top
    try:
        ok = (all(isinstance(row[k], str) and 0 < len(row[k]) <= 40 for k in ("id", "call"))
              and ((row["agent"] in ("pipecat", "livekit") and row["llm"] in LLMS)
                   or (row["agent"] == "s2s" and row["llm"] == "gemini-live"))
              and number(row["time"], 1e13) and (row["why"] in WHY if "why" in row else number(row["total"], 60_000)))
    except (KeyError, TypeError):
        return None
    if not ok:
        return None
    steps = {k: round(row[k]) for k in ("turn", "llm_ms", "voice") if number(row.get(k), 60_000)}
    if isinstance(row.get("cut"), bool):  # a possible cut-off; missing on rows from before it was counted
        steps["cut"] = row["cut"]
    steps["use"] = row["use"] if row.get("use") in USES else "airline"
    if number(row.get("early"), 1):
        steps["early"] = row["early"]
    if row["agent"] == "livekit":  # rows from before the choice existed were all Flux
        steps["detector"] = row["detector"] if row.get("detector") in DETECTORS else "flux"
    return {**{k: row[k] for k in ("id", "call", "agent", "llm")},
            "time": round(row["time"]),
            **({"why": row["why"]} if "why" in row else {"total": round(row["total"])}), **steps}


async def settings(_request):
    return web.json_response({"early": EARLY, "uses": USES}, headers={"Cache-Control": "no-store"})


async def server_test(_request):
    """One finished run of the 20 US clips, made by tests/fixed_results.py. Live calls never change it."""
    return web.FileResponse(HERE / "server_test.json", headers={"Cache-Control": "no-cache"})


async def read_history(_request):
    return web.json_response(sorted(history.values(), key=lambda r: r["time"]), headers={"Cache-Control": "no-store"})


async def add_history(request):
    try:
        rows = await request.json()
    except ValueError:
        rows = None
    rows = [clean(r) for r in rows] if isinstance(rows, list) and 0 < len(rows) <= 200 else [None]
    if None in rows:
        raise web.HTTPBadRequest()
    HISTORY.parent.mkdir(exist_ok=True)
    if len(history) + len(rows) > MAX_ROWS or (HISTORY.exists() and HISTORY.stat().st_size > MAX_BYTES):
        raise web.HTTPInsufficientStorage()
    with HISTORY.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
        f.flush()
        os.fsync(f.fileno())
    history.update({r["id"]: r for r in rows})
    return web.json_response({"saved": len(rows)})


async def page(_request):
    return web.FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


async def livekit_pass(request):
    # The worker reads the choices from the room's name.
    llm, detector = request.query.get("llm"), request.query.get("detector", "flux")  # a page opened before the choice existed
    use = request.query.get("use")
    use = use if use in USES else "airline"
    room = f"demo_{llm if llm in LLMS else LLMS[0]}_{detector if detector in DETECTORS else DETECTORS[0]}_{use}_{secrets.token_hex(8)}"
    token = (api.AccessToken(os.environ["LIVEKIT_API_KEY"].strip(), os.environ["LIVEKIT_API_SECRET"].strip())
             .with_identity(f"caller-{secrets.token_hex(4)}").with_ttl(timedelta(minutes=10))
             .with_grants(api.VideoGrants(room_join=True, room=room, can_publish_data=False,
                                          can_publish_sources=["microphone"])))
    return web.json_response({"url": os.environ["LIVEKIT_URL"].strip(), "token": token.to_jwt()})


app = web.Application()
app.router.add_get("/", page)
app.router.add_post("/livekit-pass", livekit_pass)
app.router.add_get("/settings", settings)
app.router.add_get("/server-test", server_test)
app.router.add_get("/replies", read_history)
app.router.add_post("/replies", add_history)

if __name__ == "__main__":
    web.run_app(app, host="127.0.0.1", port=7870, access_log=None)
