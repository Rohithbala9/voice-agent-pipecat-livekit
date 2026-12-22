"""Settings both agents share, read straight from the Pipecat files.

Each value was chosen and measured once, in pipecat-agent/ (see the file named
next to it, where the reasons are written down). The LiveKit agent reads the
same values from those files instead of keeping its own copies, so the two
agents can't drift apart, and any difference measured between them comes from
the platform, not from a changed setting.

The files are read as text, not imported: they import Pipecat, which isn't
installed here.
"""

import ast
from pathlib import Path

PIPECAT = Path(__file__).parent.parent / "pipecat-agent"


def _read(file: str, *names: str) -> list:
    """The values of top-level `NAME = <literal>` lines in a Pipecat file."""
    found = {}
    for node in ast.parse((PIPECAT / file).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    if missing := [n for n in names if n not in found]:
        raise RuntimeError(f"{file} no longer sets {', '.join(missing)}")
    return [found[n] for n in names]


# Flux: draft at 0.3, turn over at 0.7, give up after 5 s of uncertain silence.
EAGER_EOT_THRESHOLD, EOT_THRESHOLD, EOT_TIMEOUT_MS = _read(
    "transcribe.py", "EAGER_EOT_THRESHOLD", "EOT_THRESHOLD", "EOT_TIMEOUT_MS")
# The caller's audio: 16 kHz, sent 20 ms at a time.
CALLER_RATE, CALLER_CHUNK = _read("listen.py", "RATE", "CHUNK")
# The LLM's instructions and reply cap.
SYSTEM, MAX_TOKENS, GEMINI, GEMINI_LOCATION = _read("llm_test.py", "SYSTEM", "MAX_TOKENS", "GEMINI", "GEMINI_LOCATION")
# The voice: Deepgram Aura-2 helena at 24 kHz.
VOICE, VOICE_RATE = _read("tts_test.py", "VOICE", "RATE")
# Trimming the quiet before each reply's first word.
TRIM_DB, KEEP_BEFORE_SECS, MAX_TRIM_SECS, BLOCK_SECS = _read(
    "trimmer.py", "TRIM_DB", "KEEP_BEFORE_SECS", "MAX_TRIM_SECS", "BLOCK_SECS")
# What the agent says when the call connects.
GREETING, AIRLINE = _read("agent.py", "GREETING", "AIRLINE")
# The other kinds of call: what the agent says first, and the LLM's instructions.
SHARED, USE_CASES = _read("usecases.py", "SHARED", "USE_CASES")


def instructions(use: str = AIRLINE) -> tuple[str, str]:
    """The same as instructions() in pipecat-agent/agent.py."""
    if use == AIRLINE:
        return GREETING, SYSTEM
    return USE_CASES[use]["greeting"], SHARED + USE_CASES[use]["prompt"]
