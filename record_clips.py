"""Record your own test clips, one line at a time.

    python3 record_clips.py

For each line: press Enter, say it, wait a second, press Enter again.
Clips are saved to clips/ as 16 kHz mono WAV files, which is what listen.py expects.
"""

import re
import subprocess
import sys
import wave
from pathlib import Path

MIC = ":0"  # MacBook Air Microphone (ffmpeg -f avfoundation -list_devices true -i "")
CLIPS = Path(__file__).parent / "clips"
TRIM_START, TRIM_END = 0.15, 0.35  # seconds cut off each end, to drop the Enter key clicks
TOO_QUIET_DB = -45  # loudest moment quieter than this means the mic didn't hear you

LINES = [
    ("me_flight", "I'd like to book a flight to...", "(stop and think for a moment)", "...Mumbai."),
    ("me_yes", "Yes, that's right.", "", ""),
    ("me_phone", "My number is nine eight four...", "(short pause)", "...five five two... one zero seven."),
    ("me_question", "What time does the flight leave?", "", ""),
    ("me_booking", "Sure, it's...", "(look for it: about two seconds)", "...four five two."),
]


def record(path: Path) -> None:
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
         "-i", MIC, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(path)],
        stdin=subprocess.PIPE,
    )
    input("  ● Recording. Say it, wait a second, then press Enter to stop.")
    ffmpeg.communicate(b"q", timeout=10)


def trim(path: Path) -> float:
    with wave.open(str(path)) as f:
        params, rate = f.getparams(), f.getframerate()
        audio = f.readframes(f.getnframes())
    width = params.sampwidth
    audio = audio[int(TRIM_START * rate) * width : len(audio) - int(TRIM_END * rate) * width]
    with wave.open(str(path), "wb") as f:
        f.setparams(params)
        f.writeframes(audio)
    return len(audio) / width / rate


def loudest_db(path: Path) -> float:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    found = re.search(r"max_volume: (-?[\d.]+) dB", out)
    return float(found.group(1)) if found else -99.0


def main() -> None:
    CLIPS.mkdir(exist_ok=True)
    print("Speak naturally, as you would on a phone call.")
    print("The first time, macOS may ask to allow the microphone: allow it.\n")

    for number, (name, say, pause, rest) in enumerate(LINES, 1):
        path = CLIPS / f"{name}.wav"
        print(f"[{number}/{len(LINES)}] {path.name}")
        print(f'  Say:  "{say}"  {pause}  {rest}'.rstrip())
        while True:
            if input("  Press Enter to start (s to skip): ").strip().lower() == "s":
                break
            record(path)
            seconds, db = trim(path), loudest_db(path)
            if db < TOO_QUIET_DB:
                print(f"  ✗ I could barely hear you ({db:.0f} dB). Is the microphone allowed?")
            elif seconds < 0.5:
                print("  ✗ That was too short.")
            else:
                print(f"  ✓ Saved: {seconds:.1f} s, loudest {db:.0f} dB")
            if input("  Enter for the next line, r to redo: ").strip().lower() != "r":
                break
        print()

    print("Done. Your clips are in", CLIPS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
