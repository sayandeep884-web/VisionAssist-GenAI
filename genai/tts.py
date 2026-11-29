import sys
import time
import json
import math
import subprocess

TTS_RATE = 220
TTS_VOLUME = 1.0
TTS_TIMEOUT_SECONDS = 20


class TTSError(RuntimeError):
    pass


_CHILD_CODE = r"""
import sys
import time
import json
import pyttsx3

text = sys.argv[1]
rate = int(sys.argv[2])
volume = float(sys.argv[3])

start = time.perf_counter()

engine = pyttsx3.init()

engine.setProperty("rate", rate)
engine.setProperty("volume", volume)

voice_name = "Default voice"

for voice in engine.getProperty("voices"):

    name = voice.name.lower()

    if (
        "english" in name
        or "david" in name
        or "zira" in name
    ):

        engine.setProperty("voice", voice.id)
        voice_name = voice.name
        break

events = {
    "started": None,
    "finished": None,
    "completed": False,
    "error": None
}


def on_started(name):

    events["started"] = time.perf_counter()


def on_finished(name, completed):

    events["finished"] = time.perf_counter()
    events["completed"] = bool(completed)


def on_error(name, exception):

    events["error"] = str(exception)


tokens = [
    engine.connect("started-utterance", on_started),
    engine.connect("finished-utterance", on_finished),
    engine.connect("error", on_error)
]

try:

    engine.say(text, "visionassist_warning")
    engine.runAndWait()

finally:

    for token in tokens:
        engine.disconnect(token)

    engine.stop()

result = {
    "completed": events["completed"],
    "error": events["error"],
    "voice": voice_name,
    "total_s": time.perf_counter() - start,
    "start_event_s": (
        events["started"] - start
        if events["started"] is not None
        else None
    )
}

print(json.dumps(result))
"""


def speak(text):

    if not isinstance(text, str) or not text.strip():

        raise TTSError("Invalid or empty speech text")

    print("\nTTS Benchmark")
    print("-----------------------")
    print("Speaking:")
    print(text)

    start = time.perf_counter()

    try:

        process = subprocess.run(
            [
                sys.executable,
                "-c",
                _CHILD_CODE,
                text,
                str(TTS_RATE),
                str(TTS_VOLUME)
            ],
            capture_output=True,
            text=True,
            timeout=TTS_TIMEOUT_SECONDS
        )

        if process.returncode != 0:

            raise TTSError(
                "Speech subprocess failed: "
                + process.stderr.strip()
            )

        lines = process.stdout.strip().splitlines()

        if not lines:

            raise TTSError(
                "Missing speech completion result"
            )

        result = json.loads(lines[-1])

        if not isinstance(result, dict):

            raise TTSError(
                "Invalid speech result"
            )

        if (
            result.get("completed") is not True
            or result.get("error")
        ):

            raise TTSError(
                "Speech completion not confirmed: "
                + str(result.get("error"))
            )

        duration = result.get("total_s")
        onset = result.get("start_event_s")

        if (
            not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):

            raise TTSError(
                "Invalid speech duration"
            )

        if (
            not isinstance(onset, (int, float))
            or not math.isfinite(onset)
            or not 0 <= onset <= duration
        ):

            raise TTSError(
                "Invalid utterance start event"
            )

    except subprocess.TimeoutExpired as error:

        print("[TTS ERROR] Speech request timed out.")

        raise TTSError(
            "Speech request timed out"
        ) from error

    except Exception as error:

        print("[TTS ERROR]", error)

        if isinstance(error, TTSError):
            raise

        raise TTSError(
            "Speech execution failed"
        ) from error

    speech_time = time.perf_counter() - start

    print(
        "Selected voice:",
        result.get("voice", "Unknown")
    )

    print("Speech rate:", TTS_RATE)
    print("Speech completed: YES")

    print(
        f"Utterance start event: "
        f"{onset:.3f} s (child process)"
    )

    print(
        f"Speech      : "
        f"{duration:.3f} s"
    )

    print(
        f"TTS Total   : "
        f"{speech_time:.3f} s"
    )

    return speech_time
