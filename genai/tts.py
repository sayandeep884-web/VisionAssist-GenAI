import pyttsx3
import time


def speak(text):
    print("\nTTS Benchmark")
    print("-----------------------")
    print("Speaking:")
    print(text)

    start = time.perf_counter()

    # Create a fresh TTS engine for every speech
    engine = pyttsx3.init()

    engine.setProperty("rate", 200)
    engine.setProperty("volume", 1.0)

    voices = engine.getProperty("voices")

    for voice in voices:
        voice_name = voice.name.lower()

        if (
            "english" in voice_name
            or "david" in voice_name
            or "zira" in voice_name
        ):
            engine.setProperty("voice", voice.id)
            print("Selected voice:", voice.name)
            break

    try:
        engine.say(text)
        engine.runAndWait()

    finally:
        engine.stop()
        del engine

    speech_time = time.perf_counter() - start

    print(f"Speech      : {speech_time:.3f} s")
    print(f"TTS Total   : {speech_time:.3f} s")

    return speech_time