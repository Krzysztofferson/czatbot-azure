"""Usługa Azure AI Speech: rozpoznawanie mowy (STT) i synteza mowy (TTS).

Kod pochodzi z modułów 01 (TTS) i 02 (STT), zebrany w jednym pliku.
"""
import array
import io
import os
import threading
import wave
from xml.sax.saxutils import escape

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv

load_dotenv()

# Format, którego oczekuje rozpoznawanie mowy: 16 kHz, 16 bitów, 1 kanał (mono).
SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # bajty, czyli 16 bitów
CHANNELS = 1


def make_config() -> speechsdk.SpeechConfig:
    return speechsdk.SpeechConfig(
        subscription=os.environ["SPEECH_KEY"],
        endpoint=os.environ["SPEECH_ENDPOINT"],
    )


def read_wav(data: bytes) -> bytes:
    """Sprawdza nagłówek WAV i zwraca same próbki dźwięku (PCM)."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (
                SAMPLE_RATE, SAMPLE_WIDTH, CHANNELS
            ):
                raise ValueError(
                    f"Plik ma format {wav.getframerate()} Hz, {wav.getsampwidth() * 8} bit, "
                    f"{wav.getnchannels()} kanał(y). Potrzebny jest WAV 16 kHz, 16 bit, mono."
                )
            return wav.readframes(wav.getnframes())
    except (wave.Error, EOFError):  # EOFError: plik pusty lub za krótki
        raise ValueError("To nie jest poprawny plik WAV (PCM).")


def recognize(pcm: bytes) -> str:
    """Rozpoznaje polską mowę z próbek PCM (rozpoznawanie ciągłe, całe nagranie)."""
    speech_config = make_config()
    speech_config.speech_recognition_language = "pl-PL"

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=SAMPLE_RATE, bits_per_sample=SAMPLE_WIDTH * 8, channels=CHANNELS
    )
    stream = speechsdk.audio.PushAudioInputStream(stream_format=stream_format)
    audio_config = speechsdk.audio.AudioConfig(stream=stream)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    sentences = []
    errors = []
    done = threading.Event()

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            sentences.append(evt.result.text)

    def on_canceled(evt):
        if evt.cancellation_details.reason == speechsdk.CancellationReason.Error:
            errors.append(evt.cancellation_details.error_details)
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(lambda evt: done.set())

    recognizer.start_continuous_recognition()
    stream.write(pcm)
    stream.close()  # sygnał "koniec nagrania"
    done.wait(timeout=60)
    recognizer.stop_continuous_recognition()

    if errors:
        raise RuntimeError(errors[0])
    return " ".join(sentences)


def synthesize(text: str) -> bytes:
    """Zamienia tekst na mowę głosem z TTS_VOICE i zwraca plik WAV jako bajty (najgłośniej)."""
    voice = os.getenv("TTS_VOICE", "pl-PL-AgnieszkaNeural")
    synthesizer = speechsdk.SpeechSynthesizer(speech_config=make_config(), audio_config=None)
    # SSML pozwala podgłośnić głos; +100% to najwięcej, ile daje Azure.
    # escape() zamienia znaki <, > i & z odpowiedzi modelu, żeby nie psuły SSML.
    ssml = (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="pl-PL">'
        f'<voice name="{voice}"><prosody volume="+100%">{escape(text)}</prosody></voice>'
        "</speak>"
    )
    result = synthesizer.speak_ssml_async(ssml).get()
    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        raise RuntimeError(result.cancellation_details.error_details)
    return maximize_volume(result.audio_data)


def maximize_volume(wav_bytes: bytes) -> bytes:
    """Podgłaśnia WAV tak, żeby najgłośniejsza próbka sięgała maksimum (bez przesteru)."""
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        params = wav.getparams()
        samples = array.array("h", wav.readframes(wav.getnframes()))  # próbki 16-bitowe
    if params.sampwidth != 2:
        return wav_bytes  # inny format niż 16 bit: zostawiamy bez zmian

    peak = max((abs(s) for s in samples), default=0)
    if peak:
        gain = 32767 / peak
        samples = array.array("h", (max(-32768, min(32767, round(s * gain))) for s in samples))

    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(samples.tobytes())
    return out.getvalue()