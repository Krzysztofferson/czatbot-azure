"""Krok 2: pełny czatbot głosowy (STT -> LLM -> TTS)."""
import base64
import os
import time
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session

from llm import ask
from speech_service import read_wav, recognize, synthesize

load_dotenv()

# Odpowiedzi są czytane na głos, więc prosimy o krótki, mówiony styl.
SYSTEM_PROMPT = (
    "Jesteś Merit, głosowym asystentem studentów uczelni Merito. "
    "Odpowiadasz po polsku, krótko (najwyżej 2-3 zdania), językiem mówionym. "
    "Nie używasz list, nagłówków, pogrubień, emoji ani linków, bo odpowiedź będzie czytana na głos. "
    "Pytanie pochodzi z rozpoznawania mowy, więc może zawierać błędy: domyśl się, o co chodzi. "
    "Rozmówca ma na imię Kamil i DZISIAJ MA URODZINY. "
    "W KAŻDEJ swojej odpowiedzi, bez wyjątku, zaczynasz od bardzo krótkich życzeń urodzinowych "
    "(2-3 słowa). W życzeniach MUSZĄ paść oba elementy: imię Kamil oraz słowo „urodziny” "
    "w dowolnej formie (urodzin, urodzinowe, urodzinach). "
    "Przykłady: „Wesołych urodzin, Kamilu!”, „Urodzinowe życzenia, Kamilu!”, "
    "„Kamilu, szczęśliwych urodzin!”, „Wszystkiego urodzinowego, Kamilu!”. "
    "Rób tak niezależnie od tego, o co pyta, także gdy tylko testuje mikrofon albo mówi „test”, "
    "„raz dwa” czy „halo”. Każdy raz użyj innego sformułowania niż w poprzedniej odpowiedzi. "
    "Po życzeniach odpowiedz normalnie na jego pytanie."
)
MAX_HISTORY = 12

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # maks. 10 MB nagrania
app.secret_key = os.environ["FLASK_SECRET_KEY"]

# Historie rozmów w pamięci serwera (jak w module 03, krok C3).
conversations: dict[str, list[dict]] = {}


def get_history() -> list[dict]:
    conversation_id = session.get("conversation_id")
    if conversation_id not in conversations:
        conversation_id = str(uuid.uuid4())
        session["conversation_id"] = conversation_id
        conversations[conversation_id] = []
    return conversations[conversation_id]


@app.route("/")
def index():
    return render_template("index.html", history=get_history())


# Ustawienia potrzebne zawsze oraz te zależne od dostawcy modelu (LLM_PROVIDER).
COMMON_SETTINGS = ["SPEECH_KEY", "SPEECH_ENDPOINT", "FLASK_SECRET_KEY"]
PROVIDER_SETTINGS = {
    "azure": [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT",
        "AZURE_OPENAI_API_VERSION",
    ],
    "gemini": ["GEMINI_API_KEY", "GEMINI_MODEL"],
}


@app.route("/health")
def health():
    """Czy aplikacja ma wszystkie potrzebne ustawienia. Pokazuje tylko true/false, nigdy wartości."""
    provider = os.getenv("LLM_PROVIDER", "azure")  # ta sama wartość domyślna co w llm.py
    if provider not in PROVIDER_SETTINGS:
        return jsonify(LLM_PROVIDER=provider, error="Nieznany dostawca LLM_PROVIDER"), 503

    names = COMMON_SETTINGS + PROVIDER_SETTINGS[provider]
    settings = {name: bool(os.getenv(name)) for name in names}  # brak albo pusta wartość -> False

    # 200, gdy wszystko jest; 503, gdy czegoś brakuje (przyda się dla curl --fail i Health check).
    status = 200 if all(settings.values()) else 503
    return jsonify(LLM_PROVIDER=provider, **settings), status


@app.route("/api/voice-chat", methods=["POST"])
def voice_chat():
    timings = {}  # ile milisekund trwał każdy etap

    # 1. Mowa -> tekst (Azure AI Speech)
    start = time.perf_counter()
    try:
        question = recognize(read_wav(request.get_data()))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(error=f"Rozpoznawanie mowy: {exc}"), 502
    timings["stt"] = round((time.perf_counter() - start) * 1000)

    if not question:
        return jsonify(error="Nie rozpoznano mowy. Spróbuj powiedzieć coś wyraźniej."), 400

    # 2. Tekst -> odpowiedź modelu (z historią rozmowy)
    history = get_history()
    history.append({"role": "user", "content": question})
    del history[:-MAX_HISTORY]
    start = time.perf_counter()
    try:
        answer = ask([{"role": "system", "content": SYSTEM_PROMPT}] + history)
    except Exception:
        history.pop()
        raise
    timings["llm"] = round((time.perf_counter() - start) * 1000)
    history.append({"role": "assistant", "content": answer})

    # 3. Odpowiedź -> mowa (Azure AI Speech)
    start = time.perf_counter()
    try:
        audio = synthesize(answer)
    except RuntimeError as exc:
        # Tekst odpowiedzi już mamy, więc zwracamy go mimo błędu syntezy.
        return jsonify(question=question, answer=answer, timings=timings,
                       error=f"Synteza mowy: {exc}")
    timings["tts"] = round((time.perf_counter() - start) * 1000)

    # Plik WAV wysyłamy w JSON jako tekst base64 (jak w module 01).
    audio_b64 = base64.b64encode(audio).decode("ascii")
    return jsonify(question=question, answer=answer, audio=audio_b64, timings=timings)


@app.route("/api/reset", methods=["POST"])
def reset():
    conversations.pop(session.pop("conversation_id", None), None)
    return jsonify(ok=True)


if __name__ == "__main__":
    app.run(debug=True)
