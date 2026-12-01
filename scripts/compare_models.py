"""Compare plusieurs modèles Ollama sur les mêmes messages clients.

Usage :
    .venv/bin/python scripts/compare_models.py qwen2.5:7b atlas-chat:9b
"""

import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import OLLAMA_URL, build_messages, detect_language  # noqa: E402

TEST_MESSAGES = [
    ("darija arabizi", "salam, bghit n3ref chhal kayt9ad visite?"),
    ("darija arabe", "سلام، واش كتخدمو فكازا؟"),
    ("français", "Bonjour, je peux annuler ma réservation de demain matin ?"),
    ("hors FAQ", "wach 3ndkom chi promo l Black Friday?"),
    ("mélange", "slm, mama 3ndha mo3id f sbitar demain, wach t9dro tmchiw m3aha?"),
]


def ask(model: str, text: str) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": build_messages([{"role": "user", "content": text}]),
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 300},
    }
    start = time.time()
    try:
        r = httpx.post(OLLAMA_URL, json=payload, timeout=180)
        r.raise_for_status()
        reply = r.json()["message"]["content"].strip()
    except httpx.HTTPError as exc:
        reply = f"ERREUR : {exc}"
    return reply, time.time() - start


def main(models: list[str]) -> None:
    for label, text in TEST_MESSAGES:
        print(f"\n=== [{label}] {text}  (langue détectée : {detect_language(text)})")
        for model in models:
            reply, seconds = ask(model, text)
            print(f"\n--- {model} ({seconds:.1f}s)\n{reply}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen2.5:7b"])
