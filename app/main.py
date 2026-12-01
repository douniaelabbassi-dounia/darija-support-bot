"""Darija Support Bot — version 1.

Une API FastAPI qui répond aux clients (darija, arabizi, arabe, français)
à partir d'une FAQ, avec un LLM open source qui tourne en local via Ollama.
"""

import json
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.emotion import analyze

ROOT = Path(__file__).resolve().parent.parent
OLLAMA_URL = "http://localhost:11434/api/chat"
# Modèle Ollama à utiliser. Changer de modèle sans toucher au code :
#   DSB_MODEL=qwen2.5:7b .venv/bin/uvicorn app.main:app
MODEL = os.environ.get("DSB_MODEL", "atlas-chat:9b")

FAQ = json.loads((ROOT / "data" / "faq.json").read_text(encoding="utf-8"))


def build_system_prompt() -> str:
    """Construit les instructions du modèle à partir de la FAQ."""
    faq_text = "\n".join(
        f"- Q : {item['question']}\n  R : {item['answer']}" for item in FAQ["faq"]
    )
    return f"""Tu es l'assistant du service client de {FAQ['company']}. {FAQ['description']}

Règles :
1. Réponds dans la langue et l'écriture du client : darija en lettres arabes, darija en arabizi (lettres latines et chiffres 3, 7, 9), arabe standard ou français. S'il mélange darija et français, tu peux mélanger aussi.
2. Utilise UNIQUEMENT les informations de la FAQ ci-dessous. Si la réponse n'y est pas, dis poliment que tu vas transmettre la demande à un conseiller humain.
3. Sois bref, chaleureux et poli.

FAQ :
{faq_text}"""


SYSTEM_PROMPT = build_system_prompt()

# Message fixe (pas généré) quand un humain doit reprendre la main : en cas de
# colère ou d'urgence, on ne laisse pas le modèle improviser.
HANDOFF_MESSAGE = (
    "سمح لينا بزاف على هاد المشكل. غادي نحول الطلب ديالك دابا لواحد من المستشارين ديالنا "
    "باش يتاصل بيك فأقرب وقت. إلا كانت حالة مستعجلة، عيط مباشرة لرقم الطوارئ ديالنا.\n\n"
    "Nous sommes désolés pour ce problème. Un conseiller va reprendre votre demande "
    "immédiatement. En cas d'urgence, appelez directement notre numéro d'urgence."
)

FRENCH_WORDS = {
    "bonjour", "bonsoir", "salut", "merci", "je", "j'ai", "tu", "vous", "nous", "il", "elle",
    "est", "sont", "suis", "ai", "avez", "peux", "pouvez", "puis", "voudrais", "veux",
    "le", "la", "les", "un", "une", "des", "du", "de", "et", "ou", "à", "au", "aux", "en",
    "pour", "avec", "sans", "dans", "sur", "mon", "ma", "mes", "votre", "vos", "nos", "notre",
    "quel", "quels", "quelle", "quelles", "comment", "combien", "quand", "où", "pourquoi",
    "est-ce", "qu'est-ce", "oui", "non", "pas", "plus", "très",
}


def detect_language(text: str) -> str:
    """Devine la langue / l'écriture du client (règles simples, sans modèle).

    - "arabic"   : lettres arabes (darija ou arabe standard)
    - "french"   : français
    - "arabizi"  : darija en lettres latines (chiffres 3, 7, 9 ou mots courants)
    """
    letters = [c for c in text if c.isalpha()]
    arabic = sum("؀" <= c <= "ۿ" for c in letters)
    if letters and arabic / len(letters) > 0.5:
        return "arabic"
    words = {w.strip("?!.,;:'\"").lower() for w in text.split()}
    french_ratio = len(words & FRENCH_WORDS) / max(len(words), 1)
    # Chiffres de l'arabizi collés à des lettres ("3ndkom", "t9dro"), pas "le 3 mars".
    darija_digits = any(
        any(d in w for d in "379") and any(c.isalpha() for c in w) for w in words
    )
    # Au moins un tiers de mots français courants, sans chiffres de l'arabizi.
    if french_ratio >= 0.34 and not darija_digits:
        return "french"
    return "arabizi"


LANGUAGE_INSTRUCTIONS = {
    "arabic": "(Réponds en darija marocaine, en lettres arabes.)",
    "french": "(Réponds uniquement en français.)",
    "arabizi": "(Réponds en darija écrite en lettres latines (arabizi), avec les chiffres 3, 7, 9 comme le client.)",
}


def build_messages(messages: list[dict]) -> list[dict]:
    """Ajoute le prompt système et une consigne de langue sur le dernier message client."""
    messages = [dict(m) for m in messages]
    if messages and messages[-1]["role"] == "user":
        lang = detect_language(messages[-1]["content"])
        messages[-1]["content"] += "\n\n" + LANGUAGE_INSTRUCTIONS[lang]
    return [{"role": "system", "content": SYSTEM_PROMPT}] + messages


class Message(BaseModel):
    role: str  # "user" ou "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class EmotionResult(BaseModel):
    emotion: str
    evidence: list[str]
    verified: bool | None
    emotion_without_evidence: str | None
    escalate: bool


class ChatResponse(BaseModel):
    reply: str
    emotion: EmotionResult | None = None


app = FastAPI(title="Darija Support Bot")


async def generate_reply(client: httpx.AsyncClient, messages: list[dict]) -> str:
    payload = {
        "model": MODEL,
        "messages": build_messages(messages),
        "stream": False,
        # num_predict limite la longueur de la réponse : évite que le modèle
        # parte en boucle (cause du blocage de 120 s au premier test).
        "options": {"temperature": 0.3, "num_predict": 300},
    }
    response = await client.post(OLLAMA_URL, json=payload)
    response.raise_for_status()
    return response.json()["message"]["content"]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    messages = [m.model_dump() for m in request.messages]
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            # L'émotion est analysée sur le dernier message du client.
            emotion = await analyze(client, OLLAMA_URL, MODEL, messages[-1]["content"])
            if emotion["escalate"]:
                reply = HANDOFF_MESSAGE
            else:
                reply = await generate_reply(client, messages)
    except httpx.HTTPError as exc:
        raise HTTPException(503, f"Le modèle local ne répond pas (Ollama lancé ?) : {exc}")
    return ChatResponse(reply=reply, emotion=EmotionResult(**emotion))


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")
