"""Détection des émotions du client, avec explication vérifiée.

1. Le LLM classe l'émotion du message et cite les mots qui la justifient.
2. Vérification de fidélité (idée de la piste 3 de la thèse) : on retire ces mots
   du message et on reclasse. Si l'émotion disparaît ou change, les mots cités
   étaient vraiment décisifs → l'explication est « vérifiée ».
3. Si le client est en colère ou inquiet, la conversation est signalée pour un humain.
"""

import json
import re

import httpx

EMOTIONS = ["colère", "tristesse", "peur", "joie", "neutre"]
ESCALATE = {"colère", "peur"}

PROMPT = """Tu analyses l'émotion d'un message de client (darija en lettres arabes ou latines, arabe ou français).

Émotions possibles : colère, tristesse, peur, joie, neutre.
- colère : mécontentement, reproche, frustration, insulte.
- tristesse : déception, chagrin.
- peur : inquiétude, urgence, angoisse. Tout problème de santé (respiration, douleur, chute, malaise) ou matériel médical en panne est une URGENCE → peur, même si le ton est calme.
- joie : satisfaction, remerciement enthousiaste.
- neutre : simple question ou information.

Réponds UNIQUEMENT en JSON :
{{"emotion": "<une des émotions>", "evidence": ["<mots exacts copiés du message qui montrent cette émotion>"]}}
Pour "neutre", evidence est une liste vide. En cas de doute entre "neutre" et "peur", choisis "peur" : mieux vaut alerter un humain pour rien que rater une urgence.

Message : {text}"""


async def classify(client: httpx.AsyncClient, url: str, model: str, text: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(text=text)}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 150},
    }
    response = await client.post(url, json=payload)
    response.raise_for_status()
    try:
        data = json.loads(response.json()["message"]["content"])
    except json.JSONDecodeError:
        return {"emotion": "neutre", "evidence": []}
    emotion = str(data.get("emotion", "neutre")).strip().lower()
    if emotion not in EMOTIONS:
        emotion = "neutre"
    # On ne garde que les mots réellement présents dans le message (pas d'invention).
    evidence = [
        w.strip() for w in data.get("evidence", [])
        if isinstance(w, str) and w.strip() and w.strip().lower() in text.lower()
    ]
    return {"emotion": emotion, "evidence": evidence}


def remove_words(text: str, words: list[str]) -> str:
    for w in sorted(words, key=len, reverse=True):
        text = re.sub(re.escape(w), " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


async def analyze(client: httpx.AsyncClient, url: str, model: str, text: str) -> dict:
    result = await classify(client, url, model, text)
    verified = None  # None = rien à vérifier (neutre ou aucun mot cité)
    emotion_without = None
    if result["emotion"] != "neutre" and result["evidence"]:
        reduced = remove_words(text, result["evidence"])
        emotion_without = (await classify(client, url, model, reduced))["emotion"] if reduced else "neutre"
        verified = emotion_without != result["emotion"]
    return {
        **result,
        "verified": verified,
        "emotion_without_evidence": emotion_without,
        "escalate": result["emotion"] in ESCALATE,
    }
