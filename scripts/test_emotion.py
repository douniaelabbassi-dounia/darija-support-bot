"""Teste la détection d'émotions sur quelques messages types."""
import asyncio, sys, time
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import OLLAMA_URL, MODEL
from app.emotion import analyze

MESSAGES = [
    ("neutre", "salam, bghit n3ref chhal kayt9ad visite?"),
    ("colère", "3ayyit m3akom! l'infirmière ma jatch lyoum w 7ta wa7ed ma jawbni, had service khayb bzzaf"),
    ("colère", "واش هادي خدمة؟ تسناو ساعتين وحتى واحد ما جا، حشومة عليكم"),
    ("peur", "3afak bsor3a, baba ma kaytneffesch mzyan w concentrateur t7bes!"),
    ("joie", "Merci beaucoup, l'aide-soignante était adorable avec ma mère !"),
    ("tristesse", "ماما توفات البارح، بغيت نلغي الاشتراك ديالها"),
]

async def main():
    async with httpx.AsyncClient(timeout=180) as c:
        for expected, text in MESSAGES:
            t = time.time()
            r = await analyze(c, OLLAMA_URL, MODEL, text)
            ok = "OK " if r["emotion"] == expected else "XX "
            print(f"{ok}attendu={expected:9} obtenu={r['emotion']:9} vérifiée={r['verified']} sans_mots={r['emotion_without_evidence']} escalade={r['escalate']} ({time.time()-t:.1f}s)\n    {text}\n    mots: {r['evidence']}")

asyncio.run(main())
