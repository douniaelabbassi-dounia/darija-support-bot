# Darija Support Bot 🇲🇦

**An open-source customer-support assistant that understands Moroccan Darija, Arabic and French — detects customer emotions, explains why, and hands angry or urgent conversations to a human.**

100% local and free: runs on a laptop with [Ollama](https://ollama.com), no paid API, customer data never leaves your machine.

🇫🇷 *Assistant de service client open source qui comprend la darija, l'arabe et le français. Il détecte l'émotion du client, explique pourquoi, et transmet les cas de colère ou d'urgence à un humain. 100 % local et gratuit.*

---

## ✨ Features

- **Multilingual answers** — Darija (Arabic script), Arabic, French; understands Arabizi (`3`, `7`, `9`) and Darija–French code-switching.
- **Grounded in a FAQ** — answers only from the company's FAQ ([data/faq.json](data/faq.json)); unknown questions are forwarded to a human instead of invented.
- **Emotion detection** — anger, sadness, fear, joy, neutral.
- **Verified explanations (explainable AI)** — the model cites the words behind the emotion; we then **remove those words and re-classify**. If the emotion disappears, the explanation is marked *verified*. If not, it is flagged as *incomplete*. Self-explanations from LLMs can sound convincing while being wrong — this check measures whether they are faithful.
- **Human handoff** — anger or medical urgency triggers a fixed handoff message (the model is not allowed to improvise in sensitive situations).

## 🧪 Model comparison

Same FAQ, same prompt, same 5 customer messages, on an Apple M4 Pro (24 GB):

| Test message | Qwen 2.5 7B | **Atlas-Chat 9B** (Darija-specialised) |
|---|---|---|
| Visit price, in Arabizi | ❌ incoherent, no price | ✅ correct price (250 DH) + monthly plans |
| "Do you operate in Casablanca?" (Darija) | ❌ wrong city (Fès) | ✅ correct "no" (once named a wrong city) |
| Cancellation, in French | ⚠️ correct rules, replied in Arabic | ✅ correct, in French (with language routing) |
| Out-of-FAQ question (Black Friday promo) | ❌ looped / repeated text | ✅ "not in the FAQ, forwarding to a colleague" |
| Code-switching (mother's hospital appointment) | ❌ invented a price | ✅ offered the service, asked for time & place |
| Response time | 5–27 s | 3–6 s |

→ **Atlas-Chat 9B** ([MBZUAI-Paris](https://huggingface.co/MBZUAI-Paris/Atlas-Chat-9B)) is the default model.

Emotion detection on 6 test messages (Darija, Arabizi, Arabic, French): **5/6 correct emotions, 6/6 correct handoff decisions** (the medical emergency is classified as *anger* instead of *fear*, but is still escalated).

### Known limitations

- Answers to Arabizi messages come back in Arabic script.
- The model occasionally names a city that is not in the FAQ.
- Evaluation is on a small hand-made test set — a real benchmark is future work.

## 🚀 Run it

Requirements: Python 3.12, [Ollama](https://ollama.com).

```bash
# 1. Model (Atlas-Chat 9B, GGUF Q4_K_M ≈ 5.8 GB)
curl -L -o Atlas-Chat-9B.Q4_K_M.gguf \
  https://huggingface.co/mradermacher/Atlas-Chat-9B-GGUF/resolve/main/Atlas-Chat-9B.Q4_K_M.gguf
ollama create atlas-chat:9b -f Modelfile.atlas-chat

# 2. App
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
```

Open http://localhost:8000.

Use another model: `DSB_MODEL=qwen2.5:7b .venv/bin/uvicorn app.main:app`

Reproduce the evaluations:

```bash
.venv/bin/python scripts/compare_models.py qwen2.5:7b atlas-chat:9b
.venv/bin/python scripts/test_emotion.py
```

## 🗂️ Structure

```
app/main.py              API (FastAPI): language routing, FAQ-grounded answers, handoff
app/emotion.py           emotion detection + faithfulness check of explanations
data/faq.json            FAQ of "Dar Assist", a fictional home-care company
static/index.html        chat UI (highlighted evidence words, verification status)
scripts/                 model comparison & emotion tests
Modelfile.atlas-chat     Ollama import file (Gemma 2 chat template)
```

## 🗺️ Roadmap

- [ ] Answer in Arabizi when the customer writes in Arabizi
- [ ] Larger evaluation set with human annotations
- [ ] WhatsApp integration
- [ ] Retrieval (RAG) for long documents instead of a short FAQ

---

Built by **Dounia El Abbassi** — AI engineer & PhD researcher in explainable AI for sentiment and emotion analysis. Open to freelance projects: [github.com/douniaelabbassi-dounia](https://github.com/douniaelabbassi-dounia)
