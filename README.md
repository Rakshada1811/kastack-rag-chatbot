# KaStack Labs — Conversation RAG Chatbot

A fully local, lightweight RAG system built on conversation data. No paid APIs. No heavy models. Runs entirely on open-source tools.

---

## What It Does

Given a CSV of conversations, the system:

1. **Detects topic changes** chronologically and creates topic checkpoints
2. **Creates 100-message checkpoints** independently of topics
3. **Extracts a user persona** (habits, facts, personality, communication style)
4. **Serves a Gradio chatbot** that answers questions using RAG retrieval

---

## Architecture

```
conversations.csv
       │
       ▼
data_processor.py   ──→  flat list of Message objects (chronological)
       │
       ├──→ topic_detector.py  ──→ cosine similarity → TopicSegments → summaries
       │
       ├──→ rag_system.py      ──→ FAISS index (messages + topic summaries)
       │
       ├──→ persona_extractor.py ──→ structured JSON persona
       │
       └──→ app.py (Gradio)    ──→ chatbot UI
```

**Embedding model:** `all-MiniLM-L6-v2` (sentence-transformers, ~80MB, runs locally)
**Vector store:** FAISS `IndexFlatIP` (inner product on normalized embeddings = cosine similarity)
**Summarization:** Extractive TF-IDF (no LLM needed)
**Persona extraction:** Regex pattern matching + frequency counting

---

## How Topic Change Detection Works

**Step-by-step:**

1. Every message is embedded using `all-MiniLM-L6-v2`
2. A sliding window of 8 messages is used
3. At each position `i`, the average embedding of the window **before** and **after** is computed
4. Cosine similarity is calculated between the two windows
5. If similarity < 0.55 AND the current segment has at least 5 messages → **topic boundary detected**
6. A new `TopicSegment` begins, and the previous one is summarized using extractive TF-IDF

**Why this works:** When topics shift (e.g., from "food" to "travel"), the semantic content of messages changes sharply. Cosine similarity on dense embeddings captures this without needing labeled data or an LLM.

**Parameters:**
```python
WINDOW_SIZE = 8        # messages per window
TOPIC_THRESHOLD = 0.55 # similarity below this = topic change
MIN_SEGMENT_SIZE = 5   # avoid tiny segments
```

---

## How Retrieval Works

Two FAISS indices are maintained:

### 1. Message Index
- All messages are embedded and stored
- At query time: encode query → search top-K nearest messages (by cosine similarity)
- Returns messages + surrounding context (2 messages before/after)

### 2. Topic Summary Index
- Each topic segment's summary is embedded and stored
- At query time: encode query → retrieve top-K relevant topic summaries
- Topic summaries give high-level context; message chunks give specific examples

**Final answer = topic summaries + relevant message chunks**

---

## How Persona Is Built

Persona is extracted via rule-based NLP over all messages:

### Habits
Pattern matching for lifestyle signals:
```
"love to cook" → cook
"wake up early" → early_riser
"can't sleep" → late_sleeper
```
Only habits with 2+ signal hits are included.

### Personal Facts
Regex extraction for:
- Job/profession ("I'm a nurse", "I work as a...")
- Relationship status ("boyfriend", "married", "single")
- Children ("my son", "my daughter", "my kids")
- Location ("I live in Portland")
- Health topics

### Personality Traits
Frequency scoring of signal words:
- Humor signals: "lol", "haha", "funny", "joke"
- Empathy signals: "I understand", "that's tough", "I feel"
- Curiosity signals: "tell me more", "I wonder", "interesting"

### Communication Style
- Average message length → "concise / moderate / detailed"
- Exclamation count → "enthusiastic"
- Emoji detection via Unicode ranges
- Casual slang detection ("lol", "omg", "tbh", "ngl")

All signals are grounded in actual text — no assumptions made.

---

## How to Run Locally

```bash
# Clone / download the repo
cd kastack_rag

# Install dependencies
pip install -r requirements.txt

# Place your CSV at the expected path
# Default: /mnt/user-data/uploads/conversations.csv
# Or set environment variable:
export CSV_PATH=./your_conversations.csv

# Run the chatbot
python app.py
# → Opens at http://localhost:7860
```

First run will take a few minutes to embed all messages. Results are cached to `./rag_cache/` for fast subsequent loads.

---

## Deploying to Hugging Face Spaces

1. Create a new Space at https://huggingface.co/spaces
2. Select **Gradio** as the SDK
3. Upload all files from this repo
4. Upload your `conversations.csv` and set `CSV_PATH` in Space secrets/environment
5. The Space will auto-install requirements and launch `app.py`

**Space hardware:** CPU Basic (free tier) is sufficient.

---

## File Structure

```
kastack_rag/
├── app.py                  # Gradio chatbot UI
├── rag_system.py           # RAG pipeline + FAISS index
├── topic_detector.py       # Cosine similarity topic detection
├── summarizer.py           # Extractive TF-IDF summarization
├── persona_extractor.py    # Habit/trait/style extraction
├── data_processor.py       # CSV parsing → Message objects
├── requirements.txt
└── README.md
```

---

## Example Questions

| Question | What It Uses |
|---|---|
| "What kind of person is this user?" | Persona summary |
| "What are their habits?" | Habit extraction |
| "How do they talk?" | Communication style analysis |
| "What do people talk about regarding food?" | RAG retrieval |
| "Are there mentions of travel?" | RAG retrieval |

---

## Design Decisions

| Decision | Reason |
|---|---|
| `all-MiniLM-L6-v2` for embeddings | Fast, accurate, ~80MB, runs on CPU |
| Extractive TF-IDF for summaries | No LLM needed, fully offline, fast |
| Cosine similarity for topic detection | Language-agnostic, no training needed |
| FAISS `IndexFlatIP` | Exact search, sufficient for this dataset size |
| Regex for persona | Transparent, auditable, no hallucination |
| Cache to disk | Fast reload without re-embedding |

---

*Built for KaStack Labs AI/ML Engineer Intern assignment.*
