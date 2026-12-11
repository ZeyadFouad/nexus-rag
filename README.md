# Nexus RAG: Hybrid Retrieval-Augmented Generation

Ask a question about a set of documents and get an answer that comes **only** from those documents. Nexus RAG combines keyword search and meaning search, re-ranks the results with a cross-encoder, then lets a small local language model answer from the best match.

The demo knowledge base is a set of company security-policy snippets (passwords, MFA, database access, firewall updates…).

![Nexus RAG pipeline](https://zeyadfouad.vercel.app/media/nexus-pipeline.png)

## How it works

1. **Keyword search (BM25):** scores every chunk on exact word overlap with the question, using `rank_bm25`.
2. **Meaning search (dense):** embeds the question and the chunks with `all-MiniLM-L6-v2` and scores them by cosine similarity.
3. **Hybrid fusion:** normalises both scores to 0–1, averages them 50/50 and keeps the top 3 chunks.
4. **Re-ranking:** the `cross-encoder/ms-marco-MiniLM-L-6-v2` model reads the question and each candidate together and picks the single best chunk.
5. **Answer generation:** `Qwen2.5-0.5B-Instruct` answers using only that chunk. If the answer isn't there, it replies *"I cannot find that in the official documentation."*

![Why each stage is there](https://zeyadfouad.vercel.app/media/nexus-why-hybrid.png)

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit web app: type a question, see the answer, and open **Inspect Pipeline Mechanics** to see which chunk was used |
| `advanced_rag_step.py` | The same pipeline as a script that prints each step in the terminal |
| `requirements.txt` | Python dependencies |

## Run it

```bash
git clone https://github.com/ZeyadFouad/nexus-rag.git
cd nexus-rag
pip install -r requirements.txt
streamlit run app.py
```

Or run the step-by-step version in the terminal:

```bash
python advanced_rag_step.py
```

The first run downloads the three models from Hugging Face (about 1.2 GB). Everything then runs locally, with no paid API.

## Tech stack

Python · Streamlit · rank_bm25 · sentence-transformers · Hugging Face Transformers · Qwen2.5-0.5B-Instruct

---

Built by **Zeyad Fouad** · [Portfolio](https://zeyadfouad.vercel.app) · [LinkedIn](https://www.linkedin.com/in/zeyadfouad/)
# Nexus RAG: Hybrid Retrieval-Augmented Generation

Ask a question about a set of documents and get an answer that comes **only** from those documents. Nexus RAG combines keyword search and meaning search, re-ranks the results with a cross-encoder, then lets a small local language model answer from the best match.

The demo knowledge base is a set of company security-policy snippets (passwords, MFA, database access, firewall updates…).

![Nexus RAG pipeline](docs/pipeline.png)

## How it works

1. **Keyword search (BM25):** scores every chunk on exact word overlap with the question, using `rank_bm25`.
2. **Meaning search (dense):** embeds the question and the chunks with `all-MiniLM-L6-v2` and scores them by cosine similarity.
3. **Hybrid fusion:** normalises both scores to 0–1, averages them 50/50 and keeps the top 3 chunks.
4. **Re-ranking:** the `cross-encoder/ms-marco-MiniLM-L-6-v2` model reads the question and each candidate together and picks the single best chunk.
5. **Answer generation:** `Qwen2.5-0.5B-Instruct` answers using only that chunk. If the answer isn't there, it replies *"I cannot find that in the official documentation."*

![Why each stage is there](docs/why-hybrid.png)

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit web app: type a question, see the answer, and open **Inspect Pipeline Mechanics** to see which chunk was used |
| `advanced_rag_step.py` | The same pipeline as a script that prints each step in the terminal |
| `requirements.txt` | Python dependencies |

## Run it

```bash
git clone https://github.com/ZeyadFouad/nexus-rag.git
cd nexus-rag
pip install -r requirements.txt
streamlit run app.py
```

Or run the step-by-step version in the terminal:

```bash
python advanced_rag_step.py
```

The first run downloads the three models from Hugging Face (about 1.2 GB). Everything then runs locally, with no paid API.

## Tech stack

Python · Streamlit · rank_bm25 · sentence-transformers · Hugging Face Transformers · Qwen2.5-0.5B-Instruct

---

Built by **Zeyad Fouad** · [Portfolio](https://zeyadfouad.vercel.app) · [LinkedIn](https://www.linkedin.com/in/zeyadfouad/)
