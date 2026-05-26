# ATO Tax Assistant Production RAG System

An AI-powered question answering system for Australian individual tax returns, built on official ATO documentation with hybrid retrieval, citation enforcement, and automated quality evaluation.

---

## The Problem

When I first moved to Australia, filing a tax return was genuinely overwhelming. The ATO website has thousands of pages spread across dozens of sections — deductions, Medicare levy, offsets, employment types, lodgment deadlines. There is no single place that answers your specific question. You end up jumping between pages, losing context, second-guessing yourself, and ultimately hoping you got it right.

This is not an edge case. Every year, millions of Australians — especially migrants, first-time workers, and people new to self-employment — go through the same experience. They either spend hours reading pages that may not even apply to them, or they pay a tax agent for questions that have straightforward answers buried somewhere on ato.gov.au.

The ATO publishes everything publicly and accurately. The information is there. The problem is finding the right piece of it, for your specific question, in plain English, with confidence that the answer is actually correct.

This system solves that. Ask a plain-English question, get a direct answer grounded in the exact ATO page it came from, with a link so you can verify it yourself.

---

## Architecture

```
User Question
      |
      v
┌─────────────────────────────────────────────────────┐
│                   retriever.py                      │
│                                                     │
│  Step 1 -- Embed question (OpenAI)                  │
│  Step 2 -- Vector search  (ChromaDB)  --+           │
│  Step 3 -- BM25 keyword search        --+-- Merge   │
│  Step 4 -- Re-rank top 15             (Cohere)      │
│  Step 5 -- Return top 5 chunks                      │
└─────────────────────────────────────────────────────┘
      |
      v
┌─────────────────────────────────────────────────────┐
│                   generator.py                      │
│                                                     │
│  Build prompt (question + 5 chunks)                 │
│  Send to GPT-4o-mini                                │
│  Return cited answer + source URLs                  │
│  Refuse if context does not support answer          │
└─────────────────────────────────────────────────────┘
      |
      v
  Navy HTML/CSS/JS UI  <--  FastAPI server
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Embeddings | OpenAI text-embedding-3-small |
| Vector Database | ChromaDB (persistent, local) |
| Keyword Search | BM25 (rank-bm25) |
| Re-Ranker | Cohere rerank-english-v3.0 |
| LLM | OpenAI gpt-4o-mini |
| Web Scraping | BeautifulSoup + requests |
| Backend API | FastAPI + Uvicorn |
| Frontend | Pure HTML / CSS / JS |
| Evaluation | Custom RAGAS-style scoring |

---

## Evaluation Results

Evaluated against 25 hand-verified ATO question and answer pairs covering deductions, Medicare, employment types, and lodgment topics.

```
Faithfulness           0.79  [███████████████░░░░░]  PASS
Answer Relevancy       0.94  [██████████████████░░]  PASS
Source Coverage        1.00  [████████████████████]  PASS
Overall Average        0.91  [██████████████████░░]  PASS

Pass threshold: 0.75
CI gate: PASSED — all metrics above threshold
```

Faithfulness measures whether every claim in the generated answer is supported by the retrieved ATO chunks. Source coverage measures whether the retriever found the correct ATO page for each question. A CI gate blocks any code change that drops a metric below 0.75.

---

## Project Structure

```
ato-rag-system/
|
|-- extract_ato_links.py   # Crawls ATO website sections for URLs
|-- filter_links.py        # Removes outdated pre-2024 links
|-- ingest.py              # Parallel ingestion pipeline (10 workers)
|-- retriever.py           # Hybrid retrieval + Cohere reranking
|-- generator.py           # LLM answer generation with citations
|-- server.py              # FastAPI backend
|-- app.html               # Frontend UI
|-- evaluate.py            # Evaluation pipeline with CI gate
|-- golden_qa.json         # 25 verified Q&A pairs
|-- requirements.txt       # Python dependencies
`-- vectorstore/           # ChromaDB on disk (auto-created by ingest.py)
```

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/yourusername/ato-rag-system.git
cd ato-rag-system
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up API keys

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-proj-your-openai-key
COHERE_API_KEY=your-cohere-key
```

- OpenAI — platform.openai.com/api-keys (add approximately $5 credit)
- Cohere — dashboard.cohere.com (free tier available)

### 5. Run ingestion (one time only)

```bash
python ingest.py
```

Fetches 1,033 ATO pages, creates 9,673 chunks, embeds them, and saves to ChromaDB on disk. Takes approximately 5 minutes and costs around $0.02 in OpenAI credits. You never need to run this again unless you want to update the data.

### 6. Start the app

```bash
uvicorn server:app --reload --port 8000
```

Open your browser at http://localhost:8000

---

## Run Evaluation

```bash
python evaluate.py
```

Runs all 25 golden Q&A pairs through the full pipeline and prints a scored results table. Exits with code 1 if any metric drops below the pass threshold, blocking CI/CD pipelines from merging changes that degrade quality.

---

## Cost Estimate

| Operation | Cost |
|---|---|
| Ingesting 1,033 pages | ~$0.02 |
| Per user question | ~$0.001 |
| Running full evaluation (25 pairs) | ~$0.02 |

---

## Demo

![ATO Tax Assistant UI](assets/ui_screenshot.png)

## Evaluation Results

![Evaluation Results](assets/evaluation_results.png)

---

## Disclaimer

This system provides general information only, sourced from official ATO documentation. It is not financial or tax advice. Always consult a registered tax agent for advice specific to your situation.

---

## About

Built as Project 1 of a 5-project AI engineering portfolio, demonstrating production RAG system design including hybrid retrieval, evaluation pipelines, and CI quality gating.

Not affiliated with the Australian Taxation Office.
