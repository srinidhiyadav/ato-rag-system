"""
retriever.py — ATO RAG Retrieval Pipeline
==========================================
Finds the most relevant chunks from ChromaDB
for a given user question using:

  Step 1 — Embed the question        (OpenAI)
  Step 2 — Vector search             (ChromaDB)
  Step 3 — BM25 keyword search       (rank_bm25)
  Step 4 — Merge both results        (deduplicate)
  Step 5 — Re-rank merged results    (Cohere)
  Step 6 — Return top 5 chunks       (final answer)

Run standalone to test:
  python retriever.py
"""

import os
import time
import cohere
import chromadb

from cohere.errors import TooManyRequestsError
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

# ── Load API keys from .env ───────────────────────────────────────────────────
load_dotenv()

# ── Clients ───────────────────────────────────────────────────────────────────
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
cohere_client = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))

# ── Connect to existing ChromaDB on disk ─────────────────────────────────────
# This is the vectorstore/ folder that ingest.py already built.
# We are NOT creating anything new here — just reconnecting to it.
chroma_client = chromadb.PersistentClient(path="./vectorstore")
collection    = chroma_client.get_or_create_collection(
    name="ato_tax_docs",
    metadata={"hnsw:space": "cosine"}
)

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL               = "text-embedding-3-small"
RERANK_MODEL              = "rerank-english-v3.0"  # Cohere's best reranker
VECTOR_TOP_K              = 20   # how many chunks vector search returns
BM25_TOP_K                = 20   # how many chunks BM25 returns
FINAL_TOP_N               = 5    # how many chunks go to the LLM after reranking
RERANK_RATE_LIMIT_DELAY   = 6.0  # seconds between rerank requests for trial key limits
RERANK_MAX_RETRIES        = 4
RERANK_BACKOFF_FACTOR     = 2.0
_last_rerank_timestamp    = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Embed the question
# ─────────────────────────────────────────────────────────────────────────────
def embed_question(question: str) -> list[float]:
    """
    Converts the user's question into a 1536-number vector.

    We use the exact same model (text-embedding-3-small) that was used
    during ingestion. This is critical — if you embed the question with
    a different model than the chunks, the vectors live in different
    mathematical spaces and similarity comparison becomes meaningless.

    Think of it like translating a question into French to search a
    French library — you must use the same language both ways.
    """
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=[question]
    )
    return response.data[0].embedding


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Vector search in ChromaDB
# ─────────────────────────────────────────────────────────────────────────────
def vector_search(question_embedding: list[float], top_k: int = VECTOR_TOP_K) -> list[dict]:
    """
    Searches ChromaDB for the chunks whose embeddings are most
    similar to the question embedding.

    ChromaDB compares the question vector against all 9,673 stored
    chunk vectors using cosine similarity and returns the closest ones.

    Cosine similarity measures the ANGLE between two vectors —
    the smaller the angle, the more similar the meaning.
    A score of 1.0 = identical meaning, 0.0 = completely unrelated.

    Returns a list of dicts with text, source URL, and similarity score.
    """
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text":   doc,
            "source": meta["source"],
            "score":  round(1 - dist, 4),  # convert distance to similarity
            "method": "vector"
        })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — BM25 keyword search
# ─────────────────────────────────────────────────────────────────────────────
def bm25_search(question: str, top_k: int = BM25_TOP_K) -> list[dict]:
    """
    Searches for chunks that contain the exact words from the question.

    BM25 (Best Match 25) is the same algorithm that powers traditional
    search engines. It scores chunks based on:
      - How often the query words appear in the chunk (term frequency)
      - How rare those words are across all chunks (inverse doc frequency)
        Rare words like "medicare" score higher than common words like "the"

    This complements vector search perfectly:
      Vector search: "home office expenses" finds "working from home costs"
      BM25 search:   "1.5% medicare levy" finds exactly "1.5% medicare levy"

    We load all documents from ChromaDB each time and build the BM25
    index on the fly. For 9,673 chunks this is fast enough (~0.5 seconds).
    For very large collections, you'd pre-build and cache the index.
    """
    # Load all chunks from ChromaDB
    all_data = collection.get(include=["documents", "metadatas"])
    all_docs  = all_data["documents"]
    all_metas = all_data["metadatas"]

    # Tokenise every chunk into a list of lowercase words
    # BM25 works on word tokens, not raw text
    tokenised_corpus = [doc.lower().split() for doc in all_docs]

    # Build the BM25 index — this is the "keyword search engine"
    bm25 = BM25Okapi(tokenised_corpus)

    # Score every chunk against the question
    query_tokens = question.lower().split()
    scores       = bm25.get_scores(query_tokens)

    # Get the indices of the top_k highest scoring chunks
    import numpy as np
    top_indices = np.argsort(scores)[::-1][:top_k]

    chunks = []
    for idx in top_indices:
        if scores[idx] > 0:  # only include chunks with non-zero relevance
            chunks.append({
                "text":   all_docs[idx],
                "source": all_metas[idx]["source"],
                "score":  round(float(scores[idx]), 4),
                "method": "bm25"
            })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Merge both result sets
# ─────────────────────────────────────────────────────────────────────────────
def merge_results(vector_chunks: list[dict], bm25_chunks: list[dict]) -> list[dict]:
    """
    Combines vector search and BM25 results into one deduplicated list.

    Since both searches look at the same 9,673 chunks, there will be
    overlap — a highly relevant chunk might appear in both result sets.
    We deduplicate using the chunk text as the unique key, always keeping
    the first occurrence (which comes from vector search since we put
    those first — they tend to be slightly higher quality).

    The merged list becomes the candidates for the re-ranker.
    More candidates = better chance the truly relevant chunks are in there.
    """
    seen  = set()
    merged = []

    # Process vector results first — they get priority in deduplication
    for chunk in vector_chunks + bm25_chunks:
        # Use first 100 chars as a fingerprint — unique enough for dedup
        fingerprint = chunk["text"][:100]
        if fingerprint not in seen:
            seen.add(fingerprint)
            merged.append(chunk)

    return merged


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Re-rank with Cohere
# ─────────────────────────────────────────────────────────────────────────────
def _respect_rerank_rate_limit() -> None:
    global _last_rerank_timestamp
    elapsed = time.time() - _last_rerank_timestamp
    if elapsed < RERANK_RATE_LIMIT_DELAY:
        time.sleep(RERANK_RATE_LIMIT_DELAY - elapsed)
    _last_rerank_timestamp = time.time()


def rerank(question: str, chunks: list[dict], top_n: int = FINAL_TOP_N) -> list[dict]:
    """
    Re-scores every merged chunk by evaluating it PAIRED with the question.

    This is the key difference from vector search:
      Vector search: embeds question and chunk SEPARATELY, then compares
      Re-ranker:     reads question + chunk TOGETHER as one input

    Reading them together lets the model ask:
    "Does this specific chunk actually answer this specific question?"

    Cohere's rerank-english-v3.0 is a cross-encoder model trained
    specifically for this task. It consistently improves precision
    dramatically — especially for tax content where precise phrasing matters.

    Returns the top_n chunks reordered by their new relevance score.
    """
    if not chunks:
        return []

    # Cohere rerank expects plain text documents
    documents = [chunk["text"] for chunk in chunks]

    attempt = 0
    while True:
        attempt += 1
        _respect_rerank_rate_limit()
        try:
            response = cohere_client.rerank(
                model     = RERANK_MODEL,
                query     = question,
                documents = documents,
                top_n     = top_n
            )
            break
        except TooManyRequestsError as exc:
            if attempt >= RERANK_MAX_RETRIES:
                raise
            backoff = RERANK_RATE_LIMIT_DELAY * (RERANK_BACKOFF_FACTOR ** (attempt - 1))
            print(f"⚠️ Cohere rate limit reached, retrying in {backoff:.1f}s (attempt {attempt}/{RERANK_MAX_RETRIES})...")
            time.sleep(backoff)

    # Map Cohere's results back to our chunk dicts with updated scores
    reranked = []
    for result in response.results:
        chunk = chunks[result.index].copy()
        chunk["rerank_score"] = round(result.relevance_score, 4)
        reranked.append(chunk)

    return reranked


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Main retrieve function (ties all 5 steps together)
# ─────────────────────────────────────────────────────────────────────────────
def retrieve(question: str) -> list[dict]:
    """
    The single function your app will call for every user question.

    Takes a plain English question, runs it through all 5 steps,
    and returns the top 5 most relevant ATO chunks with source URLs.

    This is what generator.py will call to get context before
    asking the LLM to generate an answer.
    """
    # Step 1 — Embed
    question_embedding = embed_question(question)

    # Step 2 — Vector search
    vector_chunks = vector_search(question_embedding)

    # Step 3 — BM25 search
    bm25_chunks = bm25_search(question)

    # Step 4 — Merge
    merged_chunks = merge_results(vector_chunks, bm25_chunks)

    # Step 5 — Re-rank
    final_chunks = rerank(question, merged_chunks)

    # Step 6 — Return top 5
    return final_chunks


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE TEST — run this file directly to test retrieval
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Test questions covering different ATO topics
    test_questions = [
        "Can I claim my laptop as a tax deduction?",
        "What is the medicare levy surcharge rate?",
        "How do I lodge my tax return online?",
    ]

    for question in test_questions:
        print("\n" + "=" * 60)
        print(f"❓ Question: {question}")
        print("=" * 60)

        chunks = retrieve(question)

        for i, chunk in enumerate(chunks, 1):
            print(f"\n📄 Result {i} — Rerank Score: {chunk['rerank_score']}")
            print(f"   Source : {chunk['source']}")
            print(f"   Preview: {chunk['text'][:200]}...")

    print("\n✅ Retriever is working correctly!")
    print("   Next step → generator.py")