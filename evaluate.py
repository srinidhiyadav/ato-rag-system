"""
evaluate.py — RAG Quality Evaluation with RAGAS
=================================================
Runs your golden Q&A dataset through the full RAG pipeline
and measures quality using RAGAS metrics.

Metrics measured:
  - Faithfulness     : Are answers grounded in retrieved chunks?
  - Answer Relevancy : Do answers actually address the question?

CI Gate:
  - If any metric drops below PASS_THRESHOLD (0.75) → exit code 1
  - This causes CI/CD pipeline to fail and block the change

Run: python evaluate.py
"""

import os
import sys
import json
from dotenv import load_dotenv
from retriever import retrieve

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
GOLDEN_QA_FILE  = "golden_qa.json"
PASS_THRESHOLD  = 0.75   # minimum acceptable score (0.0 to 1.0)
                          # below this → evaluation fails → CI blocks merge


# ── Load golden Q&A dataset ───────────────────────────────────────────────────
def load_golden_qa(filepath: str) -> list[dict]:
    if not os.path.exists(filepath):
        print(f"❌ Golden Q&A file not found: {filepath}")
        sys.exit(1)
    with open(filepath, "r") as f:
        data = json.load(f)
    print(f"📋 Loaded {len(data)} golden Q&A pairs")
    return data


# ── Run RAG pipeline on each question ────────────────────────────────────────
def run_pipeline(golden_qa: list[dict]) -> list[dict]:
    """
    For each golden Q&A pair, runs the full RAG retrieval
    and collects what the system actually retrieved.

    We collect:
      question        — original question
      ground_truth    — your verified correct answer
      retrieved_context — what our system actually found
      source          — the expected source URL
    """
    print("\n🔍 Running RAG pipeline on all questions...\n")
    results = []

    for i, qa in enumerate(golden_qa, 1):
        question = qa["question"]
        print(f"  [{i}/{len(golden_qa)}] {question[:60]}...")

        # Run retrieval — get top 5 chunks
        chunks = retrieve(question)

        # Collect all retrieved text as context
        retrieved_context = [chunk["text"] for chunk in chunks]
        retrieved_sources = [chunk["source"] for chunk in chunks]

        results.append({
            "question":          question,
            "ground_truth":      qa["answer"],
            "contexts":          retrieved_context,
            "expected_source":   qa["source"],
            "retrieved_sources": retrieved_sources,
        })

    return results


# ── Score Faithfulness manually ───────────────────────────────────────────────
def score_faithfulness(results: list[dict]) -> float:
    """
    Faithfulness measures: are the key claims in the ground truth answer
    present in the retrieved context?

    We use a simple but effective approach:
    For each Q&A pair, check what percentage of key sentences from the
    ground truth answer can be found (approximately) in the retrieved chunks.

    A score of 1.0 = all claims are grounded in retrieved context
    A score of 0.0 = none of the claims appear in retrieved context

    For production, swap this with RAGAS faithfulness which uses an
    LLM to do more nuanced claim-level checking.
    """
    scores = []

    for result in results:
        ground_truth = result["ground_truth"].lower()
        context_blob = " ".join(result["contexts"]).lower()

        # Extract key phrases from the ground truth (split by sentence)
        sentences = [s.strip() for s in ground_truth.split(".") if len(s.strip()) > 20]

        if not sentences:
            scores.append(0.0)
            continue

        # Check what fraction of ground truth sentences have overlap with context
        grounded = 0
        for sentence in sentences:
            # Check if key words from this sentence appear in the retrieved context
            words = [w for w in sentence.split() if len(w) > 4]  # skip short words
            if not words:
                continue
            matches = sum(1 for word in words if word in context_blob)
            overlap = matches / len(words)
            if overlap >= 0.5:  # at least 50% of key words present in context
                grounded += 1

        score = grounded / len(sentences)
        scores.append(score)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# ── Score Answer Relevancy ────────────────────────────────────────────────────
def score_answer_relevancy(results: list[dict]) -> float:
    """
    Answer Relevancy measures: does the retrieved context
    actually contain information relevant to the question?

    We check whether key terms from the question appear
    in the retrieved chunks — a proxy for relevancy.

    Score of 1.0 = retrieved context is highly relevant to question
    Score of 0.0 = retrieved context is completely off-topic
    """
    scores = []

    for result in results:
        question    = result["question"].lower()
        context_blob = " ".join(result["contexts"]).lower()

        # Key words from the question (skip common words)
        stopwords = {"what", "when", "where", "which", "who", "how",
                     "can", "does", "is", "are", "the", "a", "an",
                     "in", "on", "at", "to", "for", "of", "and", "my",
                     "i", "do", "be", "as", "it"}

        question_words = [
            w.strip("?.,") for w in question.split()
            if w.strip("?.,") not in stopwords and len(w) > 3
        ]

        if not question_words:
            scores.append(0.5)
            continue

        matches = sum(1 for word in question_words if word in context_blob)
        score   = matches / len(question_words)
        scores.append(min(score, 1.0))

    return round(sum(scores) / len(scores), 4) if scores else 0.0


# ── Score Source Coverage ─────────────────────────────────────────────────────
def score_source_coverage(results: list[dict]) -> float:
    """
    Source Coverage measures: did our retriever find the expected
    ATO source page for each question?

    This is unique to our ATO RAG system — we know exactly which
    page each answer should come from. If our retriever finds the
    right page, that's a strong signal the system is working correctly.
    """
    hits = 0
    for result in results:
        expected = result["expected_source"]
        retrieved = result["retrieved_sources"]
        # Check if the expected source domain appears in any retrieved source
        expected_path = "/".join(expected.split("/")[3:5])  # get first 2 path segments
        if any(expected_path in src for src in retrieved):
            hits += 1

    return round(hits / len(results), 4) if results else 0.0


# ── Print Results Table ───────────────────────────────────────────────────────
def print_results(results: list[dict], faithfulness: float,
                  relevancy: float, coverage: float):
    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS")
    print("=" * 65)

    # Per-question results
    print(f"\n  {'#':<4} {'Question':<45} {'Srcs'}")
    print(f"  {'-'*4} {'-'*45} {'-'*4}")
    for i, r in enumerate(results, 1):
        q_short = r["question"][:43] + ".." if len(r["question"]) > 43 else r["question"]
        src_hit = "✅" if any(
            "/".join(r["expected_source"].split("/")[3:5]) in s
            for s in r["retrieved_sources"]
        ) else "❌"
        print(f"  {i:<4} {q_short:<45} {src_hit}")

    # Overall scores
    print(f"\n  {'─'*55}")
    print(f"  📊 METRIC SCORES")
    print(f"  {'─'*55}")

    def score_line(name, score):
        bar_filled = int(score * 20)
        bar = "█" * bar_filled + "░" * (20 - bar_filled)
        status = "✅ PASS" if score >= PASS_THRESHOLD else "❌ FAIL"
        print(f"  {name:<22} {score:.2f}  [{bar}]  {status}")

    score_line("Faithfulness",     faithfulness)
    score_line("Answer Relevancy", relevancy)
    score_line("Source Coverage",  coverage)

    avg = (faithfulness + relevancy + coverage) / 3
    print(f"  {'─'*55}")
    score_line("OVERALL AVERAGE",  avg)
    print(f"  {'─'*55}")
    print(f"  Pass threshold: {PASS_THRESHOLD}")


# ── CI Gate ───────────────────────────────────────────────────────────────────
def ci_gate(faithfulness: float, relevancy: float, coverage: float):
    """
    This is the CI/CD gate — the build fails if quality drops below threshold.

    In a real CI pipeline (GitHub Actions, etc.), this script is run
    automatically on every pull request. If it exits with code 1,
    the PR cannot be merged until quality is restored.

    This is exactly what the YouTube video described as
    'regression gating' — protecting your system from quality degradation.
    """
    failed_metrics = []

    if faithfulness < PASS_THRESHOLD:
        failed_metrics.append(f"Faithfulness ({faithfulness:.2f} < {PASS_THRESHOLD})")
    if relevancy < PASS_THRESHOLD:
        failed_metrics.append(f"Answer Relevancy ({relevancy:.2f} < {PASS_THRESHOLD})")
    if coverage < PASS_THRESHOLD:
        failed_metrics.append(f"Source Coverage ({coverage:.2f} < {PASS_THRESHOLD})")

    print("\n" + "=" * 65)
    if failed_metrics:
        print("  ❌ CI GATE FAILED — Quality below threshold!")
        print(f"  Failed metrics:")
        for m in failed_metrics:
            print(f"    • {m}")
        print("\n  This change should NOT be merged until quality is restored.")
        print("=" * 65 + "\n")
        sys.exit(1)  # exit code 1 = CI pipeline marks build as FAILED
    else:
        print("  ✅ CI GATE PASSED — All metrics above threshold!")
        print("  This change is safe to merge.")
        print("=" * 65 + "\n")
        sys.exit(0)  # exit code 0 = CI pipeline marks build as PASSED


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 65)
    print("  ATO RAG — Quality Evaluation")
    print(f"  Pass threshold : {PASS_THRESHOLD}")
    print("=" * 65)

    # Load golden Q&A pairs
    golden_qa = load_golden_qa(GOLDEN_QA_FILE)

    # Run RAG pipeline on all questions
    results = run_pipeline(golden_qa)

    # Score all three metrics
    print("\n📐 Calculating scores...")
    faithfulness = score_faithfulness(results)
    relevancy    = score_answer_relevancy(results)
    coverage     = score_source_coverage(results)

    # Print full results table
    print_results(results, faithfulness, relevancy, coverage)

    # CI gate — exits with 0 (pass) or 1 (fail)
    ci_gate(faithfulness, relevancy, coverage)


if __name__ == "__main__":
    main()
