"""
generator.py — ATO RAG Answer Generator
========================================
Takes a user question + top 5 retrieved chunks
and generates a cited, grounded answer using GPT-4o-mini.

Steps:
  Step 1 — Build a prompt (question + chunks)
  Step 2 — Send to GPT-4o-mini
  Step 3 — Return answer with citations
  Step 4 — Refuse if chunks don't support an answer

Run standalone to test:
  python generator.py
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
from retriever import retrieve

# ── Load API keys ─────────────────────────────────────────────────────────────
load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Config ────────────────────────────────────────────────────────────────────
# gpt-4o-mini is the sweet spot for this use case:
# - Much cheaper than gpt-4o  (~$0.00015 per 1K input tokens)
# - Fast response times
# - More than capable enough for tax Q&A with retrieved context
LLM_MODEL       = "gpt-4o-mini"
MAX_TOKENS      = 800   # enough for a thorough but concise tax answer
TEMPERATURE     = 0     # 0 = fully deterministic, no randomness
                        # critical for tax advice — we want consistent answers


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Build the prompt
# ─────────────────────────────────────────────────────────────────────────────
def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """
    Constructs the messages we send to GPT-4o-mini.

    There are two parts to every LLM conversation:
      1. System prompt — tells the LLM WHO it is and HOW to behave
         This is set once and never changes between questions.

      2. User message — the actual question + retrieved context
         This changes every time a user asks something.

    The system prompt is where we enforce our three non-negotiable rules:
      - Only answer from the provided context (no hallucination)
      - Always cite the source URL for every claim
      - Refuse clearly if the context doesn't support an answer

    Why TEMPERATURE = 0?
    Tax information must be precise and consistent. If a user asks the
    same question twice, they should get the same answer. Temperature 0
    removes all randomness from the LLM's output.
    """

    # ── System prompt — the LLM's instructions ────────────────────────────────
    system_prompt = """You are an Australian tax assistant that helps individuals 
understand their tax obligations and entitlements based on official ATO 
(Australian Taxation Office) information.

STRICT RULES YOU MUST FOLLOW:

1. ONLY use information from the provided ATO context below to answer.
   Never use your own training knowledge about tax — it may be outdated.

2. ALWAYS cite your sources. After every claim or piece of information,
   add the source URL in brackets like this: [Source: https://ato.gov.au/...]

3. If the provided context does NOT contain enough information to answer
   the question confidently, respond EXACTLY with:
   "I cannot find specific information about this in the ATO documents 
   I have access to. Please visit ato.gov.au directly or consult a 
   registered tax agent for accurate advice."

4. NEVER make up numbers, rates, thresholds, or dates.
   If you are unsure, say so and direct the user to ato.gov.au.

5. Always end your response with this disclaimer:
   "⚠️ This information is for general guidance only and is not financial 
   or tax advice. Please consult a registered tax agent for advice specific 
   to your situation."

FORMAT YOUR ANSWER AS:
- Start with a direct, clear answer to the question
- Then provide supporting details with citations
- Use simple plain English — avoid jargon where possible
- Keep the answer concise but complete"""

    # ── Format the retrieved chunks into readable context ─────────────────────
    # We number each chunk and include its source URL so the LLM
    # knows exactly which URL to cite for each piece of information.
    context_blocks = []
    for i, chunk in enumerate(chunks, 1):
        context_blocks.append(
            f"[Context {i}]\n"
            f"Source: {chunk['source']}\n"
            f"Content: {chunk['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    # ── User message — question + context ────────────────────────────────────
    user_message = f"""Please answer this tax question using ONLY the ATO context provided below.

QUESTION: {question}

ATO CONTEXT:
{context_text}

Remember: Only use information from the context above. Always cite sources."""

    # Return in OpenAI's required messages format
    return [
        {"role": "system",  "content": system_prompt},
        {"role": "user",    "content": user_message}
    ]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 + 3 + 4 — Send to LLM and get cited answer
# ─────────────────────────────────────────────────────────────────────────────
def generate_answer(question: str, chunks: list[dict]) -> dict:
    """
    Sends the prompt to GPT-4o-mini and returns a structured response.

    Returns a dict with:
      answer   — the LLM's response text (with citations + disclaimer)
      sources  — list of unique source URLs used (for UI display)
      question — the original question (for logging/display)
      chunks   — the chunks that were used (for debugging)

    Why return sources separately?
    The Streamlit UI will display clickable source links below the answer
    so users can verify every claim directly on the ATO website.
    """
    # Step 1 — Build the prompt
    messages = build_prompt(question, chunks)

    # Step 2 — Send to GPT-4o-mini
    response = openai_client.chat.completions.create(
        model       = LLM_MODEL,
        messages    = messages,
        max_tokens  = MAX_TOKENS,
        temperature = TEMPERATURE
    )

    # Step 3 — Extract the answer text
    answer = response.choices[0].message.content

    # Step 4 — Collect unique source URLs for display
    # We deduplicate so the same URL doesn't appear twice in the sources list
    sources = list(dict.fromkeys(chunk["source"] for chunk in chunks))

    return {
        "question": question,
        "answer":   answer,
        "sources":  sources,
        "chunks":   chunks,
        "model":    LLM_MODEL,
        "tokens":   response.usage.total_tokens
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTION — what app.py will call
# ─────────────────────────────────────────────────────────────────────────────
def ask(question: str) -> dict:
    """
    The single function your Streamlit app will call.

    Full pipeline:
      1. retrieve() finds the top 5 relevant ATO chunks
      2. generate_answer() builds prompt + calls GPT-4o-mini
      3. Returns structured response with answer + sources

    Usage in app.py:
      from generator import ask
      result = ask("Can I claim my laptop?")
      print(result["answer"])
      print(result["sources"])
    """
    # Get top 5 chunks from retriever
    chunks = retrieve(question)

    # Generate cited answer
    result = generate_answer(question, chunks)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    test_questions = [
        "Can I claim my laptop as a tax deduction?",
        "What is the medicare levy surcharge rate for 2024?",
        "How do I lodge my tax return online?",
    ]

    for question in test_questions:
        print("\n" + "=" * 60)
        print(f"❓ {question}")
        print("=" * 60)

        result = ask(question)

        print(f"\n💬 Answer:\n{result['answer']}")
        print(f"\n📎 Sources used ({len(result['sources'])}):")
        for src in result["sources"]:
            print(f"   → {src}")
        print(f"\n🔢 Tokens used: {result['tokens']}")

    print("\n✅ Generator working correctly!")
    print("   Next step → app.py (Streamlit UI)")