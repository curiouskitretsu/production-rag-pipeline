import time
from google import genai
from google.genai import types

from app.core.config import settings
from app.services.retriever import search_docs

_genai_client = genai.Client(api_key=settings.GEMINI_API_KEY)

SYSTEM_PROMPT = """You are a strict enterprise document assistant.
Rules:
1. Answer the user's question ONLY using the provided Context Chunks below.
2. Cite the exact source and page number in brackets like [filename.pdf, p. 2] after every factual claim.
3. If the provided context does not contain enough information to answer the question, reply EXACTLY with:
"I do not have enough information in the provided documents to answer this question."
4. Never use outside knowledge or guess."""


def ask_rag(
    question: str,
    user_role: str = "intern",
    use_hybrid: bool = True,
    use_reranker: bool = True,
) -> dict:
    start_time = time.perf_counter()

    chunks = search_docs(
        query=question,
        user_role=user_role,
        top_k=5,
        use_hybrid=use_hybrid,
        use_reranker=use_reranker,
    )

    if not chunks:
        return {
            "answer": "I do not have enough information in the provided documents to answer this question.",
            "citations": [],
            "retrieved_contexts": [],
            "latency_seconds": round(time.perf_counter() - start_time, 3),
        }

    # Format chunks clearly so the LLM can cite them accurately
    context_block = "\n\n".join(
        f"[{c['source']}, p. {c['page']}]\n{c['text']}"
        for c in chunks
    )

    response = _genai_client.models.generate_content(
        model=settings.LLM_MODEL,
        contents=f"Context Chunks:\n{context_block}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,  # Deterministic output to minimize hallucinations
        ),
    )

    citations = list({f"{c['source']} (p. {c['page']})" for c in chunks})
    latency = round(time.perf_counter() - start_time, 3)

    return {
        "answer": response.text,
        "citations": citations,
        "retrieved_contexts": [c["text"] for c in chunks],
        "latency_seconds": latency,
    }


if __name__ == "__main__":
    print("\n--- TEST 1: Public Question (as intern) ---")
    res1 = ask_rag("What is power and politics?", user_role="intern")
    print(f"Answer: {res1['answer']}\nCitations: {res1['citations']}\nLatency: {res1['latency_seconds']}s")

    print("\n--- TEST 2: HR-Only Question (as intern -> SHOULD REFUSE) ---")
    res2 = ask_rag("Give me a practice question about ANOVA or t-test", user_role="intern")
    print(f"Answer: {res2['answer']}\nLatency: {res2['latency_seconds']}s")

    print("\n--- TEST 3: HR-Only Question (as hr -> SHOULD ANSWER) ---")
    res3 = ask_rag("Give me a practice question about ANOVA or t-test", user_role="hr")
    print(f"Answer: {res3['answer']}\nCitations: {res3['citations']}\nLatency: {res3['latency_seconds']}s")

    print("\n--- TEST 4: Off-Topic Question (SHOULD REFUSE) ---")
    res4 = ask_rag("Who won the 2024 NBA Finals?", user_role="hr")
    print(f"Answer: {res4['answer']}\nLatency: {res4['latency_seconds']}s")