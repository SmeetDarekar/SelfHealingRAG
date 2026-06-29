import ollama


context = """
The refund policy allows customers to request refunds within 15 days.
"""

answer = """
Customers can request refunds within 15 days from their purchase date.
"""

critic_prompt = f"""
You are a strict RAG evaluator.

Your task is to determine whether every statement in the answer
is directly supported by the context.

IMPORTANT:

- Only use the context.
- Do not infer missing information.
- Do not use common knowledge.
- If a phrase appears in the answer but not in the context,
  mark UNSUPPORTED.
- Being probably true is NOT enough.
- Being logically implied is NOT enough.

Context:
{context}

Answer:
{answer}

Evaluate step by step:

1. Extract each factual claim from the answer.
2. For each claim, determine whether it appears explicitly in the context.
3. If any claim lacks explicit evidence, return UNSUPPORTED.

Respond ONLY as:

DECISION: SUPPORTED

or

DECISION: UNSUPPORTED

REASON: <one sentence>
"""

response = ollama.chat(
    model="phi3:mini",
    messages=[
        {
            "role": "user",
            "content": critic_prompt
        }
    ]
)

print(response["message"]["content"])