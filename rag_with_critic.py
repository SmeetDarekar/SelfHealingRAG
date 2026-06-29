from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import ollama


# =========================
# Load Embedding Model
# =========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# Load Vector Store
# =========================

db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model
)

# =========================
# User Question
# =========================

question = input("Enter your question: ")

# =========================
# Retrieve Context
# =========================

docs = db.similarity_search(question, k=1)

context = "\n\n".join(
    doc.page_content for doc in docs
)

# =========================
# Generate Answer
# =========================

generator_prompt = f"""
You are a helpful QA assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, respond:

"I don't have enough information in the context."

Context:
{context}

Question:
{question}

Answer:
"""

generator_response = ollama.chat(
    model="phi3:mini",
    messages=[
        {
            "role": "user",
            "content": generator_prompt
        }
    ]
)

answer = generator_response["message"]["content"]

# =========================
# Critic Evaluation
# =========================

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
2. Check whether each claim appears explicitly in the context.
3. If any claim lacks evidence, return UNSUPPORTED.

Respond ONLY with valid JSON.

Example:

{{
  "decision": "SUPPORTED",
  "reason": "All claims are supported."
}}

or

{{
  "decision": "UNSUPPORTED",
  "reason": "Answer contains unsupported claims."
}}
"""

critic_response = ollama.chat(
    model="phi3:mini",
    messages=[
        {
            "role": "user",
            "content": critic_prompt
        }
    ]
)

critic_result = critic_response["message"]["content"]

# =========================
# Display Results
# =========================

print("\n" + "=" * 60)
print("QUESTION")
print("=" * 60)
print(question)

print("\n" + "=" * 60)
print("RETRIEVED CONTEXT")
print("=" * 60)
print(context)

print("\n" + "=" * 60)
print("GENERATED ANSWER")
print("=" * 60)
print(answer)

print("\n" + "=" * 60)
print("CRITIC RESULT")
print("=" * 60)
print(critic_result)