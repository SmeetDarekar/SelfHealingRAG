## Works till critic and re-try
## Does not contain the query re-writer

# from typing import TypedDict

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# from langgraph.graph import StateGraph, START, END

# import ollama


# # ============================================================
# # STATE
# # ============================================================

# class GraphState(TypedDict):
#     question: str
#     context: str
#     answer: str
#     decision: str
#     retries: int


# # ============================================================
# # VECTOR DB
# # ============================================================

# embedding_model = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# db = Chroma(
#     persist_directory="vectorstore",
#     embedding_function=embedding_model
# )


# # ============================================================
# # NODE 1 : RETRIEVE
# # ============================================================

# def retrieve_node(state: GraphState):

#     print("\n[Retrieve Node]")

#     docs = db.similarity_search(
#         state["question"],
#         k=1
#     )

#     context = "\n\n".join(
#         doc.page_content for doc in docs
#     )

#     return {
#         "context": context
#     }


# # ============================================================
# # NODE 2 : GENERATE
# # ============================================================

# def generate_node(state: GraphState):

#     print(f"\n[Generate Node | Retry Count = {state['retries']}]")

#     prompt = f"""
# You are a retrieval-augmented QA assistant.

# Answer ONLY using information explicitly present in the context.

# Rules:
# - Do not add assumptions.
# - Do not use outside knowledge.
# - Do not invent details.
# - Keep the answer concise.
# - If the answer is not explicitly present, respond exactly:

# I don't have enough information in the context.

# Context:
# {state["context"]}

# Question:
# {state["question"]}

# Answer:
# """

#     response = ollama.chat(
#         model="phi3:mini",
#         messages=[
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     )

#     answer = response["message"]["content"]

#     return {
#         "answer": answer
#     }


# # ============================================================
# # NODE 3 : CRITIC
# # ============================================================

# def critic_node(state: GraphState):

#     print("\n[Critic Node]")

#     prompt = f"""
# You are a strict RAG evaluator.

# Determine whether every statement in the answer
# is explicitly supported by the context.

# Rules:
# - Use ONLY the context.
# - No assumptions.
# - No external knowledge.
# - No logical inference.
# - If any statement is unsupported,
#   return UNSUPPORTED.

# Context:
# {state["context"]}

# Answer:
# {state["answer"]}

# Respond with ONLY one word:

# SUPPORTED

# or

# UNSUPPORTED
# """

#     response = ollama.chat(
#         model="phi3:mini",
#         messages=[
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     )

#     decision = response["message"]["content"].strip().upper()

#     print("Critic Decision:", decision)

#     return {
#         "decision": decision
#     }


# # ============================================================
# # NODE 4 : RETRY
# # ============================================================

# def retry_node(state: GraphState):

#     new_retry_count = state["retries"] + 1

#     print(f"\n[Retry Node] Retry #{new_retry_count}")

#     return {
#         "retries": new_retry_count
#     }


# # ============================================================
# # ROUTER
# # ============================================================

# MAX_RETRIES = 2


# def route_after_critic(state: GraphState):

#     decision = state["decision"]

#     if decision == "SUPPORTED":

#         print("\nAnswer accepted by critic.")
#         return END

#     if state["retries"] >= MAX_RETRIES:

#         print("\nMaximum retries reached.")
#         return END

#     print("\nAnswer rejected. Retrying...")

#     return "retry"


# # ============================================================
# # GRAPH
# # ============================================================

# builder = StateGraph(GraphState)

# builder.add_node("retrieve", retrieve_node)
# builder.add_node("generate", generate_node)
# builder.add_node("critic", critic_node)
# builder.add_node("retry", retry_node)

# builder.add_edge(START, "retrieve")

# builder.add_edge("retrieve", "generate")

# builder.add_edge("generate", "critic")

# builder.add_conditional_edges(
#     "critic",
#     route_after_critic,
#     {
#         END: END,
#         "retry": "retry"
#     }
# )

# builder.add_edge("retry", "generate")

# graph = builder.compile()


# # ============================================================
# # RUN
# # ============================================================

# question = input("Enter your question: ")

# result = graph.invoke(
#     {
#         "question": question,
#         "context": "",
#         "answer": "",
#         "decision": "",
#         "retries": 0
#     }
# )

# print("\n" + "=" * 60)
# print("FINAL RESULT")
# print("=" * 60)

# print("\nQuestion:")
# print(result["question"])

# print("\nContext:")
# print(result["context"])

# print("\nAnswer:")
# print(result["answer"])

# print("\nDecision:")
# print(result["decision"])

# print("\nRetries Used:")
# print(result["retries"])





























from typing import TypedDict

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langgraph.graph import StateGraph, START, END

import ollama


# ============================================================
# STATE
# ============================================================

class GraphState(TypedDict):
    question: str
    current_query: str
    context: str
    answer: str
    decision: str
    retries: int


# ============================================================
# CONFIG
# ============================================================

MAX_RETRIES = 2

FALLBACK_RESPONSE = (
    "I don't have enough information in the context."
)


# ============================================================
# VECTOR STORE
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model
)


# ============================================================
# RETRIEVE NODE
# ============================================================

def retrieve_node(state: GraphState):

    print("\n[Retrieve Node]")
    print("Query Used:", state["current_query"])

    docs = db.similarity_search(
        state["current_query"],
        k=2
    )

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    return {
        "context": context
    }


# ============================================================
# GENERATE NODE
# ============================================================

def generate_node(state: GraphState):

    print(
        f"\n[Generate Node | Retry Count = {state['retries']}]"
    )

    prompt = f"""
You are a retrieval-augmented QA assistant.

Answer ONLY using information explicitly present
in the context.

STRICT RULES:

1. Use ONLY the context.
2. Do NOT use outside knowledge.
3. Do NOT infer missing information.
4. Do NOT guess.
5. Do NOT add assumptions.
6. Do NOT explain beyond the context.
7. Keep the answer concise.
8. If the question cannot be answered completely
   from the context, respond EXACTLY:

{FALLBACK_RESPONSE}

Context:
{state["context"]}

Question:
{state["question"]}

Answer:
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"].strip()

    # Force normalization if model adds explanation
    if FALLBACK_RESPONSE.lower() in answer.lower():
        answer = FALLBACK_RESPONSE

    return {
        "answer": answer
    }


# ============================================================
# CRITIC NODE
# ============================================================

def critic_node(state: GraphState):

    print("\n[Critic Node]")

    prompt = f"""
You are a strict fact-checking critic
for a Retrieval-Augmented Generation system.

Your task is to determine whether the answer
is fully supported by the context.

STRICT RULES:

1. Use ONLY the provided context.
2. Use the question to determine whether
   the context contains sufficient information.
3. No outside knowledge.
4. No assumptions.
5. No logical inference.
6. No guessing.

SPECIAL RULE:

If the answer is exactly:

{FALLBACK_RESPONSE}

then return SUPPORTED if the context does NOT
contain enough information to answer the question.

Question:
{state["question"]}

Context:
{state["context"]}

Answer:
{state["answer"]}

Respond with ONLY one word:

SUPPORTED

or

UNSUPPORTED
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    raw_decision = (
        response["message"]["content"]
        .strip()
        .upper()
    )

    if "UNSUPPORTED" in raw_decision:
        decision = "UNSUPPORTED"

    elif "SUPPORTED" in raw_decision:
        decision = "SUPPORTED"

    else:
        decision = "UNSUPPORTED"

    print("Critic Decision:", decision)

    return {
        "decision": decision
    }


# ============================================================
# QUERY REWRITER NODE
# ============================================================

def rewrite_query_node(state: GraphState):

    print("\n[Rewrite Query Node]")

    prompt = f"""
You are a query rewriting agent.

The previous answer was rejected by a critic.

Your task is ONLY to improve retrieval.

STRICT RULES:

1. Preserve the exact meaning.
2. Preserve the exact user intent.
3. Do NOT answer the question.
4. Do NOT add information.
5. Do NOT remove information.
6. Do NOT broaden the scope.
7. Do NOT narrow the scope.
8. Preserve ALL important entities exactly.
9. Preserve product names exactly.
10. Preserve membership levels exactly.
11. Preserve dates exactly.
12. Preserve numbers exactly.
13. Preserve qualifiers exactly.

Examples:

premium members
must remain
premium members

NOT:
top-tier subscribers

NOT:
paid members

NOT:
membership users

Output ONLY the rewritten query.

Original Question:
{state["question"]}

Previous Query:
{state["current_query"]}
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    rewritten_query = (
        response["message"]["content"]
        .strip()
        .replace('"', '')
    )

    print(
        "Rewritten Query:",
        rewritten_query
    )

    return {
        "current_query": rewritten_query,
        "retries": state["retries"] + 1
    }


# ============================================================
# ROUTER
# ============================================================

def route_after_critic(state: GraphState):

    if state["decision"] == "SUPPORTED":

        print("\nAnswer accepted by critic.")
        return END

    if state["retries"] >= MAX_RETRIES:

        print("\nMaximum retries reached.")
        return END

    print(
        "\nAnswer rejected. Rewriting query..."
    )

    return "rewrite_query"


# ============================================================
# BUILD GRAPH
# ============================================================

builder = StateGraph(GraphState)

builder.add_node(
    "retrieve",
    retrieve_node
)

builder.add_node(
    "generate",
    generate_node
)

builder.add_node(
    "critic",
    critic_node
)

builder.add_node(
    "rewrite_query",
    rewrite_query_node
)

builder.add_edge(
    START,
    "retrieve"
)

builder.add_edge(
    "retrieve",
    "generate"
)

builder.add_edge(
    "generate",
    "critic"
)

builder.add_conditional_edges(
    "critic",
    route_after_critic,
    {
        END: END,
        "rewrite_query": "rewrite_query"
    }
)

builder.add_edge(
    "rewrite_query",
    "retrieve"
)

graph = builder.compile()


# ============================================================
# RUN
# ============================================================

question = input(
    "Enter your question: "
)

result = graph.invoke(
    {
        "question": question,
        "current_query": question,
        "context": "",
        "answer": "",
        "decision": "",
        "retries": 0
    }
)

print("\n" + "=" * 70)
print("FINAL RESULT")
print("=" * 70)

print("\nQuestion:")
print(result["question"])

print("\nFinal Query Used:")
print(result["current_query"])

print("\nRetrieved Context:")
print(result["context"])

print("\nAnswer:")
print(result["answer"])

print("\nDecision:")
print(result["decision"])

print("\nRetries Used:")
print(result["retries"])