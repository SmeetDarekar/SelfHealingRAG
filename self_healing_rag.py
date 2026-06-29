"""
self_healing_rag.py
Self-Healing RAG v1.0

Architecture:
START
 -> Retrieve
 -> Retrieval Grader
 -> Generate
 -> Critic
 -> Rewrite Query (if needed)
 -> Retry / Fallback
"""

from typing import TypedDict
import ollama

from langgraph.graph import StateGraph, START, END
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "phi3:mini"
MAX_RETRIES = 2
FALLBACK_RESPONSE = "I don't have enough information in the context."

# ============================================================
# STATE
# ============================================================

class GraphState(TypedDict):
    question: str
    current_query: str
    multi_queries: list[str]
    context: str
    answer: str

    decision: str
    critic_reason: str

    retries: int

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
# HELPERS
# ============================================================

def ask_llm(prompt: str) -> str:
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"].strip()

# ============================================================
# RETRIEVE
# ============================================================

# def retrieve_node(state: GraphState):
#     print("\\n[Retrieve Node]")
#     print("Query:", state["current_query"])

#     docs = db.similarity_search(
#         state["current_query"],
#         k=2
#     )

#     context = "\\n\\n".join(doc.page_content for doc in docs)

#     return {"context": context}











# ============================================================
# MULTI QUERY GENERATOR
# ============================================================

def multi_query_node(state: GraphState):

    print("\n[Multi Query Node]")

    prompt = f"""
You are a retrieval query generator.

Original Query:
{state["current_query"]}

Generate 4 different search queries.

Rules:

1. Preserve meaning.
2. Preserve entities.
3. Preserve numbers.
4. Preserve dates.
5. Preserve membership levels.
6. Do not answer the question.
7. Focus on retrieval effectiveness.

Return ONLY the queries.

One query per line.

Example:

premium members refund policy
premium customer refunds
premium membership refund terms
premium refund benefits
"""

    response = ask_llm(prompt)

    queries = []

    for line in response.split("\n"):

        q = line.strip()

        if q:
            queries.append(q)

    # Safety fallback

    if len(queries) == 0:

        queries = [state["current_query"]]

    print("\nGenerated Queries:")

    for q in queries:
        print("-", q)

    return {
        "multi_queries": queries
    }






# ============================================================
# RETRIEVE NODE
# ============================================================

# def retrieve_node(state: GraphState):

#     print("\n[Retrieve Node]")
#     print("Query:", state["current_query"])

#     docs = db.similarity_search(
#         state["current_query"],
#         k=4
#     )

#     # ----------------------------------------
#     # Remove duplicate chunks
#     # ----------------------------------------

#     unique_chunks = []
#     seen = set()

#     for doc in docs:

#         text = doc.page_content.strip()

#         if text not in seen:
#             seen.add(text)
#             unique_chunks.append(text)

#     context = "\n\n".join(unique_chunks)

#     print(f"Retrieved {len(unique_chunks)} unique chunks")

#     return {
#         "context": context
#     }

# ============================================================
# RETRIEVE NODE
# ============================================================

def retrieve_node(state: GraphState):

    print("\n[Retrieve Node]")

    all_docs = []

    for query in state["multi_queries"]:

        print("Searching:", query)

        docs = db.similarity_search(
            query,
            k=3
        )

        all_docs.extend(docs)

    # ---------------------------------------
    # Remove duplicate chunks
    # ---------------------------------------

    unique_chunks = []
    seen = set()

    for doc in all_docs:

        text = doc.page_content.strip()

        if text not in seen:

            seen.add(text)
            unique_chunks.append(text)

    context = "\n\n".join(unique_chunks)

    print(
        f"Retrieved {len(unique_chunks)} unique chunks"
    )

    return {
        "context": context
    }

# ============================================================
# RETRIEVAL GRADER
# ============================================================

def route_after_retrieval_grader(state: GraphState):

    print("\\n[Retrieval Grader Node]")

    prompt = f"""
You are a strict retrieval evaluator.

Question:
{state["question"]}

Context:
{state["context"]}

Instructions:

1. Identify the key information requested.
2. Check whether ALL required information
   appears explicitly in the context.
3. If even one required detail is missing,
   return NOT_ENOUGH.
4. Do not use inference.
5. Do not use common knowledge.

Example:

Question:
What is the refund policy for premium members?

Context:
Customers can request refunds within 15 days.
Premium customers receive priority support.

Result:
NOT_ENOUGH

Reason:
There is no premium-specific refund policy.

Return ONLY:

ENOUGH

or

NOT_ENOUGH
"""

    result = ask_llm(prompt).upper()

    if "NOT_ENOUGH" in result:
        decision = "NOT_ENOUGH"
    elif "ENOUGH" in result:
        decision = "ENOUGH"
    else:
        decision = "NOT_ENOUGH"

    print("Retrieval Decision:", decision)

    return {"retrieval_decision": decision}

# ============================================================
# GENERATE
# ============================================================

def generate_node(state: GraphState):

    print(f"\\n[Generate Node | Retry={state['retries']}]")

    prompt = f"""
You are a retrieval-augmented QA assistant.

STRICT RULES:
1. Use ONLY the context.
2. No external knowledge.
3. No assumptions.
4. No inference.
5. No guessing.
6. If answer is not explicitly present, return exactly:

{FALLBACK_RESPONSE}

Context:
{state["context"]}

Question:
{state["question"]}

Answer:
"""

    answer = ask_llm(prompt)

    if FALLBACK_RESPONSE.lower() in answer.lower():
        answer = FALLBACK_RESPONSE

    return {"answer": answer}

# ============================================================
# CRITIC
# ============================================================

# def critic_node(state: GraphState):

#     print("\\n[Critic Node]")

#     prompt = f"""
# You are a strict RAG critic.

# Question:
# {state["question"]}

# Context:
# {state["context"]}

# Answer:
# {state["answer"]}

# Rules:
# - Use ONLY the context.
# - No assumptions.
# - No external knowledge.
# - If any answer statement lacks support -> UNSUPPORTED.

# Special Rule:
# If answer equals:
# {FALLBACK_RESPONSE}

# Then return SUPPORTED if the context does not contain
# enough information to answer the question.

# Return ONLY:

# SUPPORTED

# or

# UNSUPPORTED
# """

#     result = ask_llm(prompt).upper()

#     if "UNSUPPORTED" in result:
#         decision = "UNSUPPORTED"
#     elif "SUPPORTED" in result:
#         decision = "SUPPORTED"
#     else:
#         decision = "UNSUPPORTED"

#     print("Critic Decision:", decision)

#     return {"decision": decision}

# # ============================================================
# # REWRITE QUERY
# # ============================================================
def rewrite_query_node(state: GraphState):

    print("\n[Rewrite Query Node]")

    prompt = f"""
You are a retrieval query optimization agent.

Original Question:
{state["question"]}

Current Query:
{state["current_query"]}

Critic Feedback:
{state["critic_reason"]}

Your goal:

Generate a better search query that helps retrieve
information missing from the previous attempt.

STRICT RULES:

1. Preserve original intent.
2. Preserve all entities.
3. Preserve dates.
4. Preserve numbers.
5. Preserve product names.
6. Preserve membership levels.
7. Do NOT answer the question.
8. Do NOT invent facts.
9. Output only keywords.
10. Output between 3 and 8 words.

Examples:

premium members refund policy

refund benefits premium customers

premium customer refund terms

Output ONLY the improved query.
"""

    rewritten_query = ask_llm(prompt)

    rewritten_query = (
        rewritten_query
        .replace('"', '')
        .strip()
    )

    print("Rewritten Query:", rewritten_query)

    return {
        "current_query": rewritten_query,
        "retries": state["retries"] + 1
    }

import json


def critic_node(state: GraphState):

    print("\n[Critic Node]")

    prompt = f"""
You are a strict RAG critic.

Question:
{state["question"]}

Context:
{state["context"]}

Answer:
{state["answer"]}

Your task:

1. Check every statement in the answer.
2. Verify it appears explicitly in the context.
3. Use ONLY the context.
4. No assumptions.
5. No external knowledge.
6. No logical inference.

SPECIAL RULE:

If the answer is:

I don't have enough information in the context.

Then:

SUPPORTED
if the context truly lacks information.

Return ONLY valid JSON.

Example:

{{
    "decision": "SUPPORTED",
    "reason": "All answer claims are grounded in the context."
}}

or

{{
    "decision": "UNSUPPORTED",
    "reason": "The answer mentions premium refund benefits which do not appear in the context."
}}
"""

    response = ask_llm(prompt)

    try:

        result = json.loads(response)

        decision = result.get(
            "decision",
            "UNSUPPORTED"
        ).upper()

        reason = result.get(
            "reason",
            "No reason provided."
        )

    except:

        decision = "UNSUPPORTED"
        reason = "Critic returned invalid JSON."

    print("Critic Decision:", decision)
    print("Reason:", reason)

    return {
        "decision": decision,
        "critic_reason": reason
    }


# ============================================================
# FALLBACK
# ============================================================

def fallback_node(state: GraphState):

    print("\\n[Fallback Node]")

    return {
        "answer": FALLBACK_RESPONSE,
        "decision": "SUPPORTED"
    }

# ============================================================
# ROUTERS
# ============================================================

def route_after_retrieval_grader(state: GraphState):

    if state["retrieval_decision"] == "ENOUGH":
        return "generate"

    if state["retries"] >= MAX_RETRIES:
        return "fallback"

    return "rewrite_query"

def route_after_critic(state: GraphState):

    if state["decision"] == "SUPPORTED":

        print("\nAnswer accepted.")
        return END

    if state["retries"] >= MAX_RETRIES:

        print("\nMaximum retries reached.")
        return "fallback"

    print("\nAnswer rejected. Rewriting query...")

    return "rewrite_query"

# ============================================================
# GRAPH
# ============================================================

# builder = StateGraph(GraphState)

# builder.add_node("retrieve", retrieve_node)
# builder.add_node("retrieval_grader", route_after_retrieval_grader())
# builder.add_node("generate", generate_node)
# builder.add_node("critic", critic_node)
# builder.add_node("rewrite_query", rewrite_query_node)
# builder.add_node("fallback", fallback_node)

# builder.add_edge(START, "retrieve")
# builder.add_edge("retrieve", "retrieval_grader")

# builder.add_conditional_edges(
#     "retrieval_grader",
#     route_after_retrieval_grader,
#     {
#         "generate": "generate",
#         "rewrite_query": "rewrite_query",
#         "fallback": "fallback"
#     }
# )

# builder.add_edge("generate", "critic")

# builder.add_conditional_edges(
#     "critic",
#     route_after_critic,
#     {
#         END: END,
#         "rewrite_query": "rewrite_query",
#         "fallback": "fallback"
#     }
# )

# builder.add_edge("rewrite_query", "retrieve")
# builder.add_edge("fallback", END)

# graph = builder.compile()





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

builder.add_node(
    "fallback",
    fallback_node
)

builder.add_edge(
    START,
    "multi_query"
)

builder.add_edge(
    "multi_query",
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
        "rewrite_query": "rewrite_query",
        "fallback": "fallback"
    }
)

builder.add_node(
    "multi_query",
    multi_query_node
)

# builder.add_edge(
#     "rewrite_query",
#     "retrieve"
# )


builder.add_edge(
    "rewrite_query",
    "multi_query"
)

builder.add_edge(
    "fallback",
    END
)

graph = builder.compile()

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    question = input("Enter your question: ")

    result = graph.invoke({
        "question": question,
        "current_query": question,
        "multi_queries": [],
        "context": "",
        "answer": "",
        "decision": "",
        "critic_reason": "",
        "retries": 0
    })

    print("\\n" + "=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    for key, value in result.items():
        print(f"\\n{key}:")
        print(value)
