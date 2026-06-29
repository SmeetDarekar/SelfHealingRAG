from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

import ollama


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model
)

query = input("Enter your question: ")

# Retrieve relevant chunks
docs = db.similarity_search(query, k=1)
   
context = "\n\n".join(
    [doc.page_content for doc in docs]
)

print("\nRetrieved Context:\n")
print(context)

prompt = f"""
You are a helpful QA assistant.

Answer ONLY using the provided context.

If the answer is not present in the context, say:

"I don't have enough information in the context."

Context:
{context}

Question:
{query}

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

answer = response["message"]["content"]

print("\nAnswer:\n")
print(answer)