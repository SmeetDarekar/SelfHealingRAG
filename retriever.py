from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Same embedding model used during ingestion
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing vector store
db = Chroma(
    persist_directory="vectorstore",
    embedding_function=embedding_model
)

# Create retriever
retriever = db.as_retriever(search_kwargs={"k": 2})

query = input("Enter your question: ")

results = db.similarity_search_with_score(
    query,
    k=2
)

print("\nRetrieved Chunks:\n")

for i, (doc, score) in enumerate(results, start=1):
    print(f"\n--- Chunk {i} ---")
    print(f"Score: {score}")
    print(doc.page_content)