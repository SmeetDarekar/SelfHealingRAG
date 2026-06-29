from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma


# Load document
loader = TextLoader("data/knowledge_base.txt")
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

docs = splitter.split_documents(documents)

print(f"Chunks created: {len(docs)}")

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector database
db = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="vectorstore"
)

print("Vector database created successfully.")

for i, doc in enumerate(docs):
    print(f"\nChunk {i+1}")
    print("-" * 50)
    print(doc.page_content)