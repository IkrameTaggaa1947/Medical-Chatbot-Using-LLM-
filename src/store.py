# Alternative: Use ChromaDB instead of FAISS (more reliable)
# First, let's install chromadb if it's not already available
import subprocess
import sys

try:
    from langchain_chroma import Chroma
    print(" ChromaDB is available")
except ImportError:
    print("Installing ChromaDB...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "chromadb", "langchain-chroma"])
    from langchain_chroma import Chroma
    print(" ChromaDB installed and imported successfully")

# Create ChromaDB vector database from text chunks and embeddings
def create_vector_database_chroma(text_chunks, embeddings):
    """
    Create a ChromaDB vector database from text chunks using the provided embeddings
    """
    print("Creating ChromaDB vector database...")
    vector_db = Chroma.from_documents(
        documents=text_chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # database locally saved
    )
    print(f"Vector database created with {len(text_chunks)} documents")
    print("Database persisted to ./chroma_db directory")
    return vector_db

# Create the vector database using ChromaDB
vector_db = create_vector_database_chroma(text_chunk, embedding)
print(" ChromaDB vector database created successfully!")
vector_db