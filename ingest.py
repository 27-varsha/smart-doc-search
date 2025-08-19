import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from dotenv import load_dotenv
 
load_dotenv()  # Load QDRANT_API_KEY and QDRANT_URL from .env
 
COLLECTION_NAME = "my_collection"
 
# Step 1: Load text documents
def load_docs(folder_path):
    documents = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            # Corrected line: Pass encoding directly
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())
    return documents
 
# Step 2: Split into chunks by paragraphs
def split_docs(documents, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],  # prioritize splitting on paragraphs
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)

 
# Step 3: Ingest into Qdrant
def ingest():
    print("📄 Loading documents...")
    documents = load_docs("data/")
   
    print("✂️ Splitting into chunks...")
    chunks = split_docs(documents)
   
    print("🔍 Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
 
    print("🚀 Connecting to Qdrant...")
    client = QdrantClient(
        url=os.getenv("url"),
        api_key=os.getenv("api")
    )
 
    print("📦 Creating collection (if not exists)...")
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
 
    print("📥 Uploading to Qdrant...")
    # Initialize Qdrant vector store and then add documents
    qdrant_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )
    qdrant_store.add_documents(chunks)
 
    print("✅ Ingestion complete!")
 
# Run the ingestion
if __name__ == "__main__":
    ingest()