import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Changed import here
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()

def run_ingestion(pdf_path, version="v1"):
    print(f"--- Loading {pdf_path} for {version} ---")

    loader = PyPDFLoader(pdf_path)
    raw_docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    docs = text_splitter.split_documents(raw_docs)
    print(f"Created {len(docs)} chunks.")

    # Modified: Using Google Gemini Embeddings
    # Make sure GOOGLE_API_KEY is in your .env file
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(f"Uploading to Pinecone namespace: {version}...")

    PineconeVectorStore.from_documents(
        docs,
        embeddings,
        index_name=os.getenv("PINECONE_INDEX_NAME"),
        namespace=version
    )

    print(f"Ingestion Complete for {version}!")

if __name__ == "__main__":
    # Must match GITA_NAMESPACE in .env when querying / running run_eval.py
    ns = os.getenv("INGEST_NAMESPACE", "v11")
    run_ingestion("data/The_Bhagavad_Gita.pdf", version=ns)