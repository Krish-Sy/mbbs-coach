import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from chunking import get_markdown_files, chunk_markdown_files

def main():
    print("Loading markdown files and generating chunks...")
    files = get_markdown_files()
    
    if not files:
        print("No markdown files found!")
        return
        
    documents = chunk_markdown_files(files)
    print(f"\nGenerated {len(documents)} total chunks.")
    
    # We use a fast, highly-rated local embedding model from HuggingFace
    # BAAI/bge-large-en-v1.5 is excellent for RAG and runs very quickly on CPU/GPU.
    model_name = "BAAI/bge-large-en-v1.5"
    print(f"Initializing local HuggingFace embeddings ({model_name})...")
    print("This will download the model to your machine if it's the first time running.")
    
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    
    # Path where the local database will be saved
    persist_directory = "./chroma_db"
    
    print(f"Embedding {len(documents)} chunks and saving to {persist_directory}...")
    print("This might take a few minutes using your local processor. Please wait...")
    
    # Create the vector database and add all documents
    # Note: For massive datasets you'd want to batch this, but Chroma handles 13k chunks 
    # relatively well. We use from_documents to ingest everything.
    db = Chroma.from_documents(
        documents=documents, 
        embedding=embeddings, 
        persist_directory=persist_directory
    )
    
    print("\nSuccessfully vectorized and saved to the database!")
    
    # Quick sanity check query
    print("\nRunning a quick test query locally:")
    query = "What is the anatomical position?"
    results = db.similarity_search(query, k=1)
    
    if results:
        print(f"\nQ: {query}")
        print(f"Top Source: {results[0].metadata.get('source', 'Unknown')}")
        print(f"Excerpt: {results[0].page_content[:200]}...")

if __name__ == "__main__":
    main()
