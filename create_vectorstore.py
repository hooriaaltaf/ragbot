from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Project configuration
BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "feature_engineering.pdf"
FAISS_PATH = BASE_DIR / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def main():

    print("=" * 60)
    print("FAISS VECTOR DATABASE CREATION")
    print("=" * 60)

    # Step 1: Load the PDF
    print("\n[1/6] Loading PDF document...")

    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    loader = PyPDFLoader(str(PDF_PATH), mode="page")
    documents = loader.load()

    print(f"PDF loaded successfully: {PDF_PATH.name}")
    print(f"Total pages: {len(documents)}")

    # Use portable source metadata instead of local absolute paths
    for doc in documents:
        doc.metadata["source"] = "data/feature_engineering.pdf"

    # Step 2: Split documents into chunks
    print("\n[2/6] Splitting document into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks were generated")

    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")
    print(f"Total chunks: {len(chunks)}")

    # Assign a unique ID to each chunk
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    # Step 3: Initialize embedding model
    print("\n[3/6] Initializing embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("Processing device: CPU")

    # Step 4: Generate embeddings
    print("\n[4/6] Generating embeddings...")

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    print(f"Total embeddings generated: {len(vectors)}")
    print(f"Embedding dimensions: {len(vectors[0])}")

    # Step 5: Create FAISS vector database
    print("\n[5/6] Creating FAISS vector database...")

    text_embeddings = list(zip(texts, vectors))
    metadatas = [chunk.metadata for chunk in chunks]

    vectorstore = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embeddings,
        metadatas=metadatas
    )

    print("FAISS vector database created successfully")
    print(f"Total indexed vectors: {vectorstore.index.ntotal}")
    print(f"Vector dimensions: {vectorstore.index.d}")

    # Step 6: Save the vector database locally
    print("\n[6/6] Saving vector database...")

    vectorstore.save_local(str(FAISS_PATH))

    print(f"Database saved to: {FAISS_PATH}")

    # Verify generated files
    print("\n" + "=" * 60)
    print("GENERATED FILES")
    print("=" * 60)

    for filename in ["index.faiss", "index.pkl"]:

        file_path = FAISS_PATH / filename

        if not file_path.is_file():
            raise FileNotFoundError(f"Missing file: {filename}")

        size_kb = file_path.stat().st_size / 1024

        print(f"{filename}: {size_kb:.2f} KB")

    print("\n" + "=" * 60)
    print("VECTOR DATABASE CREATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()