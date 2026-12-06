from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


BASE_DIR = Path(__file__).resolve().parent
FAISS_PATH = BASE_DIR / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def main():

    print("=" * 60)
    print("FAISS VECTOR DATABASE VERIFICATION")
    print("=" * 60)

    # Step 1: Verify that both index files exist
    print("\n[1/5] Checking database files...")

    for filename in ["index.faiss", "index.pkl"]:

        file_path = FAISS_PATH / filename

        if not file_path.is_file():
            raise FileNotFoundError(f"Missing file: {filename}")

        print(f"Found: {filename}")

    # Step 2: Initialize the same embedding model
    print("\n[2/5] Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print(f"Embedding model: {EMBEDDING_MODEL}")

    # Step 3: Load the locally saved vector database
    print("\n[3/5] Loading saved FAISS database...")

    vectorstore = FAISS.load_local(
        str(FAISS_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("Database loaded successfully")
    print(f"Total indexed vectors: {vectorstore.index.ntotal}")
    print(f"Database vector dimensions: {vectorstore.index.d}")

    # Step 4: Verify embedding compatibility
    print("\n[4/5] Verifying embedding compatibility...")

    query = "What is feature engineering?"

    query_vector = embeddings.embed_query(query)

    print(f"Query embedding dimensions: {len(query_vector)}")

    if len(query_vector) != vectorstore.index.d:
        raise ValueError("Embedding dimension mismatch")

    print("Embedding dimensions are compatible")

    # Step 5: Test similarity search
    print("\n[5/5] Performing similarity search...")

    results = vectorstore.similarity_search(query, k=3)

    if not results:
        raise ValueError("No documents retrieved")

    print(f"\nQuery: {query}")
    print(f"Retrieved chunks: {len(results)}")

    for i, doc in enumerate(results, start=1):

        print(f"\n--- Retrieved Chunk {i} ---")

        print(f"Source: {doc.metadata.get('source')}")
        print(f"Page: {doc.metadata.get('page', 0) + 1}")
        print(f"Chunk ID: {doc.metadata.get('chunk_id')}")

        print("\nContent:")
        print(doc.page_content)

    print("\n" + "=" * 60)
    print("VECTOR DATABASE VERIFICATION SUCCESSFUL")
    print("=" * 60)


if __name__ == "__main__":
    main()