from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the PDF
pdf_path = Path(__file__).resolve().parent / "data" / "feature_engineering.pdf"

loader = PyPDFLoader(str(pdf_path), mode="page")
documents = loader.load()

print("=" * 60)
print("DOCUMENT CHUNKING TEST")
print("=" * 60)

print(f"Filename: {pdf_path.name}")
print(f"Total PDF pages: {len(documents)}")
print(f"Total characters: {sum(len(doc.page_content) for doc in documents)}")


# Experiment with different chunk sizes and overlaps
configurations = [
    (300, 50),
    (500, 0),
    (500, 50),
    (500, 100),
    (1000, 200)
]

print("\n" + "=" * 60)
print("CHUNKING EXPERIMENTS")
print("=" * 60)

for chunk_size, chunk_overlap in configurations:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )

    experimental_chunks = splitter.split_documents(documents)

    print(
        f"Chunk Size: {chunk_size} | "
        f"Overlap: {chunk_overlap} | "
        f"Total Chunks: {len(experimental_chunks)}"
    )


# Select the final chunking configuration
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
    add_start_index=True
)

# Generate final document chunks
chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("No document chunks were generated")

# Display final chunking statistics
print("\n" + "=" * 60)
print("FINAL CHUNKING RESULTS")
print("=" * 60)

print("Selected chunk size: 500")
print("Selected chunk overlap: 100")
print(f"Total original pages: {len(documents)}")
print(f"Total generated chunks: {len(chunks)}")

chunk_lengths = [len(chunk.page_content) for chunk in chunks]

print(f"Minimum chunk length: {min(chunk_lengths)}")
print(f"Maximum chunk length: {max(chunk_lengths)}")
print(f"Average chunk length: {sum(chunk_lengths) / len(chunks):.2f}")


# Inspect the first three chunks
print("\n" + "=" * 60)
print("SAMPLE CHUNKS")
print("=" * 60)

for i, chunk in enumerate(chunks[:3], start=1):

    print(f"\n--- Chunk {i} ---")

    print(f"Length: {len(chunk.page_content)} characters")

    print("\nContent:")
    print(chunk.page_content)

    print("\nMetadata:")
    print(chunk.metadata)


# Examine the number of chunks generated from each page
print("\n" + "=" * 60)
print("CHUNKS PER PAGE")
print("=" * 60)

for page_number in range(len(documents)):

    page_chunks = [
        chunk for chunk in chunks
        if chunk.metadata.get("page") == page_number
    ]

    print(f"Page {page_number + 1}: {len(page_chunks)} chunks")


print("\nDocument chunking successful!")