from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Define the PDF file path
pdf_path = Path(__file__).resolve().parent / "data" / "feature_engineering.pdf"

# Check whether the PDF exists
if not pdf_path.is_file():
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

# Initialize the PDF loader
loader = PyPDFLoader(str(pdf_path), mode="page")

# Load the PDF document
documents = loader.load()

# Calculate the number of pages
total_pages = len(documents)

# Calculate the total extracted characters
total_characters = sum(len(doc.page_content) for doc in documents)

# Find pages containing readable text
readable_pages = [
    doc for doc in documents if doc.page_content.strip()
]

# Display document information
print("=" * 60)
print("PDF DOCUMENT LOADING TEST")
print("=" * 60)

print(f"Filename: {pdf_path.name}")
print(f"Total pages: {total_pages}")
print(f"Total characters extracted: {total_characters}")
print(f"Pages containing text: {len(readable_pages)}")

# Verify that text was extracted
if not readable_pages:
    raise ValueError("No readable text extracted from the PDF")

# Display a sample of extracted text
sample = readable_pages[0]

print("\n" + "=" * 60)
print("SAMPLE EXTRACTED TEXT")
print("=" * 60)

print(sample.page_content[:1000])

# Display metadata
print("\n" + "=" * 60)
print("DOCUMENT METADATA")
print("=" * 60)

print(sample.metadata)

print("\nPDF text extraction successful!")