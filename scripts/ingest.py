"""Ingest PDFs from documents/ into the ChromaDB knowledge base.
 
Usage:
    python scripts/ingest.py            # adds new PDFs, skips already ingested ones
    python scripts/ingest.py --rebuild  # wipes the collection and re-ingests everything
"""

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import sys

from llm import embed
from config import DOCUMENTS_DIR, DATABASE_DIR, COLLECTION_NAME, BATCH_SIZE, CHUNK_SIZE, CHUNK_OVERLAP

client = chromadb.PersistentClient(DATABASE_DIR)

if "--rebuild" in sys.argv:
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

collection = client.get_or_create_collection(
    name="my_documents"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP, 
)

def ingest_pdf(pdf_path):
    print(f"Processing: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    
    all_chunks = []
    all_metadata = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        chunks = splitter.split_text(text)

        for chunk_number, chunk in enumerate(chunks):

            all_chunks.append(chunk)

            all_metadata.append({
                "source": pdf_path.name,
                "page": page_number,
                "chunk": chunk_number
            })

    if not all_chunks:
        print("No extractable text found.")
        return

    embeddings = []
    for i in range(0, len(all_chunks), BATCH_SIZE):
        embeddings.extend(embed(all_chunks[i:i + BATCH_SIZE]))
 
    ids = [
        f"{pdf_path.stem}_p{meta['page']}_c{meta['chunk']}"
        for meta in all_metadata
    ]
 
    max_batch = client.get_max_batch_size()
    
    for i in range(0, len(all_chunks), max_batch):
        s = slice(i, i + max_batch)
        collection.upsert(
            ids=ids[s],
            documents=all_chunks[s],
            embeddings=embeddings[s],
            metadatas=all_metadata[s],
        )

    print(f"Stored {len(all_chunks)} chunks.")

def is_already_ingested(pdf_path):
    results = collection.get(
        where={"source": pdf_path.name},
        limit=1
    )

    return len(results["ids"]) > 0

def main():
    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    for pdf in pdf_files:
        if is_already_ingested(pdf):
            print(f"Skipping file already in the database: {pdf.name}")
            continue

        ingest_pdf(pdf)

    print("Ingestion complete!")


if __name__ == "__main__":
    main()