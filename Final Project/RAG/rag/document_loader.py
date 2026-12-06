
# rag/document_loader.py

import json
from pathlib import Path
from langchain_core.documents import Document

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENTS_DIR = BASE_DIR / "knowledge_base" / "documents"
METADATA_FILE = BASE_DIR / "knowledge_base" / "metadata" / "metadata.json"


def load_knowledge_base():

    # Load metadata
    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata_records = json.load(file)

    metadata_mapping = {
        record["filename"]: record
        for record in metadata_records
    }

    documents = []

    # Load text documents
    for file_path in sorted(DOCUMENTS_DIR.glob("*.txt")):

        filename = file_path.name

        if filename not in metadata_mapping:
            print(f"Warning: Missing metadata for {filename}")
            continue

        content = file_path.read_text(encoding="utf-8").strip()

        if not content:
            print(f"Warning: Empty document: {filename}")
            continue

        metadata = metadata_mapping[filename].copy()

        metadata["source"] = filename

        # Remove filename from metadata because source is sufficient
        metadata.pop("filename", None)

        document = Document(
            page_content=content,
            metadata=metadata
        )

        documents.append(document)

    print(f"Loaded documents: {len(documents)}")

    return documents


if __name__ == "__main__":

    docs = load_knowledge_base()

    for doc in docs:
        print("\nTitle:", doc.metadata["title"])
        print("Category:", doc.metadata["category"])
        print("Content preview:", doc.page_content[:100])
