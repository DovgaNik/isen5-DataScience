
# rag/chunking.py

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.document_loader import load_knowledge_base


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    print("Original documents:", len(documents))
    print("Generated chunks:", len(chunks))

    return chunks


if __name__ == "__main__":

    documents = load_knowledge_base()

    chunks = split_documents(documents)

    for index, chunk in enumerate(chunks[:5]):

        print("\nCHUNK:", index + 1)
        print("Source:", chunk.metadata["source"])
        print("Content:", chunk.page_content[:200])