import os
import shutil

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# python -m pip install python-dotenv
# python -m pip install langchain-core langchain-text-splitters langchain-chroma langchain-openai

load_dotenv("../.env")


# ============================================================
# 1. CREATE KNOWLEDGE BASE
# ============================================================

def create_knowledge_base():

    documents = [

        Document(
            page_content="""
            Retrieval-Augmented Generation, or RAG, combines
            information retrieval with large language models.
            The retrieval component searches a knowledge base
            for relevant documents or chunks.
            """,
            metadata={
                "source": "rag_course.pdf",
                "document_type": "course",
                "topic": "RAG",
                "chapter": "Introduction",
                "page": 1
            }
        ),

        Document(
            page_content="""
            Embeddings transform textual information into
            numerical vectors. Semantically similar texts
            tend to have vectors that are close to each other
            in the embedding space.
            """,
            metadata={
                "source": "rag_course.pdf",
                "document_type": "course",
                "topic": "Embeddings",
                "chapter": "Vector Search",
                "page": 5
            }
        ),

        Document(
            page_content="""
            Vector databases store embeddings and allow
            similarity search. A query is converted into
            an embedding and compared with stored vectors.
            """,
            metadata={
                "source": "rag_course.pdf",
                "document_type": "course",
                "topic": "Vector Database",
                "chapter": "Vector Search",
                "page": 7
            }
        ),

        Document(
            page_content="""
            BM25 is a keyword-based information retrieval
            algorithm. It ranks documents according to
            the occurrence and importance of query terms.
            """,
            metadata={
                "source": "information_retrieval.pdf",
                "document_type": "research",
                "topic": "Keyword Search",
                "chapter": "BM25",
                "page": 12
            }
        )
    ]

    return documents


# ============================================================
# 2. BUILD CHUNKS + METADATA
# ============================================================

def build_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = i

        print("\n" + "=" * 60)
        print(f"CHUNK {i}")
        print("=" * 60)

        print(f"Characters: {len(chunk.page_content)}")

        print(f"Source: {chunk.metadata['source']}")
        print(f"Topic: {chunk.metadata['topic']}")
        print(f"Chapter: {chunk.metadata['chapter']}")
        print(f"Page: {chunk.metadata['page']}")

        print("\nContent:")
        print(chunk.page_content)

    print("\n" + "=" * 60)
    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print("=" * 60)

    return chunks
# ============================================================
# 3. CREATE EMBEDDING MODEL
# ============================================================

def create_embedding():
    embeddings = OpenAIEmbeddings(
        model="nvidia/nemotron-3.5-embed-1b:free",
        openai_api_key=os.getenv("OPENROUTER_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False
    )

    return embeddings

# ============================================================
# 4. BUILD VECTOR STORE
# ============================================================

def build_vector_store(chunks, embeddings):

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_store

# ============================================================
# 5. METADATA-AWARE RETRIEVAL
# ============================================================

def retrieve(
    query,
    vector_store,
    top_k=5,
    topic=None,
    document_type=None
):

    filter_conditions = {}

    if topic is not None:
        filter_conditions["topic"] = topic

    if document_type is not None:
        filter_conditions["document_type"] = document_type

    # No metadata filtering
    if not filter_conditions:

        results = vector_store.similarity_search(
            query,
            k=top_k
        )

    # Metadata filtering + similarity search
    else:

        results = vector_store.similarity_search(
            query,
            k=top_k,
            filter=filter_conditions
        )

    return results


# ============================================================
# 6. BUILD AUGMENTED PROMPT
# ============================================================

def build_augmented_prompt(question, retrieved_chunks):

    context = "\n\n".join(
        [
            f"[Source: {doc.metadata.get('source')} | "
            f"Topic: {doc.metadata.get('topic')} | "
            f"Page: {doc.metadata.get('page')}]\n"
            f"{doc.page_content}"
            for doc in retrieved_chunks
        ]
    )

    prompt = f"""
You are a helpful assistant.

Answer the question using ONLY the provided context.

CONTEXT:
{context}

QUESTION:
{question}

If the answer cannot be found in the context,
say that the information is not available.

ANSWER:
"""

    return prompt


# ============================================================
# 7. GENERATE ANSWER
# ============================================================

def generate_answer(prompt):
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="nvidia/nemotron-3.5-super-vl:free",
        openai_api_key=os.getenv("OPENROUTER_KEY"),
        openai_api_base="https://openrouter.ai/api/v1"
    )

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# 8. MAIN
# ============================================================

def main():
    
    # --------------------------------------------------------
    # STEP 1 - Clear existing ChromaDB
    # --------------------------------------------------------
    clear_chroma_db("./chroma_db")
    # Knowledge base
    documents = create_knowledge_base()

    # Chunking
    chunks = build_chunks(documents)
    #sys.exit()
    # Embedding model
    embeddings = create_embedding()
    
    # Vector database
    vector_store = build_vector_store(
        chunks,
        embeddings
    )

    # User question
    question = "How does vector search work? And what is BM25?"

    # Metadata-aware retrieval
    retrieved_chunks = retrieve(
        query=question,
        vector_store=vector_store,
        top_k=5,
        topic="Vector Database"
    )

    # Prompt
    prompt = build_augmented_prompt(
        question,
        retrieved_chunks
    )

    # Generation
    answer = generate_answer(prompt)

    print("\nANSWER:")
    print(answer)

def clear_chroma_db(chroma_dir="./chroma_db"):

    if os.path.exists(chroma_dir):

        shutil.rmtree(chroma_dir)

        print(
            f"ChromaDB deleted: {chroma_dir}"
        )

    else:

        print(
            f"No ChromaDB found at: {chroma_dir}"
        )
if __name__ == "__main__":
    main()
    #Chunk 1 | Characters: 201
#Chunk 2 | Characters: 159
#Chunk 3 | Characters: 158

#Total number of chunks: 4
#Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
#Loading weights: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 33780.07it/s]

#ANSWER:
#Vector search works by converting a query into an embedding
#  (a numerical representation of data points), and then comparing this 
# embedding with stored vectors in the vector database. This comparison a
# llows for similarity search and retrieval of relevant data.