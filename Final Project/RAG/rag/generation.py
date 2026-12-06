
# rag/generation.py

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.retrieval import retrieve_documents


load_dotenv()


def get_llm():

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    if not model_name or model_name == "your_available_groq_model_id":
        raise ValueError("Please configure GROQ_MODEL in .env")

    return ChatGroq(
        model=model_name,
        temperature=0
    )


def generate_answer(question, category=None):

    # Step 1: Retrieve relevant documents
    documents = retrieve_documents(
        question,
        k=4,
        category=category
    )

    if not documents:
        return {
            "answer": "No relevant information was found.",
            "sources": []
        }

    # Step 2: Build the context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Step 3: Define the prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an Intelligent Software Engineering Assistant.

            Answer the user's question using only the
            information provided in the context.

            If the context does not contain enough information,
            clearly state that the knowledge base does not
            provide a sufficient answer.

            Do not invent technical facts.

            Give clear, structured and accurate explanations.
            """
        ),
        (
            "human",
            """
            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )
    ])

    # Step 4: Generate the answer
    llm = get_llm()

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    # Step 5: Extract source information
    sources = [
        {
            "filename": document.metadata["source"],
            "title": document.metadata["title"],
            "category": document.metadata["category"],
            "technology": document.metadata["technology"]
        }
        for document in documents
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    question = "What are the main components of Apache Spark?"

    result = generate_answer(question)

    print("\nFINAL ANSWER")
    print("=" * 50)
    print(result["answer"])

    print("\nSOURCES")
    for source in result["sources"]:
        print("-", source)
