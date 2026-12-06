
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent

from agent.tools import tools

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

def create_software_agent():
    """
    Create an AI agent capable of using
    RAG search, calculator, and web search tools.
    """

    llm = get_llm()

    system_prompt = """
    You are an intelligent Software Engineering Assistant.

    Your role is to help users with programming,
    software engineering, databases, Big Data,
    machine learning, and related topics.

    You have access to the following tools:

    1. rag_search:
       Use this tool for questions about software engineering
       and topics covered by the internal knowledge base.

    2. calculator:
       Use this tool whenever mathematical calculations
       are required.

    3. web_search:
       Use this tool when the user requests recent information
       or when the internal knowledge base does not contain
       the required information.

    Instructions:
    - Select the most appropriate tool for each question.
    - You may use multiple tools when necessary.
    - Never invent tool results.
    - Use the results returned by tools to formulate your answer.
    - Provide clear and helpful explanations.
    """

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt
    )

    return agent


def ask_agent(question: str) -> str:
    """
    Send a question to the AI agent and return its response.
    """

    agent = create_software_agent()

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    return result["messages"][-1].content
