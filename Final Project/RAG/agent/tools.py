
import ast
import operator
from langchain_core.tools import tool
from ddgs import DDGS
from pydantic import BaseModel, Field

from rag.generation import generate_answer


@tool
def rag_search(query: str) -> str:
    """
    Search the software engineering knowledge base
    and answer questions using relevant documents.
    """
    result = generate_answer(query)

    if isinstance(result, dict):
        return str(result.get("answer", result))

    return str(result)


@tool
def calculator(expression: str) -> str:
    """
    Evaluate basic mathematical expressions.
    Supports addition, subtraction, multiplication,
    division, and exponentiation.
    """
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.operand))

        raise ValueError("Unsupported mathematical expression.")

    try:
        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)
        return str(result)
    except Exception as error:
        return f"Calculation error: {error}"



class WebSearchInput(BaseModel):
    query: str = Field(
        description="The search query to find relevant and recent information on the web."
    )


@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """
    Search the web for recent information using DuckDuckGo.
    Always provide a clear search query.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))

        if not results:
            return "No relevant web results found."

        formatted_results = []

        for result in results:
            formatted_results.append(
                f"Title: {result.get('title', '')}\n"
                f"URL: {result.get('href', '')}\n"
                f"Snippet: {result.get('body', '')}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:
        return f"Web search error: {error}"



tools = [rag_search, calculator, web_search]
