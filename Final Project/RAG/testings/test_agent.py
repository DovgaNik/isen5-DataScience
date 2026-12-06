
from agent.agent import run_agent


#questions = [
#    "What are the main components of Apache Spark?",
#    "What is 125 multiplied by 48?",
#    "What are the latest developments in Python?",
#    "Explain Apache Spark and calculate 25 multiplied by 16."
#]
questions = [
    "What are the latest developments in Python?"
]

for question in questions:

    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    try:
        result = run_agent(question)
        messages = result["messages"]

        print("\nTOOL EXECUTION TRACE")
        print("-" * 70)

        tool_call_count = 0

        for message in messages:

            # Display tools requested by the LLM
            if getattr(message, "tool_calls", None):
                for tool_call in message.tool_calls:
                    tool_call_count += 1
                    print(f"\nTool called: {tool_call['name']}")
                    print(f"Arguments: {tool_call['args']}")

            # Display the result returned by each tool
            if getattr(message, "type", None) == "tool":
                print(f"\nTool result: {message.name}")
                print(f"Output:\n{message.content}")

        if tool_call_count == 0:
            print("No tool calls detected.")

        print("\nFINAL AGENT ANSWER")
        print("-" * 70)
        print(messages[-1].content)

    except Exception as error:
        print(f"ERROR: {error}")
