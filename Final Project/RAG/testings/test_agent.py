
from agent.agent import ask_agent

questions = [
    "What are the main components of Apache Spark?",
    "What is 125 multiplied by 48?",
    "What are the latest developments in Python?",
    "Explain Apache Spark and calculate 25 multiplied by 16."
]

for question in questions:
    print("\n" + "=" * 70)
    print(f"QUESTION: {question}")
    print("=" * 70)

    try:
        answer = ask_agent(question)
        print("\nAGENT ANSWER:")
        print(answer)

    except Exception as error:
        print(f"ERROR: {error}")
