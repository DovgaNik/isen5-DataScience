
from rag.generation import generate_answer

test_questions = [
    "What is Python and what is it used for?",
    "Explain the four principles of object-oriented programming.",
    "What are the main components of Apache Spark?",
    "What is the difference between SQL and NoSQL databases?",
    "Explain how Retrieval-Augmented Generation works."
]

for index, question in enumerate(test_questions, start=1):

    print("\n" + "=" * 60)
    print(f"TEST {index}")
    print("=" * 60)

    result = generate_answer(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:
        print("-", source["filename"])
