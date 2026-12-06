import sys

print("=" * 45)
print("INTELLIGENT SOFTWARE ENGINEERING ASSISTANT")
print("=" * 45)

print("Python version:", sys.version)
print("Environment:", sys.executable)

try:
    import langchain
    import chromadb
    import sentence_transformers
    import streamlit

    print("\nAll main libraries are installed!")
    print("LangChain:", langchain.__version__)
    print("ChromaDB:", chromadb.__version__)
    print("Streamlit:", streamlit.__version__)

except ImportError as error:
    print("\nInstallation problem:", error)
