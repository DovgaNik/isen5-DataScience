Go to the root of the RAG project's section:
```bash
cd ./Final Project/RAG
```

Use the virtual environment:
```bash
source ./venv/Scripts/activate
```

To install all dependencies and test that you have all of them: (Make sur you are in the RAG folder)
```bash
pip install -r requirements.txt
python testings/test_environment.py
```

To create the knowledge_base's content:
```bash
python knowledge_base/create_knowledge_base.py
```

Load the docuements:
```bash
python -m rag.document_loader
```

Chunk the documents:
```bash
python -m rag.chunking
```

Create the Vector Store:
```bash
python -m rag.vector_store
```

System to retrieve the most relevent chunks when answering a query:
```bash
python -m rag.retrieval
```


```bash
python -m rag.generation
```

To test if the models answers correctly:
```bash
python -m evaluation.test_rag
```

Notes on what we can see:
It would seem that the LLM uses an impertinent document from time to time.
For some responses , it extrapolates informations from documents.