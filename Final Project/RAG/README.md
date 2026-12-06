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

Testing hybrid_retrieval:
```bash
python -m enhancement.hybrid_retrieval
```
To compare the improvement to the base method:
```bash
python -m evaluation.compare_retrieval
```

```bash
python -m evaluation.metadata_filter_demo
```

```bash
python -m testings.test_tools
python -m testings.test_agent
python -m testings.test_web_search
```

Petit text pour le rapport :
### Metadata Filtering Demonstration

Metadata filtering was implemented using the category metadata associated with each document in ChromaDB. This experiment demonstrates how metadata can improve retrieval relevance by restricting the search space to a specific domain.

We used the query:

*"How can data be stored, processed, and analyzed?"*

Without metadata filtering, the top four retrieved chunks included three chunks from the *Database Systems* category and one from *Big Data*. The search therefore favored SQL and NoSQL documents.

We then applied the metadata condition `category = "Big Data"`. The retrieved results were restricted to the Big Data category and included chunks from *Big Data Fundamentals*, *Apache Spark*, and *Apache Hadoop*.

The results demonstrate that metadata filtering allows the retrieval system to focus on a specific knowledge domain and reduce irrelevant cross-domain results. However, filtering is not universally beneficial: an overly restrictive filter may exclude useful information from other categories. Therefore, metadata filters should be selected according to the user's information needs.

This experiment also illustrates that metadata complements semantic search rather than replacing it. Metadata determines which documents are eligible for retrieval, while vector similarity determines which eligible documents are most relevant to the query.