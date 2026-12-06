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