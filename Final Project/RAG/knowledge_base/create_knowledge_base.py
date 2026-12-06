
import json
from pathlib import Path

BASE_DIR = Path("knowledge_base")
DOCUMENTS_DIR = BASE_DIR / "documents"
METADATA_DIR = BASE_DIR / "metadata"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

documents = [
    {
        "filename": "python_programming.txt",
        "title": "Introduction to Python Programming",
        "category": "Software Development",
        "technology": "Python",
        "difficulty": "Beginner",
        "content": """
Python is a high-level, interpreted programming language
known for its readability and simplicity.

Python supports several programming paradigms, including
procedural, object-oriented and functional programming.

Python is widely used in software development, automation,
data science, artificial intelligence and web development.

Important Python concepts include variables, data types,
conditional statements, loops, functions, modules and
exception handling.

Python provides a large ecosystem of libraries such as
NumPy, Pandas, Scikit-learn and TensorFlow.
"""
    },
    {
        "filename": "object_oriented_programming.txt",
        "title": "Object-Oriented Programming",
        "category": "Software Development",
        "technology": "Python",
        "difficulty": "Intermediate",
        "content": """
Object-Oriented Programming (OOP) is a programming paradigm
based on objects and classes.

A class defines the structure and behavior of objects.
An object is an instance of a class.

The four fundamental principles of OOP are encapsulation,
inheritance, polymorphism and abstraction.

Encapsulation groups data and methods inside a class.
Inheritance allows a class to reuse another class behavior.
Polymorphism allows different objects to share an interface.
Abstraction hides implementation details.

OOP improves code organization, maintainability and reuse.
"""
    },
    {
        "filename": "software_development_lifecycle.txt",
        "title": "Software Development Lifecycle",
        "category": "Software Development",
        "technology": "Software Engineering",
        "difficulty": "Beginner",
        "content": """
The Software Development Lifecycle (SDLC) describes
the main stages involved in building software systems.

Its common phases include planning, requirements analysis,
system design, implementation, testing, deployment
and maintenance.

Agile development uses iterative cycles to deliver
software incrementally and adapt to changing requirements.

Testing helps identify defects and improve software quality.
Continuous Integration and Continuous Deployment
automate software integration and delivery.

A well-defined SDLC improves project management,
software quality and team collaboration.
"""
    },
    {
        "filename": "software_design_patterns.txt",
        "title": "Software Design Patterns",
        "category": "Software Development",
        "technology": "Software Engineering",
        "difficulty": "Intermediate",
        "content": """
Software design patterns are reusable solutions
to recurring software design problems.

Creational patterns focus on object creation.
The Singleton and Factory patterns are examples.

Structural patterns organize classes and objects.
The Adapter and Decorator patterns are examples.

Behavioral patterns define communication between objects.
The Observer and Strategy patterns are examples.

Design patterns improve code maintainability,
flexibility and reusability.

They should be selected according to the actual
requirements of a software system.
"""
    },
    {
        "filename": "sql_relational_databases.txt",
        "title": "SQL and Relational Databases",
        "category": "Database Systems",
        "technology": "SQL",
        "difficulty": "Beginner",
        "content": """
A relational database stores data in structured tables
containing rows and columns.

SQL (Structured Query Language) is used to manage
and retrieve data from relational databases.

Important SQL operations include SELECT, INSERT,
UPDATE and DELETE.

Primary keys uniquely identify records.
Foreign keys establish relationships between tables.

Database normalization reduces data redundancy
and improves data consistency.

Transactions follow ACID properties:
Atomicity, Consistency, Isolation and Durability.
"""
    },
    {
        "filename": "nosql_databases.txt",
        "title": "Introduction to NoSQL Databases",
        "category": "Database Systems",
        "technology": "NoSQL",
        "difficulty": "Intermediate",
        "content": """
NoSQL databases are designed to store and manage
data using models other than traditional relational tables.

Common NoSQL database types include document databases,
key-value stores, column-family databases and graph databases.

MongoDB is an example of a document-oriented database.
Redis is commonly used as a key-value data store.
Apache Cassandra is a wide-column database.

NoSQL systems are useful for flexible schemas,
distributed architectures and large-scale applications.

The choice between SQL and NoSQL depends on data structure,
consistency requirements and application workload.
"""
    },
    {
        "filename": "big_data_fundamentals.txt",
        "title": "Big Data Fundamentals",
        "category": "Big Data",
        "technology": "Big Data",
        "difficulty": "Beginner",
        "content": """
Big Data refers to datasets whose size, speed or complexity
make traditional data processing approaches insufficient.

The concept is commonly described through five Vs:
Volume, Velocity, Variety, Veracity and Value.

Volume refers to the amount of data.
Velocity describes the speed of data generation.
Variety represents different data formats.
Veracity concerns data quality and reliability.
Value represents useful information extracted from data.

Big Data technologies support distributed storage,
parallel processing and large-scale analytics.

Applications include recommendation systems,
fraud detection, business intelligence and forecasting.
"""
    },
    {
        "filename": "apache_hadoop.txt",
        "title": "Apache Hadoop Architecture",
        "category": "Big Data",
        "technology": "Apache Hadoop",
        "difficulty": "Intermediate",
        "content": """
Apache Hadoop is an open-source framework designed
for distributed storage and processing of large datasets.

Hadoop Distributed File System (HDFS) distributes
data across multiple machines.

HDFS uses NameNode and DataNode services.
The NameNode manages filesystem metadata.
DataNodes store the actual data blocks.

YARN manages cluster resources and job scheduling.

MapReduce is a programming model for distributed
data processing using map and reduce operations.

Hadoop provides scalability and fault tolerance
through distributed storage and processing.
"""
    },
    {
        "filename": "apache_spark.txt",
        "title": "Apache Spark for Big Data Processing",
        "category": "Big Data",
        "technology": "Apache Spark",
        "difficulty": "Intermediate",
        "content": """
Apache Spark is a distributed computing framework
used for large-scale data processing and analytics.

Spark supports batch processing, streaming,
machine learning and graph processing.

Its main components include Spark Core,
Spark SQL, Structured Streaming, MLlib and GraphX.

Spark uses Resilient Distributed Datasets (RDDs)
and DataFrames for distributed data processing.

Lazy evaluation allows Spark to optimize execution plans.
Caching can improve performance when datasets
are reused across multiple operations.

Spark is commonly used for ETL pipelines,
data analytics and machine learning workflows.
"""
    },
    {
        "filename": "machine_learning.txt",
        "title": "Introduction to Machine Learning",
        "category": "Artificial Intelligence",
        "technology": "Machine Learning",
        "difficulty": "Beginner",
        "content": """
Machine Learning is a branch of Artificial Intelligence
that enables systems to learn patterns from data.

Supervised learning uses labeled training examples.
Classification and regression are common tasks.

Unsupervised learning discovers patterns in unlabeled data.
Clustering and dimensionality reduction are examples.

Reinforcement learning trains agents through interactions
with an environment using rewards and penalties.

Machine learning workflows include data collection,
preprocessing, feature engineering, model training,
evaluation and deployment.

Common algorithms include decision trees,
linear regression, random forests and neural networks.
"""
    },
    {
        "filename": "deep_learning.txt",
        "title": "Deep Learning Fundamentals",
        "category": "Artificial Intelligence",
        "technology": "Deep Learning",
        "difficulty": "Advanced",
        "content": """
Deep Learning is a subset of Machine Learning
based on neural networks with multiple layers.

Artificial neural networks consist of interconnected
neurons organized into input, hidden and output layers.

Training commonly uses forward propagation,
a loss function and backpropagation.

Gradient descent and its variants optimize model parameters.

Convolutional Neural Networks are widely used
for image processing.

Recurrent Neural Networks and Transformers
are used for sequential and language tasks.

Deep Learning applications include computer vision,
speech recognition and natural language processing.
"""
    },
    {
        "filename": "retrieval_augmented_generation.txt",
        "title": "Retrieval-Augmented Generation",
        "category": "Artificial Intelligence",
        "technology": "RAG",
        "difficulty": "Advanced",
        "content": """
Retrieval-Augmented Generation (RAG) combines
information retrieval with Large Language Models.

A typical RAG pipeline contains document loading,
document splitting, embedding generation,
vector storage, retrieval and answer generation.

Documents are divided into smaller chunks.
An embedding model transforms each chunk into
a numerical vector representing its semantic meaning.

A vector database such as ChromaDB stores
the embeddings and associated metadata.

When a user submits a question, the system retrieves
relevant chunks using similarity search.

The retrieved information is added to the prompt
provided to the Large Language Model.

RAG can improve answer relevance and provide
responses grounded in an external knowledge base.

Advanced RAG methods include hybrid search,
reranking, metadata filtering and query rewriting.
"""
    }
]

metadata_records = []

for document in documents:

    file_path = DOCUMENTS_DIR / document["filename"]

    file_path.write_text(
        document["content"].strip(),
        encoding="utf-8"
    )

    metadata = {
        "title": document["title"],
        "category": document["category"],
        "technology": document["technology"],
        "difficulty": document["difficulty"],
        "document_type": "Technical Documentation",
        "language": "English",
        "source": "Manual Knowledge Base"
    }

    metadata_records.append({
        "filename": document["filename"],
        **metadata
    })

metadata_path = METADATA_DIR / "metadata.json"

metadata_path.write_text(
    json.dumps(metadata_records, indent=4),
    encoding="utf-8"
)

print("=" * 50)
print("KNOWLEDGE BASE CREATED SUCCESSFULLY")
print("=" * 50)

print("Total documents:", len(documents))
print("Metadata file:", metadata_path)

for document in documents:
    print("-", document["filename"])