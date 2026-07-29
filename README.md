# Baseball Rules RAG

A Retrieval-Augmented Generation (RAG) system for answering questions about the **Official Baseball Rules** using **FAISS**, **Sentence Transformers**, **LangChain**, and **Google Gemini**.

---

## Overview

This project demonstrates how Retrieval-Augmented Generation (RAG) can be used to answer questions from the Official Baseball Rules document.

Instead of relying solely on a large language model, the system retrieves the most relevant sections from the rulebook and uses them as context for generating answers. This approach helps reduce hallucinations and ensures responses are grounded in the official rules.

---

## Features

* PDF document ingestion
* Semantic text chunking
* Sentence Transformer embeddings
* FAISS vector database
* Semantic similarity search
* Google Gemini integration
* Context-aware question answering

---

## Project Structure

```text
baseball-rules-rag/
│
├── README.md
├── LICENSE
├── .gitignore
│
├── data/
│   └── Official_Baseball_Rules.pdf
│
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
│
├── src/
│   ├── build_index.py
│   └── llm.py
│   └── baseball_rules_rag.ipynb

```

---

## Technologies

* Python
* LangChain
* FAISS
* Sentence Transformers
* Hugging Face
* Google Gemini API

---

## API Key

Create a `.env` file in the project root.

```text
GEMINI_API_KEY=YOUR_API_KEY
```

Alternatively, create a `.env.example` file:

```text
GEMINI_API_KEY=YOUR_API_KEY
```

---

## Build the FAISS Index

```bash
python src/build_index.py
```

This will:

* Load the Official Baseball Rules PDF
* Split the document into chunks
* Generate embeddings
* Build a FAISS vector index

---

## Run the RAG Chatbot

```bash
python src/llm.py
```

Example:

```text
Question:
What is a balk?

Answer:
A balk is an illegal act by the pitcher with a runner or runners on base, entitling all runners to advance one base.
```

---

## Retrieval Pipeline

```
Official Baseball Rules PDF
            │
            ▼
     Text Chunking
            │
            ▼
 Sentence Transformers
            │
            ▼
      FAISS Index
            │
            ▼
 Similarity Search (Top-k)
            │
            ▼
 Retrieved Context
            │
            ▼
    Google Gemini
            │
            ▼
        Final Answer
```

---

## Example Questions

* What is a balk?
* What is the batting order?
* What is obstruction?
* What is the difference between obstruction and interference?
* What happens if a batter is hit by a pitch?
* What is the infield fly rule?
* When is a runner out?
* Explain Rule 5.09.

---

## Limitations

* Answers are limited to information contained in the Official Baseball Rules document.
* If the retrieved context does not contain the answer, the system responds with:

```text
I don't know.
```

---

## Future Improvements

* Hybrid Retrieval (BM25 + Dense Retrieval)
* Cross-Encoder reranking
* Metadata filtering
* Streamlit web interface
* Evaluation pipeline
* Multi-document support
* Docker deployment

---

## License

This project is released under the Apache License.

---

## Acknowledgements

* Major League Baseball (Official Baseball Rules)
* LangChain
* Hugging Face
* Sentence Transformers
* FAISS
* Google Gemini
