# RAG-Agent-Explorer

[![LangChain](https://img.shields.io/badge/Framework-LangChain-blue)](https://blog.langchain.dev/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-green.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Project Overview
This project demonstrates a high-performance **Retrieval-Augmented Generation (RAG)** pipeline built with **LangChain** and **OpenAI**. 

The primary objective is to showcase how a **GenAI Agent** can overcome "Knowledge Cutoff" and "Hallucinations" by dynamically retrieving specialized or real-time information from a private vector store. It serves as a practical implementation of the "Think-then-Search-then-Answer" workflow.

---

## 🔬 Core Experiment: Vanilla LLM vs. RAG Agent

| Feature | Vanilla LLM (Standard GPT) | RAG-Enhanced Agent |
| :--- | :--- | :--- |
| **Knowledge Source** | Static (Pre-training data) | **Dynamic** (External Vector Store) |
| **New Information** | Fails or Hallucinates | **Context-Aware** (Reads latest docs) |
| **Fact Checking** | Impossible to trace | **Citations/Sources provided** |
| **Response Quality** | General/Vague | **Precise/Domain-Specific** |

### Comparative Case Study
* **User Query:** *"What is the latest status of X-Project (Internal Doc)?"*
* **Vanilla LLM:** "I'm sorry, I don't have information on X-Project. It might be a private or recent project."
* **RAG Agent:** "X-Project successfully passed its Alpha test in March 2026 and is scheduled for deployment in May 2026. (Source: `internal_doc.pdf`)"

---

## Tech Stack
* **Orchestration:** [LangChain](https://github.com/langchain-ai/langchain) (Using LCEL - LangChain Expression Language)
* **LLM:** OpenAI GPT-4o / GPT-4-turbo
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Embeddings:** `text-embedding-3-small` (Optimized for cost/latency)
* **Data Ingestion:** PyPDFLoader, RecursiveCharacterTextSplitter

---

## Project Structure
```text
RAG-Agent-Explorer/
├── data/                 # Raw source documents (PDFs/Markdown/TXT)
├── vector_store/         # Local FAISS index persistence
├── src/
│   ├── retriever.py      # Embedding & Vector DB logic
│   ├── chains.py         # RAG pipeline implementation (LCEL)
│   └── main.py           # Entry point / CLI Demo
├── requirements.txt      # Project dependencies
└── .env                  # Environment variables (API Keys)