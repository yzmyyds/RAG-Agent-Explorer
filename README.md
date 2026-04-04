# RAG-Agent-Explorer: From Knowledge to Action

[![Framework-LangChain](https://img.shields.io/badge/Framework-LangChain-blue)](https://blog.langchain.dev/)
[![Protocol-MCP](https://img.shields.io/badge/Protocol-MCP-orange)](https://modelcontextprotocol.io/)
[![Python-3.9+](https://img.shields.io/badge/Python-3.9+-green.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🚀 Project Overview
This project explores the frontier of **Agentic AI** by integrating **Retrieval-Augmented Generation (RAG)** with the **Model Context Protocol (MCP)**. 

Beyond simply "reading" private documents, this Agent can "act" on the real world through a standardized tool interface. It demonstrates how a Large Language Model (specifically **Qwen-Plus/Max**) can transition from a passive information retriever to an active, tool-using task solver.

---

## System Architecture: The "Brain, Memory & Hands"



| Component | Technology | Role |
| :--- | :--- | :--- |
| **The Brain (LLM)** | Qwen-Plus / Qwen-Max | **Reasoning & Deciding**: Orchestrates the logic flow and determines when to use tools. |
| **The Memory (RAG)** | FAISS + LangChain | **Passive Knowledge**: Eliminates hallucinations by retrieving from 3,000+ financial docs. |
| **The Hands (MCP)** | Model Context Protocol | **Active Action**: Fetches real-time APIs (Weather) or local system data via Stdio. |

---

## Core Experiments

### 1. RAG: Knowledge Grounding
Using **LCEL (LangChain Expression Language)** to build a deterministic retrieval pipeline.
* **Goal:** Ensure the model "anchors" its answers in provided context.
* **Dataset:** 3,453+ specialized financial news entries and internal reports.
* **Key Feature:** "Think-then-Search-then-Answer" workflow.

### 2. MCP: Closing the Reasoning Loop
A custom **MCP Client & Server** implementation that bridges the gap between LLM reasoning and local execution.
* **Discovery:** Automated tool discovery via `list_tools`.
* **Execution:** Dynamic Python function calling via `StdioServerParameters`.
* **Reflection:** Re-injecting tool outputs back into the conversation history to generate a synthesized final response.

---

## Case Study: Multi-Tool Reasoning

* **User Query:** *"I'm traveling to Beijing and Hangzhou tomorrow, what should I wear based on the current weather?"*
* **Agent Logic:**
    1. **Identify** the need for external data.
    2. **Call** `get_amap_weather` for Beijing (110000).
    3. **Call** `get_amap_weather` for Hangzhou (330100).
    4. **Analyze** the temperature/humidity difference (e.g., 12°C vs 17°C).
    5. **Synthesize** a personalized clothing recommendation (e.g., layering strategy).

---

## Project Structure
```text
RAG-Agent-Explorer/
├── src/
│   ├── mcp_server.py      # MCP Server: Defines @mcp.tool (Weather/Finance Search)
│   ├── mcp_client.py      # MCP Client: Manages the Tool-calling Loop (The "Hands")
│   ├── retriever.py       # RAG: FAISS Vector Store & Embedding logic
│   ├── chains.py          # LangChain LCEL RAG implementation
│   └── main.py            # Unified Entry Point
├── data/                  # Raw source documents (PDF/CSV)
├── vector_store/          # Local FAISS index persistence
├── .env                   # DASHSCOPE_API_KEY & Local Environment Paths
└── requirements.txt
```
## Quick Start

### 1. Prerequisites & Environment
We recommend using **Conda** to manage a clean environment for this project.
```bash
# Create and activate the environment
conda create -n a2_env python=3.11
conda activate a2_env

# Install core dependencies
pip install mcp openai langchain_community faiss-cpu python-dotenv requests
```
### Configuration (.env)
```bash
# Your Aliyun DashScope API Key
DASHSCOPE_API_KEY="sk-xxxxxxxxxxxxxxxxxxxx"

# Essential for local module discovery
PYTHONPATH="/Users/zimin/Develop/VScode_Project/RAG-Agent-Explorer"
```
### Launch the Agent (MCP)

Start the unified MCP Client. It will automatically spawn the MCP Server as a subprocess and establish a Stdio connection:
```bash
python src/mcp_client.py
```