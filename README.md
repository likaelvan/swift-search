# SwiftSearch: A Local-First Musicology RAG Engine

SwiftSearch is an end-to-end Retrieval-Augmented Generation (RAG) application designed for the semantic exploration of Taylor Swift’s discography. Built with a focus on privacy and efficiency, the system runs entirely offline using quantized Large Language Models and local vector indexing.

## 🚀 Key Technical Features
*   **Local-First Architecture:** Zero API dependency. Powered by **Ollama** (`qwen2.5:3b`) and local vector embeddings.
*   **Data Pipeline Engineering:** Implemented a robust cleaning pipeline using Regex to neutralize scraping artifacts, paired with **Metadata-Enriched Chunking** to improve retrieval relevance.
*   **Performance Optimized:** Developed using `uv` for high-speed dependency management and strict environment isolation.
*   **Advanced Retrieval:** Utilizes `ChromaDB` for persistent storage with support for Maximal Marginal Relevance (MMR) to ensure diverse and accurate lyrical retrieval.

## 🏗️ System Architecture
The application follows a standard RAG design pattern:
1.  **Ingestion:** Raw lyrical text files undergo regex-based normalization, followed by chunking where album and track metadata are injected directly into the content for better vector alignment.
2.  **Indexing:** Context-enriched stanzas are vectorized using `all-MiniLM-L6-v2` and indexed in a local `ChromaDB` instance.
3.  **Retrieval:** LangChain orchestrates context-aware retrieval, fetching relevant stanzas based on user intent.
4.  **Generation:** The local LLM synthesizes retrieved chunks to provide grounded, citation-backed answers.

## 🛠️ Tech Stack
*   **Language:** Python 3.12
*   **Orchestration:** LangChain, LangChain-Ollama, LangChain-Chroma
*   **LLM:** Qwen2.5 (3B) via Ollama
*   **Embeddings:** HuggingFace `all-MiniLM-L6-v2`
*   **Dependency Management:** `uv`

## 🚀 Getting Started

### 1. Prerequisites
Ensure [Ollama](https://ollama.com/) is installed and the model is pulled:
`ollama pull qwen2.5:3b` 

### 2. Setup
# Clone the repository
`git clone [https://github.com/yourusername/swift-search.git](https://github.com/yourusername/swift-search.git)`
`cd swift-search`

# Install dependencies
`uv sync`

# Ingest data (ensure lyrics are in data/Albums/)
`uv run ingest.py`

# Launch the engine
`uv run app.py`
