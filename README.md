# SwiftSearch: A Local-First Taylor Swift Lyric Intelligence Engine

SwiftSearch is an offline lyric intelligence app for Taylor Swift’s discography. It combines exact lyric lookup, typo-tolerant search, album and corpus statistics, word/phrase frequency analysis, and semantic Retrieval-Augmented Generation (RAG) for thematic questions. The system runs entirely offline using a local LLM and local vector indexing.

## 🚀 Key Technical Features
*   **Local-First Architecture:** Zero API dependency. Powered by **Ollama** (`qwen2.5:3b`) and local vector embeddings.
*   **Data Pipeline Engineering:** Implemented a robust cleaning pipeline using Regex to neutralize scraping artifacts, paired with **Metadata-Enriched Chunking** to improve retrieval relevance.
*   **Performance Optimized:** Developed using `uv` for high-speed dependency management and strict environment isolation.
*   **Advanced Retrieval:** Utilizes `ChromaDB` for persistent storage with support for Maximal Marginal Relevance (MMR) to ensure diverse and accurate lyrical retrieval.
*   **Lyric Intelligence Layer:** Adds exact phrase search, fuzzy typo correction, album-wise aggregation, word/phrase frequency analysis, and corpus statistics for factual lyric questions.

## 🏗️ System Architecture
The application uses a routed query pipeline:
1.  **Ingestion:** Raw lyrical text files undergo regex-based normalization, followed by chunking where album and track metadata are injected directly into the content for better vector alignment.
2.  **Indexing:** Context-enriched stanzas are vectorized using `all-MiniLM-L6-v2` and indexed in a local `ChromaDB` instance.
3.  **Routing:** Questions are classified into exact lyric lookup, frequency analysis, album dashboards, corpus stats, or semantic interpretation.
4.  **Deterministic Tools:** Exact mentions, typo-tolerant matches, counts, longest-song queries, and album-level summaries are answered from direct corpus analysis instead of embeddings alone.
5.  **RAG Fallback:** The local LLM synthesizes retrieved chunks to provide grounded, citation-backed answers for thematic and interpretive questions.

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
