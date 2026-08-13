## 📌 Project Overview
The **ALO Domain Knowledge RAG System** is a domain-specific Retrieval-Augmented Generation engine designed to provide verified, context-backed agricultural and poultry management advisories. By indexing official manuals into a dense vector space using FAISS, the system performs real-time semantic similarity searches to eliminate AI hallucinations and deliver accurate, actionable guidance.

---

## 🛠️ Tech Stack
* **Framework:** FastAPI / Uvicorn (REST API)
* **Vector Store:** FAISS (Facebook AI Similarity Search - `IndexFlatL2`)
* **Embedding Model:** `all-MiniLM-L6-v2` (`SentenceTransformers` - 384-dimensional dense vectors)
* **Data Processing:** Python, NumPy, PyTorch

---

## 🔄 End-to-End Architecture & Workflow

1. **Knowledge Base Ingestion & Chunking**
   * Raw domain records (`knowledge_base.txt`) containing guidelines for poultry management, heat stress, disease control, and litter treatment are ingested.
   * Text is parsed and split into discrete, semantically meaningful knowledge chunks.

2. **Dense Semantic Embedding Generation**
   * Each text chunk is passed through the `all-MiniLM-L6-v2` SentenceTransformer model.
   * Chunks are transformed into 384-dimensional floating-point vector representations capturing deep semantic context beyond keyword matching.

3. **FAISS Vector Indexing**
   * The generated embeddings are stored inside a FAISS `IndexFlatL2` vector index.
   * This enables sub-millisecond similarity searches across large vector spaces on CPU architectures.

4. **Query Embedding & Semantic Search (Runtime)**
   * When a user submits a prompt via the `/query-alo` endpoint (e.g., *"How do I handle high ammonia gas?"*), the query is converted into a vector in the exact same 384-dimensional space.
   * FAISS calculates the L2 Euclidean distance between the query vector and stored document vectors to retrieve the Top-$K$ nearest semantic matches.

5. **Grounded Advisory Assembly**
   * The retrieved context chunks are assembled into a structured advisory response payload.
   * The system grounds every recommendation in retrieved domain facts, ensuring factual consistency and high reliability.