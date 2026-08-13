import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class AgriRAGEngine:
    def __init__(self, kb_file_path: str = "knowledge_base.txt"):
        
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.documents = []
        
        
        self._load_knowledge_base(kb_file_path)
        
        
        self.embeddings = self.encoder.encode(self.documents, convert_to_numpy=True)
        self.dimension = self.embeddings.shape[1]
        
       
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(self.embeddings.astype(np.float32))

    def _load_knowledge_base(self, file_path: str):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            
            chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
            self.documents = chunks
        except FileNotFoundError:
            self.documents = [
                "During summer heat stress in broilers, increase ventilation and supply Vitamin C/electrolytes in water.",
                "Early Blight in tomatoes presents concentric dark leaf spots. Treat with Copper Oxychloride fungicide spray.",
                "High ammonia in poultry sheds damages respiratory systems. Turn litter twice daily and apply dry shavings."
            ]

    def retrieve(self, query: str, top_k: int = 2):
        
        query_vector = self.encoder.encode([query], convert_to_numpy=True).astype(np.float32)
        
        
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                results.append({
                    "context": self.documents[idx],
                    "similarity_distance": round(float(dist), 4)
                })
        return results

    def generate_advisory(self, query: str, top_k: int = 2):
        contexts = self.retrieve(query, top_k=top_k)
        
        if not contexts:
            return {
                "query": query,
                "advisory": "No direct domain knowledge found for this query.",
                "retrieved_sources": []
            }

        
        source_texts = [item["context"] for item in contexts]
        combined_context = " ".join(source_texts)
        
        advisory_response = f"Official ALO Domain Guidance: {combined_context}"
        
        return {
            "query": query,
            "alo_advisory_response": advisory_response,
            "retrieved_contexts": contexts
        }

if __name__ == "__main__":
    
    engine = AgriRAGEngine()
    test_res = engine.generate_advisory("How to manage high ammonia in poultry shed?")
    print("RAG Engine Test Output:")
    print(test_res)