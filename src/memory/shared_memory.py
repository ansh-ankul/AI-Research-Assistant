"""
Shared memory store using FAISS for agent collaboration.
Enables agents to store and retrieve findings for cross-referencing.
"""
import os
import json
import pickle
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss
import pandas as pd
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from src.config import settings


class SharedMemory:
    """
    FAISS-based shared memory store for agent collaboration.
    Stores agent findings with semantic search capabilities.
    """
    
    def __init__(self, index_path: Optional[str] = None):
        """Initialize the shared memory store."""
        self.index_path = index_path or settings.MEMORY_INDEX_PATH
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY
        )
        self.embedding_dim = 1536  # text-embedding-3-small dimension
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        self.documents: List[Document] = []
        self.metadata: List[Dict[str, Any]] = []
        
        # Load existing index if available
        self._load_index()
    
    def _load_index(self) -> None:
        """Load existing FAISS index and documents if available."""
        if os.path.exists(f"{self.index_path}.index"):
            try:
                # Load FAISS index
                self.index = faiss.read_index(f"{self.index_path}.index")
                
                # Load documents and metadata
                with open(f"{self.index_path}.docs", "rb") as f:
                    self.documents = pickle.load(f)
                
                with open(f"{self.index_path}.meta", "rb") as f:
                    self.metadata = pickle.load(f)
                
                print(f"Loaded existing memory with {len(self.documents)} documents")
            except Exception as e:
                print(f"Error loading existing index: {e}")
                print("Starting with fresh memory store")
    
    def _save_index(self) -> None:
        """Save FAISS index and documents to disk."""
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, f"{self.index_path}.index")
            
            # Save documents and metadata
            with open(f"{self.index_path}.docs", "wb") as f:
                pickle.dump(self.documents, f)
            
            with open(f"{self.index_path}.meta", "wb") as f:
                pickle.dump(self.metadata, f)
                
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def store_finding(
        self, 
        content: str, 
        agent_name: str, 
        source_url: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Store a finding from an agent in the shared memory.
        
        Args:
            content: The content to store
            agent_name: Name of the agent storing the finding
            source_url: Optional URL of the source
            metadata: Additional metadata to store
            
        Returns:
            Document ID for the stored finding
        """
        # Create document
        doc_metadata = {
            "agent": agent_name,
            "source_url": source_url,
            "timestamp": str(pd.Timestamp.now()),
            **(metadata or {})
        }
        
        document = Document(
            page_content=content,
            metadata=doc_metadata
        )
        
        # Generate embedding
        embedding = self.embeddings.embed_query(content)
        embedding_array = np.array([embedding], dtype=np.float32)
        
        # Add to FAISS index
        self.index.add(embedding_array)
        self.documents.append(document)
        self.metadata.append(doc_metadata)
        
        # Save to disk
        self._save_index()
        
        doc_id = len(self.documents) - 1
        print(f"Stored finding from {agent_name} (ID: {doc_id})")
        return str(doc_id)
    
    def search_similar(
        self, 
        query: str, 
        k: int = 5,
        agent_filter: Optional[str] = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar findings in the memory store.
        
        Args:
            query: Search query
            k: Number of results to return
            agent_filter: Optional filter by agent name
            
        Returns:
            List of (document, similarity_score) tuples
        """
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        query_array = np.array([query_embedding], dtype=np.float32)
        
        # Search FAISS index
        scores, indices = self.index.search(query_array, min(k, self.index.ntotal))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # Invalid index
                continue
                
            doc = self.documents[idx]
            
            # Apply agent filter if specified
            if agent_filter and doc.metadata.get("agent") != agent_filter:
                continue
                
            results.append((doc, float(score)))
        
        return results
    
    def get_all_findings(self, agent_filter: Optional[str] = None) -> List[Document]:
        """
        Get all findings from the memory store.
        
        Args:
            agent_filter: Optional filter by agent name
            
        Returns:
            List of documents
        """
        if agent_filter:
            return [
                doc for doc in self.documents 
                if doc.metadata.get("agent") == agent_filter
            ]
        return self.documents.copy()
    
    def get_finding_by_id(self, doc_id: str) -> Optional[Document]:
        """Get a specific finding by its ID."""
        try:
            idx = int(doc_id)
            if 0 <= idx < len(self.documents):
                return self.documents[idx]
        except (ValueError, IndexError):
            pass
        return None
    
    def clear_memory(self) -> None:
        """Clear all findings from memory."""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.documents.clear()
        self.metadata.clear()
        self._save_index()
        print("Memory store cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the memory store."""
        agent_counts = {}
        for doc in self.documents:
            agent = doc.metadata.get("agent", "unknown")
            agent_counts[agent] = agent_counts.get(agent, 0) + 1
        
        return {
            "total_documents": len(self.documents),
            "index_size": self.index.ntotal,
            "agent_counts": agent_counts
        }


# Global shared memory instance
shared_memory = SharedMemory()
