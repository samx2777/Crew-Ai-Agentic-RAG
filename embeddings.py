"""
Embedding utilities for the Agentic RAG system.
Handles text embedding generation using SentenceTransformers.
"""

import os
from sentence_transformers import SentenceTransformer
from typing import List, Union


class EmbeddingManager:
    """Manages text embeddings using SentenceTransformers."""
    
    def __init__(self, model_name: str = "mixedbread-ai/mxbai-embed-large-v1"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the SentenceTransformer model."""
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("Embedding model loaded successfully")
        except Exception as e:
            print(f"Error loading embedding model: {e}")
            raise
    
    def embed_text(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for the given text(s).
        
        Args:
            text: Single text string or list of text strings
            
        Returns:
            List of embeddings (single embedding for string input, 
            list of embeddings for list input)
        """
        if not self.model:
            raise ValueError("Embedding model not loaded")
        
        if isinstance(text, str):
            return self.model.encode(text).tolist()
        elif isinstance(text, list):
            return [self.model.encode(t).tolist() for t in text]
        else:
            raise ValueError("Text input must be a string or list of strings")
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts efficiently.
        
        Args:
            texts: List of text strings
            batch_size: Number of texts to process at once
            
        Returns:
            List of embeddings
        """
        if not self.model:
            raise ValueError("Embedding model not loaded")
        
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch)
            embeddings.extend([emb.tolist() for emb in batch_embeddings])
        
        return embeddings


# Global embedding manager instance
_embedding_manager = None


def get_embedding_manager(model_name: str = None) -> EmbeddingManager:
    """
    Get or create the global embedding manager instance.
    
    Args:
        model_name: Optional model name to use (only used on first call)
        
    Returns:
        EmbeddingManager instance
    """
    global _embedding_manager
    
    if _embedding_manager is None:
        if model_name is None:
            model_name = os.getenv("EMBEDDING_MODEL", "mixedbread-ai/mxbai-embed-large-v1")
        _embedding_manager = EmbeddingManager(model_name)
    
    return _embedding_manager


def embed_text(text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
    """
    Convenience function to generate embeddings.
    
    Args:
        text: Single text string or list of text strings
        
    Returns:
        List of embeddings
    """
    manager = get_embedding_manager()
    return manager.embed_text(text)