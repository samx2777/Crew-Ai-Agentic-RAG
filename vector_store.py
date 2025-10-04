"""
Vector database setup and management using ChromaDB.
Handles data storage, retrieval, and similarity search operations.
"""

import os
import pandas as pd
import chromadb
from typing import List, Dict, Any, Optional
from embeddings import embed_text


class VectorStoreManager:
    """Manages ChromaDB vector store operations."""
    
    def __init__(self, db_path: str = "chroma_multi_store"):
        """
        Initialize the vector store manager.
        
        Args:
            db_path: Path to the ChromaDB persistent storage
        """
        self.db_path = db_path
        self.client = None
        self.collections = {}
        self._init_client()
    
    def _init_client(self):
        """Initialize the ChromaDB client."""
        try:
            print(f"Initializing ChromaDB client at: {self.db_path}")
            self.client = chromadb.PersistentClient(path=self.db_path)
            print("ChromaDB client initialized successfully")
        except Exception as e:
            print(f"Error initializing ChromaDB client: {e}")
            raise
    
    def create_collection(self, collection_name: str) -> chromadb.Collection:
        """
        Create or get a collection in ChromaDB.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            ChromaDB collection object
        """
        try:
            collection = self.client.get_or_create_collection(collection_name)
            self.collections[collection_name] = collection
            print(f"Collection '{collection_name}' created/retrieved successfully")
            return collection
        except Exception as e:
            print(f"Error creating collection '{collection_name}': {e}")
            raise
    
    def populate_collection_from_dataframe(
        self, 
        collection_name: str, 
        df: pd.DataFrame, 
        text_column: str,
        metadata_columns: Optional[List[str]] = None
    ):
        """
        Populate a collection with data from a pandas DataFrame.
        
        Args:
            collection_name: Name of the collection
            df: DataFrame containing the data
            text_column: Name of the column containing text to embed
            metadata_columns: List of columns to include as metadata
        """
        collection = self.create_collection(collection_name)
        
        if metadata_columns is None:
            metadata_columns = [col for col in df.columns if col != text_column]
        
        print(f"Populating collection '{collection_name}' with {len(df)} documents...")
        
        for idx, row in df.iterrows():
            # Create text content
            text_content = str(row[text_column])
            
            # Generate embedding
            embedding = embed_text(text_content)
            
            # Create metadata
            metadata = {}
            for col in metadata_columns:
                if col in df.columns:
                    metadata[col] = str(row[col])
            
            # Add to collection
            collection.add(
                documents=[text_content],
                embeddings=[embedding],
                metadatas=[metadata],
                ids=[f"{collection_name}_{idx}"]
            )
        
        print(f"Successfully populated collection '{collection_name}' with {len(df)} documents")
    
    def search_collection(
        self, 
        collection_name: str, 
        query: str, 
        n_results: int = 3
    ) -> Dict[str, List[Any]]:
        """
        Search a collection for similar documents.
        
        Args:
            collection_name: Name of the collection to search
            query: Query text
            n_results: Number of results to return
            
        Returns:
            Dictionary containing search results
        """
        if collection_name not in self.collections:
            self.create_collection(collection_name)
        
        collection = self.collections[collection_name]
        
        # Generate query embedding
        query_embedding = embed_text(query)
        
        # Search collection
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return results
    
    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """
        Get information about a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary containing collection information
        """
        if collection_name not in self.collections:
            self.create_collection(collection_name)
        
        collection = self.collections[collection_name]
        count = collection.count()
        
        return {
            "name": collection_name,
            "document_count": count,
            "collection_object": collection
        }


# Global vector store manager instance
_vector_store_manager = None


def get_vector_store_manager(db_path: str = None) -> VectorStoreManager:
    """
    Get or create the global vector store manager instance.
    
    Args:
        db_path: Optional database path (only used on first call)
        
    Returns:
        VectorStoreManager instance
    """
    global _vector_store_manager
    
    if _vector_store_manager is None:
        if db_path is None:
            db_path = os.getenv("CHROMA_DB_PATH", "chroma_multi_store")
        _vector_store_manager = VectorStoreManager(db_path)
    
    return _vector_store_manager


def initialize_vector_stores(
    catalog_df: pd.DataFrame,
    support_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    profit_df: pd.DataFrame
):
    """
    Initialize all vector stores with data.
    
    Args:
        catalog_df: Product catalog DataFrame
        support_df: Support knowledge base DataFrame
        orders_df: Orders DataFrame
        profit_df: Profit statement DataFrame
    """
    manager = get_vector_store_manager()
    
    # Populate catalog collection
    if not catalog_df.empty:
        manager.populate_collection_from_dataframe(
            "catalog", 
            catalog_df, 
            "product_name"  # Assuming this is the main text column
        )
    
    # Populate support collection
    if not support_df.empty:
        manager.populate_collection_from_dataframe(
            "support_kb", 
            support_df, 
            "question"  # Assuming this contains Q&A content
        )
    
    # Populate orders collection
    if not orders_df.empty:
        # Create a combined text field for better searchability
        orders_df_copy = orders_df.copy()
        orders_df_copy['searchable_text'] = (
            "Order ID: " + orders_df_copy['order_id'].astype(str) + 
            ", Customer: " + orders_df_copy['customer_name'].astype(str) + 
            ", Product: " + orders_df_copy['product'].astype(str) + 
            ", Date: " + orders_df_copy['order_date'].astype(str) + 
            ", Status: " + orders_df_copy['status'].astype(str) + 
            ", Total: $" + orders_df_copy['total'].astype(str)
        )
        
        manager.populate_collection_from_dataframe(
            "orders", 
            orders_df_copy, 
            "searchable_text"  # Combined searchable field for orders
        )
    
    # Populate profit statement collection
    if not profit_df.empty:
        # Create a combined text field for better searchability
        profit_df_copy = profit_df.copy()
        profit_df_copy['searchable_text'] = (
            "Year: " + profit_df_copy['year'].astype(str) + 
            ", Month: " + profit_df_copy['month'].astype(str) + 
            ", Profit: $" + profit_df_copy['profit'].astype(str) + 
            ", Expenses: $" + profit_df_copy['expenses'].astype(str) + 
            ", Total Amount: $" + profit_df_copy['amount'].astype(str) + 
            ", Hot Selling Product: " + profit_df_copy['hot_selling_product'].astype(str)
        )
        
        manager.populate_collection_from_dataframe(
            "profit_statement", 
            profit_df_copy, 
            "searchable_text"  # Combined searchable field for profit statements
        )