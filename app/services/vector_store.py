"""ChromaDB vector store service for storing and querying embeddings."""
import logging
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

from app.services.embeddings import EmbeddingsService

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-based vector store for document embeddings."""
    
    def __init__(
        self,
        collection_name: str = "customer_support",
        persist_directory: Optional[str] = None
    ):
        """Initialize the vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database (default: in-memory)
        """
        self.collection_name = collection_name
        self.embeddings_service = EmbeddingsService()
        
        # Initialize ChromaDB client
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
            logger.info(f"Initialized persistent ChromaDB at {persist_directory}")
        else:
            self.client = chromadb.Client()
            logger.info("Initialized in-memory ChromaDB")
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Customer support knowledge base"}
        )
        logger.info(f"Using collection: {collection_name}")
    
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        text_key: str = 'text',
        metadata_key: str = 'metadata'
    ) -> int:
        """Add documents to the vector store.
        
        Args:
            documents: List of document dictionaries
            text_key: Key containing the text to embed
            metadata_key: Key containing metadata dict
            
        Returns:
            Number of documents added
        """
        if not documents:
            logger.warning("No documents to add")
            return 0
        
        texts = []
        metadatas = []
        ids = []
        
        for i, doc in enumerate(documents):
            text = doc.get(text_key, '')
            if not text or not text.strip():
                continue
                
            texts.append(text)
            
            # Prepare metadata (ChromaDB only supports string, int, float, bool)
            metadata = doc.get(metadata_key, {})
            clean_metadata = self._clean_metadata(metadata)
            metadatas.append(clean_metadata)
            
            # Generate unique ID
            doc_id = f"doc_{i}_{hash(text) % 1000000}"
            ids.append(doc_id)
        
        if not texts:
            logger.warning("No valid texts found in documents")
            return 0
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} documents...")
        embeddings = [self.embeddings_service.get_embedding(text) for text in texts]
        
        # Add to ChromaDB in batches (ChromaDB has a max batch size limit)
        batch_size = 5000
        total_added = 0
        
        logger.info(f"Adding {len(texts)} documents to ChromaDB in batches of {batch_size}...")
        for i in range(0, len(texts), batch_size):
            batch_end = min(i + batch_size, len(texts))
            batch_texts = texts[i:batch_end]
            batch_embeddings = embeddings[i:batch_end]
            batch_metadatas = metadatas[i:batch_end]
            batch_ids = ids[i:batch_end]
            
            logger.info(f"Adding batch {i//batch_size + 1} ({len(batch_texts)} documents)...")
            self.collection.add(
                embeddings=batch_embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
            total_added += len(batch_texts)
        
        logger.info(f"Successfully added {total_added} documents to {self.collection_name}")
        return total_added
    
    def query(
        self,
        query_text: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Query the vector store.
        
        Args:
            query_text: Query string
            n_results: Number of results to return
            filter_metadata: Optional metadata filter
            
        Returns:
            Dictionary with 'documents', 'metadatas', 'distances', 'ids'
        """
        # Generate query embedding
        query_embedding = self.embeddings_service.get_embedding(query_text)
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_metadata
        )
        
        logger.info(f"Query returned {len(results['ids'][0])} results")
        return {
            'documents': results['documents'][0],
            'metadatas': results['metadatas'][0],
            'distances': results['distances'][0],
            'ids': results['ids'][0]
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store.
        
        Returns:
            Dictionary with collection stats
        """
        count = self.collection.count()
        return {
            'collection_name': self.collection_name,
            'document_count': count,
            'metadata': self.collection.metadata
        }
    
    def _clean_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Clean metadata to be ChromaDB compatible.
        
        Args:
            metadata: Original metadata dict
            
        Returns:
            Cleaned metadata with only supported types
        """
        clean = {}
        for key, value in metadata.items():
            # ChromaDB only supports string, int, float, bool
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = str(value)
        return clean
    
    def delete_collection(self):
        """Delete the current collection."""
        self.client.delete_collection(name=self.collection_name)
        logger.info(f"Deleted collection: {self.collection_name}")
    
    def reset(self):
        """Reset the collection (delete and recreate)."""
        try:
            self.delete_collection()
        except:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Customer support knowledge base"}
        )
        logger.info(f"Reset collection: {self.collection_name}")


__all__ = ["VectorStore"]
