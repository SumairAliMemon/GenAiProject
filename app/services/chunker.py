"""Text chunking service for splitting documents into semantic chunks."""
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class TextChunker:
    """Split text into smaller chunks for embedding and retrieval."""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: List[str] = None
    ):
        """Initialize the text chunker.
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to split on (default: ['\n\n', '\n', '. ', ' '])
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ['\n\n', '\n', '. ', ' ']
        
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Split text into chunks.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        if not text or not text.strip():
            return []
            
        chunks = []
        current_chunk = ""
        
        # Split text by separators
        segments = self._split_by_separators(text)
        
        for segment in segments:
            # If adding this segment exceeds chunk size
            if len(current_chunk) + len(segment) > self.chunk_size:
                if current_chunk:
                    # Save current chunk
                    chunks.append({
                        'text': current_chunk.strip(),
                        'metadata': metadata or {}
                    })
                    
                    # Keep overlap for next chunk
                    if self.chunk_overlap > 0:
                        current_chunk = current_chunk[-self.chunk_overlap:]
                    else:
                        current_chunk = ""
                
                # If segment itself is larger than chunk_size, split it
                if len(segment) > self.chunk_size:
                    # Split large segment into smaller pieces
                    for i in range(0, len(segment), self.chunk_size - self.chunk_overlap):
                        piece = segment[i:i + self.chunk_size]
                        if piece.strip():
                            chunks.append({
                                'text': piece.strip(),
                                'metadata': metadata or {}
                            })
                    current_chunk = ""
                else:
                    current_chunk = segment
            else:
                current_chunk += segment
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': metadata or {}
            })
        
        logger.info(f"Created {len(chunks)} chunks from text of length {len(text)}")
        return chunks
    
    def _split_by_separators(self, text: str) -> List[str]:
        """Split text using the configured separators.
        
        Args:
            text: Text to split
            
        Returns:
            List of text segments
        """
        segments = [text]
        
        for separator in self.separators:
            new_segments = []
            for segment in segments:
                parts = segment.split(separator)
                for i, part in enumerate(parts):
                    new_segments.append(part)
                    # Add separator back except for last part
                    if i < len(parts) - 1:
                        new_segments.append(separator)
            segments = new_segments
        
        return [s for s in segments if s]
    
    def chunk_documents(
        self,
        documents: List[Dict[str, Any]],
        text_key: str = 'text',
        metadata_keys: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Chunk multiple documents.
        
        Args:
            documents: List of document dictionaries
            text_key: Key in document dict containing the text to chunk
            metadata_keys: Keys to extract as metadata for each chunk
            
        Returns:
            List of chunks with text and metadata
        """
        all_chunks = []
        metadata_keys = metadata_keys or []
        
        for doc in documents:
            text = doc.get(text_key, '')
            if not text:
                continue
                
            # Extract metadata
            metadata = {key: doc.get(key, '') for key in metadata_keys}
            metadata['doc_id'] = doc.get('id', len(all_chunks))
            
            # Chunk the document
            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
        return all_chunks


__all__ = ["TextChunker"]
