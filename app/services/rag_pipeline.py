"""RAG pipeline for retrieving context and generating answers.

This provides an async `answer(query)` method that:
1. Retrieves relevant documents from ChromaDB vector store
2. Assembles context from top results
3. Uses Google Gemini Flash LLM to generate a conversational response
"""
import asyncio
import logging
from typing import Dict, List, Any, Optional

from app.services.vector_store import VectorStore
from app.core.config import GEMINI_API_KEY, GEMINI_MODEL_NAME

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("google-generativeai not installed. Install with: pip install google-generativeai")

if not GEMINI_AVAILABLE:
    logger = logging.getLogger(__name__)
else:
    logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        collection_name: str = "customer_support",
        persist_directory: str = "./chroma_db",
        top_k: int = 5,
        confidence_threshold: float = 1.2,  # Increased from 0.8 to be more lenient
        use_llm: bool = True
    ):
        """Initialize RAG pipeline with vector store and LLM.
        
        Args:
            collection_name: ChromaDB collection name
            persist_directory: Path to ChromaDB persistence
            top_k: Number of results to retrieve
            confidence_threshold: Maximum distance for confident results (lower is better)
            use_llm: Whether to use LLM for response generation (True) or return raw context (False)
        """
        self.top_k = top_k
        self.confidence_threshold = confidence_threshold
        self.use_llm = use_llm  # Enable/disable LLM based on parameter
        
        # Initialize vector store
        logger.info("Initializing RAG pipeline with vector store...")
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        
        # Initialize Gemini LLM if enabled
        self.gemini_model = None
        self.conversation_history = []  # Store conversation context
        if self.use_llm:
            self._init_llm()
        
        # Get stats
        stats = self.vector_store.get_stats()
        logger.info(f"Vector store ready: {stats['document_count']} documents")
        self._ready = True

    def _init_llm(self):
        """Initialize Google Gemini Flash LLM for response generation."""
        if not GEMINI_AVAILABLE:
            logger.error("google-generativeai package not installed. Install with: pip install google-generativeai")
            self.use_llm = False
            return
        
        if not GEMINI_API_KEY:
            logger.error("GEMINI_API_KEY not found in environment variables. Please set it in your .env file.")
            logger.error("Get your API key from: https://ai.google.dev/")
            self.use_llm = False
            return
        
        try:
            logger.info(f"Initializing Google Gemini Flash LLM (model: {GEMINI_MODEL_NAME})...")
            
            # Configure Gemini API
            genai.configure(api_key=GEMINI_API_KEY)
            
            # Initialize the model
            self.gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
            
            logger.info(f"Gemini LLM initialized successfully ({GEMINI_MODEL_NAME})")
            
        except Exception as e:
            logger.error(f"Failed to initialize Gemini LLM: {e}. Falling back to raw context.")
            logger.error("Make sure GEMINI_API_KEY is valid and you have internet connection.")
            self.use_llm = False
            self.gemini_model = None

    async def _generate_with_llm(self, query: str, context: str) -> str:
        """Generate a response using Google Gemini Flash LLM.
        
        Args:
            query: User question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        if not self.gemini_model:
            logger.error("Gemini model not initialized. Falling back to raw context.")
            return self._fallback_response(query, context)
        
        # Format conversation history
        conversation_text = ""
        if self.conversation_history:
            conversation_text = "\n\n".join([
                f"User: {item['user']}\nAssistant: {item['assistant']}"
                for item in self.conversation_history[-5:]  # Last 5 exchanges for better context
            ])
        else:
            conversation_text = "No previous conversation"
        
        # Build the prompt for Gemini
        prompt = f"""You are a friendly and helpful customer support assistant. Use the provided context to answer the customer's question.

Context from knowledge base:
{context}

Previous conversation:
{conversation_text}

Customer question: {query}

Instructions:
- Be warm, helpful, and conversational
- Provide clear, accurate answers based on the context provided
- If the context doesn't contain enough information, politely say so
- If they need to cancel/refund/change orders, say "I'll need to connect you with our customer service team for that. Please contact our helpline."
- Keep responses concise but complete (2-4 sentences typically)
- Be natural and friendly
- Reference the conversation history if relevant

Response:"""
        
        try:
            logger.info("Generating response with Gemini Flash...")
            
            # Generate response asynchronously
            response = await asyncio.to_thread(
                self.gemini_model.generate_content,
                prompt,
                generation_config={
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 40,
                    "max_output_tokens": 512,
                }
            )
            
            # Extract the text from response
            answer = response.text.strip() if response.text else ""
            
            if not answer:
                logger.warning("Gemini returned empty response, using fallback")
                return self._fallback_response(query, context)
            
            logger.info(f"Gemini generated response: {answer[:100]}...")
            return answer
            
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}")
            logger.info("Falling back to context-based response")
            return self._fallback_response(query, context)
    
    def _fallback_response(self, query: str, context: str) -> str:
        """Fallback response when LLM is unavailable."""
        query_lower = query.lower()
        if any(word in query_lower for word in ['cancel', 'refund', 'update', 'track', 'my order', 'my purchase']):
            return ("Sorry, I cannot perform actions like canceling or updating orders directly. "
                   "Please contact our customer service helpline who can assist you with your request immediately.")
        
        # For information requests, make the context conversational
        if len(context) > 300:
            clean_context = context[:300] + "..."
        else:
            clean_context = context
            
        return f"Based on our support information: {clean_context} Feel free to reach out if you need any additional assistance!"

    async def answer(self, query: str) -> str:
        """Answer a user query using retrieval from vector store and LLM generation.
        
        Args:
            query: User question
            
        Returns:
            Conversational answer text
        """
        if not query or not query.strip():
            return "Please provide a valid question."
        
        # Mimic async behavior
        await asyncio.sleep(0)
        
        # Retrieve relevant documents
        logger.info(f"Processing query: {query[:50]}...")
        results = self.vector_store.query(query, n_results=self.top_k)
        
        # Check if we have results
        if not results['documents']:
            return "I couldn't find relevant information to answer your question. Please try rephrasing or contact customer support directly."
        
        # Check confidence (distance - lower is better, typically 0.0 to 2.0)
        best_distance = results['distances'][0]
        logger.info(f"Best match distance: {best_distance:.4f}")
        
        if best_distance > self.confidence_threshold:
            logger.info(f"Low confidence ({best_distance:.4f} > {self.confidence_threshold}), but still providing helpful response")
            # Instead of rejecting, provide the best available answer with a disclaimer
            # Extract the best context and make it conversational
            if "Answer:" in results['documents'][0]:
                raw_answer = results['documents'][0].split("Answer:", 1)[1].strip()
            else:
                raw_answer = results['documents'][0].strip()
            
            # Make it conversational with a confidence disclaimer
            if len(raw_answer) > 200:
                raw_answer = raw_answer[:200] + "..."
            
            return f"I found some information that might help: {raw_answer} However, I'm not completely certain this fully answers your question. Feel free to contact our support team if you need more specific assistance!"
        
        # Extract context from top results
        # Combine top results for better context
        context_parts = []
        for doc in results['documents'][:min(3, len(results['documents']))]:  # Use top 3 for context
            if "Answer:" in doc:
                clean_doc = doc.split("Answer:", 1)[1].strip()
            else:
                clean_doc = doc.strip()
            clean_doc = clean_doc.replace("{{", "").replace("}}", "")
            context_parts.append(clean_doc)
        
        context = "\n\n".join(context_parts)
        
        # Use LLM to generate response if enabled, otherwise return raw context
        if self.use_llm and self.gemini_model is not None:
            logger.info("Using Gemini LLM to generate response from retrieved context")
            answer = await self._generate_with_llm(query, context)
            
            # Update conversation history
            self.conversation_history.append({
                'user': query,
                'assistant': answer
            })
            # Keep only last 10 exchanges to avoid memory issues
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
        else:
            # Fallback to direct RAG answer
            best_doc = results['documents'][0]
            if "Answer:" in best_doc:
                answer = best_doc.split("Answer:", 1)[1].strip()
            else:
                answer = best_doc.strip()
            
            # Clean up the answer - remove any formatting artifacts
            answer = answer.replace("{{", "").replace("}}", "")
            
            # For action requests, provide a simple redirect message
            query_lower = query.lower()
            if any(word in query_lower for word in ['cancel', 'refund', 'update', 'track', 'my order', 'my purchase']):
                answer = "Sorry, please contact our customer service helpline for assistance with that."
            
            logger.info(f"Returning direct RAG answer (LLM disabled)")
        
        metadata = results['metadatas'][0]
        logger.info(f"Answer generated from category: {metadata.get('category', 'unknown')}")
        
        return answer
    
    def clear_conversation_history(self):
        """Clear the conversation history."""
        self.conversation_history = []
        logger.info("Conversation history cleared")
    
    async def answer_with_context(self, query: str, n_results: int = 4) -> Dict[str, Any]:
        """Answer with additional context for debugging and return top `n_results`.
        
        Args:
            query: User question
            n_results: Number of retrieved results to return (defaults to 4)
            
        Returns:
            Dictionary with answer, retrieved docs, metadata, distances
        """
        if not query or not query.strip():
            return {
                "answer": "Please provide a valid question.",
                "retrieved": [],
                "confidence": 0.0
            }

        await asyncio.sleep(0)

        # Retrieve relevant documents (ask vector store for n_results)
        results = self.vector_store.query(query, n_results=n_results)

        if not results['documents']:
            return {
                "answer": "I couldn't find relevant information to answer your question.",
                "retrieved": [],
                "confidence": 0.0
            }

        # Use the best distance (index 0) to estimate confidence
        best_distance = results['distances'][0] if results['distances'] else 1.0

        # Combine top results for context
        context_parts = []
        for doc in results['documents'][:min(3, len(results['documents']))]:  # Use top 3 for context
            if "Answer:" in doc:
                clean_doc = doc.split("Answer:", 1)[1].strip()
            else:
                clean_doc = doc.strip()
            clean_doc = clean_doc.replace("{{", "").replace("}}", "")
            context_parts.append(clean_doc)
        
        context = "\n\n".join(context_parts)

        # Use LLM to generate response if enabled, otherwise return raw context
        llm_used = False
        if self.use_llm and self.gemini_model is not None:
            logger.info("Using Gemini LLM to generate response from retrieved context")
            answer = await self._generate_with_llm(query, context)
            llm_used = True
            
            # Update conversation history
            self.conversation_history.append({
                'user': query,
                'assistant': answer
            })
            # Keep only last 10 exchanges to avoid memory issues
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
        else:
            # Fallback to direct RAG answer
            if "Answer:" in results['documents'][0]:
                answer = results['documents'][0].split("Answer:", 1)[1].strip()
            else:
                answer = results['documents'][0].strip()
            
            # Clean placeholders if present
            answer = answer.replace("{{", "").replace("}}", "")
            logger.info("Returning direct RAG answer (LLM disabled)")

        # Convert distance to a simple confidence-like score (0-1)
        confidence = max(0.0, 1.0 - (best_distance / 2.0))

        # Prepare retrieved list up to n_results (return full doc text)
        retrieved_list = []
        for doc, meta, dist in zip(results['documents'][:n_results], results['metadatas'][:n_results], results['distances'][:n_results]):
            # Extract clean text portion if labeled with 'Answer:'
            if "Answer:" in doc:
                doc_text = doc.split("Answer:", 1)[1].strip()
            else:
                doc_text = doc.strip()
            doc_text = doc_text.replace("{{", "").replace("}}", "")

            retrieved_list.append({
                "text": doc_text,
                "metadata": meta,
                "distance": dist
            })

        return {
            "answer": answer,
            "retrieved": retrieved_list,
            "confidence": round(confidence, 4),
            "llm_used": llm_used
        }


__all__ = ["RAGPipeline"]
