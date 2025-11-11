"""RAG pipeline for retrieving context and generating answers.

This provides an async `answer(query)` method that:
1. Retrieves relevant documents from ChromaDB vector store
2. Assembles context from top results
3. Uses an LLM to generate a conversational response
"""
import asyncio
import logging
from typing import Dict, List, Any, Optional
import os

from app.services.vector_store import VectorStore
try:
    # langchain_community provides community LLM wrappers
    from langchain_community.llms import HuggingFacePipeline
except Exception:
    HuggingFacePipeline = None

# PromptTemplate location changed across langchain versions - try both
try:
    from langchain.prompts import PromptTemplate
except Exception:
    try:
        from langchain.prompts.prompt import PromptTemplate
    except Exception:
        PromptTemplate = None

try:
    from langchain.chains import LLMChain
except Exception:
    LLMChain = None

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
        self.use_llm = False  # Disable LLM - use direct RAG answers only
        
        # Initialize vector store
        logger.info("Initializing RAG pipeline with vector store...")
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory
        )
        
        # Initialize LLM and prompt chain if enabled
        self.llm = None
        self.llm_chain = None
        self.transformer_pipeline = None
        self.conversation_history = []  # Store conversation context
        if self.use_llm:
            self._init_llm()
        
        # Get stats
        stats = self.vector_store.get_stats()
        logger.info(f"Vector store ready: {stats['document_count']} documents")
        self._ready = True

    def _init_llm(self):
        """Initialize the LLM for response generation using LangChain."""
        try:
            logger.info("Initializing local Hugging Face LLM with LangChain...")
            from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
            
            # Set cache directory to E: drive
            cache_dir = "E:/huggingface_models"
            os.makedirs(cache_dir, exist_ok=True)
            os.environ['TRANSFORMERS_CACHE'] = cache_dir
            os.environ['HF_HOME'] = cache_dir
            
            logger.info(f"Using model cache directory: {cache_dir}")
            
            # Use DistilGPT-2 - much smaller model (~350MB vs 3GB)
            model_name = "distilgpt2"
            logger.info(f"Loading model: {model_name}")
            
            hf_pipeline = pipeline(
                "text-generation",
                model=model_name,
                device=-1,  # CPU
                model_kwargs={"cache_dir": cache_dir},
                max_new_tokens=64,  # Reduced from 128
                do_sample=True,
                temperature=0.3,  # More focused
                top_p=0.7,  # More focused
                repetition_penalty=1.2,  # Prevent repetition
                pad_token_id=50256  # Set pad token for DistilGPT-2
            )
            
            # If LangChain's HuggingFacePipeline is available, wrap it; otherwise
            # keep the raw transformers pipeline as a fallback.
            if HuggingFacePipeline is not None and PromptTemplate is not None and LLMChain is not None:
                # Wrap with LangChain's HuggingFacePipeline
                self.llm = HuggingFacePipeline(pipeline=hf_pipeline)
            else:
                logger.info("LangChain wrappers not available - using transformers pipeline directly")
                self.transformer_pipeline = hf_pipeline

            # Create prompt template
            prompt_template = """You are a friendly customer support assistant. Help the customer using the context below.

Context:
{context}

Previous conversation:
{conversation_history}

Customer: {question}

Instructions:
- Be warm, helpful, and conversational
- Give clear, direct answers (1-2 sentences)
- If they need to cancel/refund/change orders, say "I'll need to connect you with our customer service team for that. Please contact our helpline."
- Use the context to answer information questions
- Be natural and friendly

Response:"""
            
            # If LangChain is available, build the chain
            if PromptTemplate is not None and LLMChain is not None and self.llm is not None:
                prompt = PromptTemplate(
                    template=prompt_template,
                    input_variables=["context", "question", "conversation_history"]
                )
                # Create LLM chain
                self.llm_chain = LLMChain(llm=self.llm, prompt=prompt)
                logger.info("LangChain pipeline initialized successfully (DistilGPT-2)")
            else:
                logger.info("Initialized transformers pipeline fallback (DistilGPT-2)")
            
        except Exception as e:
            logger.warning(f"Failed to initialize LLM: {e}. Falling back to raw context.")
            self.use_llm = False
            self.llm = None
            self.llm_chain = None

    async def _generate_with_llm(self, query: str, context: str) -> str:
        """Generate a response using the LLM via LangChain.
        
        Args:
            query: User question
            context: Retrieved context
            
        Returns:
            Generated answer
        """
        # Format conversation history
        conversation_text = ""
        if self.conversation_history:
            conversation_text = "\n".join([
                f"User: {item['user']}\nAssistant: {item['assistant']}"
                for item in self.conversation_history[-3:]  # Last 3 exchanges
            ])
        else:
            conversation_text = "No previous conversation"
            
        # Prefer LangChain chain if available
        if self.llm_chain is not None:
            try:
                logger.info("Using LangChain LLMChain for generation")
                result = await asyncio.to_thread(
                    self.llm_chain.run,
                    context=context,
                    question=query,
                    conversation_history=conversation_text
                )
                answer = result.strip()
                logger.info(f"LLM generated response: {answer[:100]}...")
                return answer if answer else context
            except Exception as e:
                logger.error(f"LLM chain generation failed: {e}")

        # Fallback to raw transformers pipeline if available
        if self.transformer_pipeline is not None:
            try:
                logger.info("Using transformers pipeline for generation")
                
                # Format conversation history for transformer pipeline
                conversation_text = ""
                if self.conversation_history:
                    conversation_text = "\n".join([
                        f"User: {item['user']}\nAssistant: {item['assistant']}"
                        for item in self.conversation_history[-2:]  # Last 2 exchanges only
                    ])
                
                prompt = f"""Help this customer with their question.

Context: {context[:300]}  

{f"Previous chat: {conversation_text}" if conversation_text else ""}

Customer: {query}

Rules:
- Be friendly and helpful
- 2-5 sentences only
- For Questions Where Customer Service Officer , say "Please contact our helpline for assistance with that."
- For questions, use the context to help

Response:"""
                
                result = await asyncio.to_thread(
                    self.transformer_pipeline,
                    prompt,
                    max_new_tokens=64,  # Reduced to prevent repetition
                    do_sample=True,
                    temperature=0.3,  # More focused
                    top_p=0.7,  # More focused
                    repetition_penalty=1.2,  # Prevent repetition
                    pad_token_id=50256,
                    eos_token_id=50256
                )
                generated = result[0].get('generated_text') or result[0].get('text') or ''
                # Remove prompt echo if present
                if generated.startswith(prompt):
                    generated = generated[len(prompt):]
                answer = generated.strip()
                
                # Stop at first complete sentence to avoid repetition
                if '. ' in answer:
                    answer = answer.split('. ')[0] + '.'
                elif '!' in answer:
                    answer = answer.split('!')[0] + '!'
                elif '?' in answer:
                    answer = answer.split('?')[0] + '?'
                
                logger.info(f"Transformers generated response: {answer[:100]}...")
                return answer if answer else context
            except Exception as e:
                logger.error(f"Transformers generation failed: {e}")

        # Final fallback - provide polite responses even without LLM
        query_lower = query.lower()
        if any(word in query_lower for word in ['cancel', 'refund', 'update', 'track', 'my order', 'my purchase']):
            logger.info("Providing hardcoded action redirect response")
            return ("Sorry, I cannot perform actions like canceling or updating orders directly. "
                   "Please contact our customer service helpline who can assist you with your request immediately.")
        
        # For information requests, make the context conversational and polite
        logger.info("Providing polite conversational response from context")
        if len(context) > 200:
            clean_context = context[:200] + "..."
        else:
            clean_context = context
            
        # Make it conversational
        if "http" in clean_context.lower() or "contact" in clean_context.lower():
            return f"Based on our support information: {clean_context} Feel free to reach out if you need any additional assistance!"
        else:
            return f"Here's what I found: {clean_context} Let me know if you need any clarification!"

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
        
        # Extract context from top results and return direct RAG answer
        best_doc = results['documents'][0]
        
        # Extract clean answer from the best match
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
        
        metadata = results['metadatas'][0]
        logger.info(f"Returning direct RAG answer from category: {metadata.get('category', 'unknown')}")
        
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

        # Always return the top document text as the primary RAG answer (no LLM summarization)
        if "Answer:" in results['documents'][0]:
            top_text = results['documents'][0].split("Answer:", 1)[1].strip()
        else:
            top_text = results['documents'][0].strip()

        # Clean placeholders if present
        top_text = top_text.replace("{{", "").replace("}}", "")

        answer = top_text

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
            "llm_used": False
        }


__all__ = ["RAGPipeline"]
