"""Quick script to check ChromaDB stats and test queries."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.vector_store import VectorStore

def check_chroma_stats():
    """Check what's stored in ChromaDB."""
    print("=" * 60)
    print("Checking ChromaDB Statistics")
    print("=" * 60)
    
    # Connect to existing ChromaDB
    vector_store = VectorStore(
        collection_name="customer_support",
        persist_directory="./chroma_db"
    )
    
    # Get stats
    stats = vector_store.get_stats()
    print(f"\n📊 Collection: {stats['collection_name']}")
    print(f"📦 Total documents: {stats['document_count']}")
    print(f"📝 Metadata: {stats['metadata']}")
    
    if stats['document_count'] > 0:
        print("\n✅ ChromaDB has data!")
        
        # Test a few queries
        print("\n" + "=" * 60)
        print("Testing Sample Queries")
        print("=" * 60)
        
        test_queries = [
            "How do I cancel my order?",
            "What is your refund policy?",
            "How do I track my shipment?"
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: '{query}'")
            results = vector_store.query(query, n_results=3)
            
            if results['documents']:
                print(f"   ✓ Found {len(results['documents'])} results")
                print(f"   Top result (distance: {results['distances'][0]:.4f}):")
                print(f"   {results['documents'][0][:150]}...")
                print(f"   Metadata: {results['metadatas'][0]}")
            else:
                print("   ✗ No results found")
    else:
        print("\n⚠️ ChromaDB is empty. Run the ingestion script:")
        print("   python app\\ingest_data.py")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    check_chroma_stats()
