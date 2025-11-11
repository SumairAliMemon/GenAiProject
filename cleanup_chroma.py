"""Cleanup script to properly close ChromaDB connections and delete the database."""
import shutil
import os
import time

# Close any ChromaDB connections
try:
    import chromadb
    # Force garbage collection to release file handles
    import gc
    gc.collect()
    print("✓ Garbage collection completed")
except Exception as e:
    print(f"Note: {e}")

# Wait a moment for any processes to release files
time.sleep(2)

# Delete the chroma_db directory
chroma_path = "./chroma_db"
if os.path.exists(chroma_path):
    try:
        shutil.rmtree(chroma_path)
        print(f"✓ Deleted {chroma_path}")
    except Exception as e:
        print(f"✗ Error deleting {chroma_path}: {e}")
        print("\nManual fix:")
        print("1. Close all terminals and VS Code")
        print("2. Manually delete the chroma_db folder")
        print("3. Restart and run: python app\\ingest_data.py")
else:
    print(f"✓ {chroma_path} does not exist")

print("\n✅ Cleanup complete! You can now run: python app\\ingest_data.py")
