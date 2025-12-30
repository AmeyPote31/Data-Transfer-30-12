import chromadb
from pathlib import Path
import pandas as pd

# === Paths & Config ===
BASE_DIR = Path(r"C:\Amey\E drive\Amey\Projects\chatbot_chromadb")
DB_PATH = BASE_DIR / "chatbot_chroma_db"
COLLECTION_NAME = "chatbot_qp_set"
OUTPUT_FILE = BASE_DIR / "chromadb_records.xlsx"

# === Connect to existing ChromaDB ===
client = chromadb.PersistentClient(path=str(DB_PATH))

# === List collections (just to confirm yours exists) ===
print("📚 Available collections:")
for coll in client.list_collections():
    print(f" - {coll.name}")

# === Load the collection ===
collection = client.get_collection(name=COLLECTION_NAME)

# === Fetch all records ===
print("\n🔍 Fetching all records (this may take a few seconds)...")
data = collection.get(include=["metadatas", "documents"], limit=None)

record_count = len(data["ids"])
print(f"✅ Found {record_count} records in collection '{COLLECTION_NAME}'\n")

# === Convert to DataFrame ===
records = []
for i in range(record_count):
    meta = data["metadatas"][i]
    record = {
        "id": data["ids"][i],
        "document": data["documents"][i],
        "module": meta.get("module", ""),
        "feature": meta.get("feature", ""),
        "action": meta.get("action", ""),
        "aliases": meta.get("aliases", ""),
        "chunk_index": meta.get("chunk_index", ""),
        "allowed_roles": meta.get("allowed_roles", ""),
        "version": meta.get("version", ""),
        "last_updated": meta.get("last_updated", ""),
        "search_text": meta.get("search_text", ""),
    }
    records.append(record)

df = pd.DataFrame(records)

# === Display first few rows ===
print("📄 Sample records:")
print(df.head(5).to_string(index=False))

# === Export to Excel ===
df.to_excel(OUTPUT_FILE, index=False, engine="openpyxl")
print(f"\n💾 All records exported to: {OUTPUT_FILE}")
