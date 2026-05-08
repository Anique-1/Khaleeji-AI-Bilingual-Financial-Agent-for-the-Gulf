import os
import chromadb
from chromadb.utils import embedding_functions

# Note: Requires 'wikipedia-api' -> pip install wikipedia-api
import wikipediaapi

# --- 1. Setup Database ---
PERSIST_DIR = "./khaleeji_knowledge_base"
client = chromadb.PersistentClient(path=PERSIST_DIR)

default_ef = embedding_functions.DefaultEmbeddingFunction()
collection = client.get_or_create_collection(
    name="gulf_finance_rules", 
    embedding_function=default_ef
)

# --- 2. Setup Wikipedia Scraper ---
# User agent string is required to prevent blocks
wiki = wikipediaapi.Wikipedia(
    language='en',
    extract_format=wikipediaapi.ExtractFormat.WIKI,
    user_agent="KhaleejiFinBot/1.0 (contact: hackathon@example.com)"
)

topics = [
    "Economy of Saudi Arabia",
    "Economy of the United Arab Emirates",
    "Economy of Qatar",
    "Economy of Kuwait",
    "Economy of Bahrain",
    "Economy of Oman",
    "Islamic banking and finance",
    "Tadawul",
    "Corporate tax in the United Arab Emirates"
]

print("[INFO] Starting automated high-speed knowledge scraping...")

for topic in topics:
    print(f"\n[*] Pulling data for: {topic}")
    page = wiki.page(topic)
    
    if not page.exists():
        print(f"[!] Page not found: {topic}")
        continue
        
    # Split text into large paragraphs
    paragraphs = page.text.split("\n\n")
    valid_chunks = [p.strip() for p in paragraphs if len(p.strip()) > 60]
    
    print(f"[+] Found {len(valid_chunks)} distinct snippets. Embedding...")
    
    for i, chunk in enumerate(valid_chunks):
        chunk_id = f"wiki_{topic.replace(' ', '_')}_{i}"
        
        collection.add(
            ids=[chunk_id],
            documents=[chunk],
            metadatas=[{"source": "wikipedia", "topic": topic}]
        )
        
print("\n[+] Success! Your automated RAG vector base has been instantly filled with thousands of facts.")
