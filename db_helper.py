import os
import re
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

def get_api_key():
    """
    Look for Gemini API Key across environment, .env, or Streamlit secrets
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your_api_key_here":
        return api_key
        
    secrets_path = os.path.join(".streamlit", "secrets.toml")
    if os.path.exists(secrets_path):
        try:
            with open(secrets_path, "r") as f:
                content = f.read()
                match = re.search(r'GEMINI_API_KEY\s*=\s*["\']([^"\']+)["\']', content)
                if match:
                    val = match.group(1)
                    if val != "your_api_key_here":
                        return val
        except Exception:
            pass
            
    return None

class VectorDBHelper:
    def __init__(self, db_path="./chroma_db", collection_name="deep_learning_tutor"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self.genai_client = None
        
        # Resolve API Key
        api_key = get_api_key()
        if api_key:
            self.genai_client = genai.Client(api_key=api_key)
            
        # Connect to DB
        self.connect()

    def connect(self):
        """
        Connect to persistent ChromaDB instance
        """
        if not os.path.exists(self.db_path):
            return
            
        try:
            self.client = chromadb.PersistentClient(path=self.db_path)
            # Check if the database has collections
            existing_collections = [c.name for c in self.client.list_collections()]
            if self.collection_name in existing_collections:
                self.collection = self.client.get_collection(name=self.collection_name)
        except Exception as e:
            print(f"Error connecting to ChromaDB: {e}")

    def is_db_ready(self):
        """
        Returns True if database is created and collection is non-empty
        """
        if not self.collection:
            # Try to connect again in case database was built after init
            self.connect()
            
        return self.collection is not None and self.collection.count() > 0

    def query_similar_context(self, query_text, k=3):
        """
        Embeds query using models/gemini-embedding-2 (task_type=RETRIEVAL_QUERY)
        and queries ChromaDB for top k matches.
        """
        if not self.is_db_ready():
            raise ValueError("Vector database is not initialized. Please run the preprocessing pipeline first.")
            
        if not self.genai_client:
            # Attempt to re-initialize client if key was set dynamically
            api_key = get_api_key()
            if not api_key:
                raise ValueError("GEMINI_API_KEY is not configured. Unable to generate query embeddings.")
            self.genai_client = genai.Client(api_key=api_key)
            
        try:
            # 1. Generate Query Embedding
            response = self.genai_client.models.embed_content(
                model="models/gemini-embedding-2",
                contents=query_text,
                config=types.EmbedContentConfig(
                    output_dimensionality=768,
                    task_type="RETRIEVAL_QUERY"
                )
            )
            query_embedding = response.embeddings[0].values
            
            # 2. Query collection
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k
            )
            
            # 3. Format results neatly
            retrieved_items = []
            if results and results["documents"]:
                documents = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0] if "distances" in results else [0.0] * len(documents)
                ids = results["ids"][0]
                
                for idx in range(len(documents)):
                    metadata = metadatas[idx]
                    pages_str = metadata.get("pages", "")
                    pages_list = [int(p) for p in pages_str.split(",") if p.strip().isdigit()]
                    
                    retrieved_items.append({
                        "id": ids[idx],
                        "text": metadata.get("text_content", documents[idx]),
                        "pages": pages_list,
                        "distance": distances[idx],
                        # Convert cosine distance to cosine similarity: similarity = 1 - distance (Chroma cosine space uses distance)
                        "similarity": 1.0 - distances[idx]
                    })
                    
            return retrieved_items
            
        except Exception as e:
            print(f"Error querying ChromaDB collection: {e}")
            raise e
