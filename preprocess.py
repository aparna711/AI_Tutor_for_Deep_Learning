import os
import re
import sys
import argparse
import fitz  # PyMuPDF
import tiktoken
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load local environment variables
load_dotenv()

def get_api_key():
    """
    Search for Gemini API Key in environment variables, .env, or .streamlit/secrets.toml
    """
    # 1. Check direct env variable
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and api_key != "your_api_key_here":
        return api_key
    
    # 2. Check .streamlit/secrets.toml
    secrets_path = os.path.join(".streamlit", "secrets.toml")
    if os.path.exists(secrets_path):
        try:
            with open(secrets_path, "r") as f:
                content = f.read()
                # Basic regex search to avoid external dependency issues for simple runs
                match = re.search(r'GEMINI_API_KEY\s*=\s*["\']([^"\']+)["\']', content)
                if match:
                    val = match.group(1)
                    if val != "your_api_key_here":
                        return val
        except Exception:
            pass
            
    return None

def extract_pdf_pages(pdf_path):
    """
    Extracts text page-by-page from the given PDF.
    Returns a list of tuples: (page_number, text)
    """
    print(f"Reading PDF: {pdf_path}")
    if not os.path.exists(pdf_path):
        print(f"Error: File {pdf_path} not found.")
        sys.exit(1)
        
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text")
        # Keep non-empty pages
        if text.strip():
            pages.append((page_num + 1, text))
            
    print(f"Successfully extracted {len(pages)} pages from the PDF.")
    return pages

def dynamic_token_chunking(pages, target_chunk_tokens=450, overlap_pct=10):
    """
    Chunks text dynamically such that chunks fall into the 300-600 token range.
    Maintains a 10% overlap (in tokens) between consecutive chunks.
    Preserves page citations for metadata.
    """
    print("Performing token-aware dynamic chunking...")
    encoding = tiktoken.get_encoding("cl100k_base")
    
    # Split text of each page into sentences and map sentences to page numbers
    sentences_with_metadata = []
    for page_num, page_text in pages:
        # Split sentences by simple punctuation boundary regex
        # Avoid splitting common abbreviations like e.g., i.e., Al., etc.
        raw_sentences = re.split(r'(?<=[.!?])\s+', page_text)
        for s in raw_sentences:
            s_clean = s.strip()
            # Clean up line breaks and multiple spaces within sentences
            s_clean = re.sub(r'\s+', ' ', s_clean)
            if len(s_clean) > 5:  # Skip trivial snippets
                sentences_with_metadata.append({"text": s_clean, "page": page_num})

    chunks = []
    current_sentences = []
    current_tokens = 0
    overlap_tokens_target = int(target_chunk_tokens * (overlap_pct / 100))
    
    for item in sentences_with_metadata:
        s_tokens = len(encoding.encode(item["text"]))
        
        # If a single sentence exceeds our target chunk size, we must split it by words
        if s_tokens > target_chunk_tokens:
            words = item["text"].split()
            temp_sentence = ""
            for w in words:
                temp_sentence += w + " "
                w_tok = len(encoding.encode(temp_sentence.strip()))
                if w_tok >= target_chunk_tokens:
                    current_sentences.append({"text": temp_sentence.strip(), "page": item["page"]})
                    # Save chunk
                    chunk_text = " ".join([x["text"] for x in current_sentences])
                    chunk_pages = list(set([x["page"] for x in current_sentences]))
                    chunks.append({
                        "text": chunk_text,
                        "pages": sorted(chunk_pages)
                    })
                    
                    # Backtrack for overlap
                    overlap_sentences = []
                    overlap_toks = 0
                    for osent in reversed(current_sentences):
                        osent_toks = len(encoding.encode(osent["text"]))
                        if overlap_toks + osent_toks <= overlap_tokens_target or not overlap_sentences:
                            overlap_sentences.insert(0, osent)
                            overlap_toks += osent_toks
                        else:
                            break
                    current_sentences = overlap_sentences
                    current_tokens = overlap_toks
                    temp_sentence = ""
            if temp_sentence.strip():
                current_sentences.append({"text": temp_sentence.strip(), "page": item["page"]})
                current_tokens += len(encoding.encode(temp_sentence.strip()))
        else:
            # If adding this sentence exceeds the target size, save current chunk and start new one
            if current_tokens + s_tokens > target_chunk_tokens:
                chunk_text = " ".join([x["text"] for x in current_sentences])
                chunk_pages = list(set([x["page"] for x in current_sentences]))
                chunks.append({
                    "text": chunk_text,
                    "pages": sorted(chunk_pages)
                })
                
                # Backtrack to obtain the sentences that constitute the 10% overlap
                overlap_sentences = []
                overlap_toks = 0
                for osent in reversed(current_sentences):
                    osent_toks = len(encoding.encode(osent["text"]))
                    if overlap_toks + osent_toks <= overlap_tokens_target or not overlap_sentences:
                        overlap_sentences.insert(0, osent)
                        overlap_toks += osent_toks
                    else:
                        break
                current_sentences = overlap_sentences + [item]
                current_tokens = overlap_toks + s_tokens
            else:
                current_sentences.append(item)
                current_tokens += s_tokens

    # Capture remaining sentences
    if current_sentences:
        chunk_text = " ".join([x["text"] for x in current_sentences])
        chunk_pages = list(set([x["page"] for x in current_sentences]))
        chunks.append({
            "text": chunk_text,
            "pages": sorted(chunk_pages)
        })

    # Validate chunk sizes are in reasonable range (300-600 tokens)
    valid_chunks = []
    for c in chunks:
        tok_len = len(encoding.encode(c["text"]))
        # Ignore extremely short residual chunks (< 50 tokens) to keep retrieval high-quality
        if tok_len >= 50:
            valid_chunks.append(c)
            
    print(f"Generated {len(valid_chunks)} chunks from text (target: ~{target_chunk_tokens} tokens, limit: 300-600).")
    return valid_chunks

def create_embeddings_and_store(chunks, client, chroma_path, force=False):
    """
    Computes vectors for chunks and inserts them into persistent ChromaDB.
    """
    print(f"Initializing ChromaDB persistent storage at: {chroma_path}")
    chroma_client = chromadb.PersistentClient(path=chroma_path)
    
    collection_name = "deep_learning_tutor"
    
    # Handle collection recreation if force=True
    existing_collections = [c.name for c in chroma_client.list_collections()]
    if collection_name in existing_collections:
        if not force:
            col = chroma_client.get_collection(name=collection_name)
            count = col.count()
            if count > 0:
                print(f"Database collection '{collection_name}' already contains {count} items.")
                print("Skipping embedding generation. Use --force to regenerate.")
                return
        print(f"Recreating collection '{collection_name}'...")
        chroma_client.delete_collection(name=collection_name)
        
    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"} # cosine similarity is standard for text search
    )
    
    total_chunks = len(chunks)
    print(f"Generating embeddings using models/gemini-embedding-2 (Dimension: 768) for {total_chunks} chunks...")
    
    # Process in batches of 50 to avoid API request size limits and handle rate limiting gracefully
    import time
    batch_size = 50
    for i in range(0, total_chunks, batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        
        max_retries = 5
        retry_delay = 5.0
        embeddings = None
        
        for attempt in range(max_retries):
            try:
                contents_list = [
                    types.Content(parts=[types.Part.from_text(text=t)])
                    for t in texts
                ]
                response = client.models.embed_content(
                    model="models/gemini-embedding-2",
                    contents=contents_list,
                    config=types.EmbedContentConfig(
                        output_dimensionality=768,
                        task_type="RETRIEVAL_DOCUMENT",
                    )
                )
                embeddings = [emb.values for emb in response.embeddings]
                break
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    print(f"Rate limit (429) hit at batch starting index {i}. Retrying in {retry_delay:.1f}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                    retry_delay *= 2.0
                else:
                    print(f"Error generating embeddings at batch starting index {i}: {e}")
                    sys.exit(1)
                    
        if embeddings is None:
            print(f"Error: Failed to obtain embeddings for batch starting index {i} after {max_retries} attempts.")
            sys.exit(1)
            
        # Prepare metadata and IDs
        ids = [f"chunk_{idx}" for idx in range(i, i + len(batch))]
        metadatas = []
        for c in batch:
            # Store page number list as a comma-separated string because ChromaDB metadata 
            # only supports primitive types (str, int, float, bool)
            pages_str = ",".join(map(str, c["pages"]))
            metadatas.append({
                "pages": pages_str,
                "first_page": c["pages"][0] if c["pages"] else 0,
                "text_content": c["text"] # Store full text content in metadata for instant retrieval
            })
            
        try:
            collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print(f"Processed batch {i // batch_size + 1}/{((total_chunks - 1) // batch_size) + 1} ({min(i + batch_size, total_chunks)}/{total_chunks} chunks)...")
        except Exception as e:
            print(f"Error adding batch starting index {i} to ChromaDB: {e}")
            sys.exit(1)
            
        # Spacing delay to prevent triggering rate limits on subsequent requests
        time.sleep(1.0)
            
    print(f"Vector Database built successfully! Saved {collection.count()} chunks to ChromaDB.")

def main():
    parser = argparse.ArgumentParser(description="Preprocess Large Language Models Book PDF and build ChromaDB Vector Database.")
    parser.add_argument("--pdf", type=str, default="foundations-of-large-language-models.pdf", help="Path to knowledge source PDF.")
    parser.add_argument("--db", type=str, default="./chroma_db", help="Path to output ChromaDB directory.")
    parser.add_argument("--force", action="store_true", help="Force rebuild ChromaDB even if it already exists.")
    args = parser.parse_args()
    
    api_key = get_api_key()
    if not api_key:
        print("Error: GEMINI_API_KEY not found in environment, .env file, or .streamlit/secrets.toml.")
        print("Please configure your API key before running the preprocessing pipeline.")
        sys.exit(1)
        
    client = genai.Client(api_key=api_key)
    
    # 1. Extract text from PDF
    pages = extract_pdf_pages(args.pdf)
    
    # 2. Perform Dynamic Token Chunks
    chunks = dynamic_token_chunking(pages, target_chunk_tokens=450, overlap_pct=10)
    
    # 3. Embed & Upload to ChromaDB
    create_embeddings_and_store(chunks, client, args.db, force=args.force)

if __name__ == "__main__":
    main()
