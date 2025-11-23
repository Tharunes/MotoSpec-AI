import os
import json
import requests
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from PyPDF2 import PdfReader
import time

# --- Configuration ---
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "mistral:latest"
DATA_FOLDER = 'data'
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# --- Vector Store Filenames ---
VECTOR_STORE_DIR = "vector_store"
CHUNKS_FILE = os.path.join(VECTOR_STORE_DIR, "drivespec_ai_chunks.json")
EMBEDDINGS_FILE = os.path.join(VECTOR_STORE_DIR, "drivespec_ai_embeddings.npy")

# --- NEW: Prompt Template defined directly in code ---
PROMPT_TEMPLATE = """Use the following context to answer the user's question. If you don't know the answer, just say that you don't know, don't try to make up an answer.

--------------------
Context:
{context}
--------------------

Question: {question}

Helpful Answer:"""

# --- Flask App Initialization ---
app = Flask(__name__)
CORS(app)

# --- In-Memory Vector Store ---
document_store = {
    "chunks": [],
    "embeddings": np.array([])
}

# --- Helper Functions ---

def log_message(message):
    """Helper function to print logs with a timestamp."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}")

def get_ollama_embedding(text):
    """Generates an embedding for a given text using Ollama."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text}
        )
        response.raise_for_status()
        return response.json().get('embedding')
    except requests.exceptions.RequestException as e:
        log_message(f"ERROR: Could not connect to Ollama for embedding: {e}")
        return None

def get_ollama_response(prompt):
    """Generates a response from the Ollama chat model."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": CHAT_MODEL, "prompt": prompt, "stream": False}
        )
        response.raise_for_status()
        return response.json().get('response', 'Sorry, I could not generate a response.')
    except requests.exceptions.RequestException as e:
        log_message(f"ERROR: Could not connect to Ollama for generation: {e}")
        return "Error: Could not connect to the Ollama server. Is it running?"

def cosine_similarity(vec_a, vec_b):
    """Computes cosine similarity between two vectors."""
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

# --- Vector Store Persistence Functions ---

def save_vector_store(chunks, embeddings):
    """Saves chunks and embeddings to files."""
    if not os.path.exists(VECTOR_STORE_DIR):
        os.makedirs(VECTOR_STORE_DIR)
    
    log_message(f"INFO: Saving vector store to '{VECTOR_STORE_DIR}'...")
    with open(CHUNKS_FILE, 'w', encoding='utf-8') as f:
        json.dump(chunks, f)
    np.save(EMBEDDINGS_FILE, embeddings)
    log_message("SUCCESS: Vector store saved.")

def load_vector_store():
    """Loads chunks and embeddings from files."""
    if not os.path.exists(CHUNKS_FILE) or not os.path.exists(EMBEDDINGS_FILE):
        return None, None
        
    log_message(f"INFO: Loading vector store from '{VECTOR_STORE_DIR}'...")
    with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    embeddings = np.load(EMBEDDINGS_FILE)
    log_message("SUCCESS: Vector store loaded.")
    return chunks, embeddings

def delete_vector_store():
    """Deletes the vector store files."""
    if os.path.exists(CHUNKS_FILE):
        os.remove(CHUNKS_FILE)
    if os.path.exists(EMBEDDINGS_FILE):
        os.remove(EMBEDDINGS_FILE)
    log_message("INFO: Old vector store deleted.")

# --- Main Processing Function ---

def load_and_process_pdfs():
    """Loads PDFs, processes them, and populates the document store."""
    global document_store

    # 1. Try to load from the persistent vector store first
    chunks, embeddings = load_vector_store()
    if chunks is not None and embeddings is not None:
        document_store["chunks"] = chunks
        document_store["embeddings"] = embeddings
        return

    # 2. If no store exists, process PDFs from scratch
    log_message("INFO: No existing vector store found. Starting fresh document processing.")
    document_store = {"chunks": [], "embeddings": np.array([])} # Clear previous data

    if not os.path.exists(DATA_FOLDER):
        log_message(f"WARNING: Data folder '{DATA_FOLDER}' not found. Please create it and add PDFs.")
        return

    pdf_files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith('.pdf')]
    if not pdf_files:
        log_message(f"INFO: No PDF files found in '{DATA_FOLDER}' folder.")
        return

    log_message(f"INFO: Found {len(pdf_files)} PDF file(s) to process.")
    
    all_text = ""
    for i, filename in enumerate(pdf_files):
        log_message(f"({i+1}/{len(pdf_files)}) Processing '{filename}'...")
        filepath = os.path.join(DATA_FOLDER, filename)
        try:
            reader = PdfReader(filepath)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            all_text += text
            log_message(f"  -> Extracted {len(text)} characters.")
        except Exception as e:
            log_message(f"  -> ERROR: Could not read or process '{filename}': {e}")

    if not all_text.strip():
        log_message("WARNING: No text could be extracted from any of the PDFs.")
        return

    # Chunk the text
    log_message("INFO: Chunking text...")
    chunks = []
    for i in range(0, len(all_text), CHUNK_SIZE - CHUNK_OVERLAP):
        chunks.append(all_text[i : i + CHUNK_SIZE])
    log_message(f"INFO: Created {len(chunks)} text chunks.")

    # Create embeddings for each chunk
    log_message(f"INFO: Generating embeddings with model '{EMBED_MODEL}'... (This may take a moment)")
    embeddings = []
    total_chunks = len(chunks)
    for i, chunk in enumerate(chunks):
        print(f"\rGenerating embeddings... [{i+1}/{total_chunks}]", end="", flush=True)
        embedding = get_ollama_embedding(chunk)
        if embedding:
            embeddings.append(embedding)
        else:
            log_message(f"\nWARNING: Failed to generate embedding for chunk {i+1}.")
    print("\n")
    
    if not embeddings:
        log_message("ERROR: Failed to generate any embeddings. Aborting.")
        return

    # Store in our in-memory vector store
    document_store["chunks"] = chunks
    document_store["embeddings"] = np.array(embeddings)
    
    # 3. Save the newly created store to disk for next time
    save_vector_store(chunks, embeddings)
    log_message("SUCCESS: Document processing and embedding complete.")


# --- API Endpoints ---

@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/reprocess', methods=['POST'])
def reprocess_documents():
    """Endpoint to manually trigger document reprocessing."""
    log_message("INFO: Manual reprocess triggered via API.")
    delete_vector_store() # Delete old files first
    load_and_process_pdfs() # Process again
    if document_store["chunks"]:
        return jsonify({"message": "Documents successfully reprocessed and saved."})
    else:
        return jsonify({"error": "Reprocessing failed. Check backend logs for details."}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Handles user queries, retrieves context, and generates an answer."""
    data = request.json
    query = data.get("query", "")
    
    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    if not document_store["chunks"]:
        return jsonify({"answer": "I'm ready, but no documents have been processed. Please check the 'data' folder and click 'Reprocess Documents'."})

    # 1. Embed the user's query
    query_embedding = get_ollama_embedding(query)
    if not query_embedding:
        return jsonify({"answer": "Error: Could not generate embedding for the query."})

    # 2. Find the most relevant chunks
    log_message(f"INFO: Retrieving relevant context for query: '{query[:50]}...'")
    similarities = [
        cosine_similarity(query_embedding, chunk_embedding)
        for chunk_embedding in document_store["embeddings"]
    ]
    
    top_k_indices = np.argsort(similarities)[-3:][::-1]
    retrieved_context = "\n\n".join([document_store["chunks"][i] for i in top_k_indices])
    
    # 3. MODIFIED: Augment the prompt with context using the in-code template
    prompt = PROMPT_TEMPLATE.format(context=retrieved_context, question=query)

    # 4. Generate the answer using Ollama
    log_message("INFO: Generating answer with Ollama...")
    answer = get_ollama_response(prompt)
    
    return jsonify({"answer": answer})

if __name__ == '__main__':
    # --- Initial Document Processing on Startup ---
    load_and_process_pdfs()
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)