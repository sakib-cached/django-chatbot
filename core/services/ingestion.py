import fitz
import re
import tiktoken
import os
import chromadb
from django.conf import settings
from sentence_transformers import SentenceTransformer

def clean_text(text: str) -> str:
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def chunk_text_with_pages(pdf_path: str, max_tokens: int = 400, overlap_tokens: int = 50) -> list[dict]:
    doc = fitz.open(pdf_path)
    pdf_data = {
        "num_pages": len(doc),
        "pages": []
    }
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        pdf_data["pages"].append({
            "page": page_num + 1,
            "text": text
        })
    doc.close()

    enc = tiktoken.get_encoding("cl100k_base")
    all_tokens = []
    all_pages  = []

    for page_info in pdf_data['pages']:
        page_num  = page_info['page']
        page_text = clean_text(page_info['text'])
        tokens    = enc.encode(page_text)
        all_tokens.extend(tokens)
        all_pages.extend([page_num] * len(tokens))

    chunks = []
    start  = 0
    chunk_id = 0

    while start < len(all_tokens):
        end          = min(start + max_tokens, len(all_tokens))
        chunk_tokens = all_tokens[start:end]
        chunk_text   = enc.decode(chunk_tokens)
        start_page   = all_pages[start] if start < len(all_pages) else all_pages[-1]
        end_page     = all_pages[end - 1] if end > 0 else all_pages[0]

        chunks.append({
            "chunk_id"   : chunk_id,
            "text"       : chunk_text,
            "start_page" : start_page,
            "end_page"   : end_page,
            "num_tokens" : len(chunk_tokens)
        })
        start    += max_tokens - overlap_tokens
        chunk_id += 1

    return chunks

class VectorStore:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        os.makedirs(settings.CHROMA_DB_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.CHROMA_DB_DIR)
        self.collection = self.client.get_or_create_collection(name="documents")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def add_chunks(self, document_id: int, chunks: list[dict]):
        ids = []
        embeddings = []
        metadatas = []
        documents = []

        for idx, c in enumerate(chunks):
            chunk_text = c['text']
            documents.append(chunk_text)
            metadatas.append({
                "document_id": document_id,
                "start_page": c['start_page'],
                "end_page": c['end_page']
            })
            ids.append(f"doc_{document_id}_chunk_{idx}")
            
        emb_matrix = self.embedding_model.encode(documents)
        embeddings = emb_matrix.tolist()

        # Chroma handles batches automatically in python client somewhat, but for big scale manual chunking would be needed
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )

def process_document(document):
    chunks = chunk_text_with_pages(document.file.path)
    store = VectorStore.get_instance()
    store.add_chunks(document.id, chunks)
    document.processed = True
    document.save()


##