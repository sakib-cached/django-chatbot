## 📋 Project Overview: AI-Powered Document Chatbot

This project is an **offline AI document chatbot** built with Django that allows users to upload PDF documents and ask questions about them using natural language processing. The chatbot runs entirely locally without requiring external APIs.

---

## 🎯 Core Functionality

### **1. Document Management**
- **Upload PDFs**: Users can upload PDF files through the upload interface
- **Automatic Processing**: Documents are automatically extracted, chunked, and indexed
- **Database Tracking**: Each document is tracked in the database with upload timestamps and processing status

**Database Model** (`core/models.py`):
- `Document` - stores PDF files with metadata (title, upload date, processing status)

---

### **2. Document Ingestion Pipeline** (`core/services/ingestion.py`)

This is where the intelligent document processing happens:

1. **PDF Text Extraction** (using PyMuPDF/fitz)
   - Extracts all text from PDFs page by page
   - Preserves page information for source tracking

2. **Text Cleaning**
   - Removes page numbers, extra whitespace, and unnecessary line breaks
   - Normalizes text formatting

3. **Smart Chunking** (using tiktoken tokenizer)
   - Splits documents into manageable chunks (max 400 tokens)
   - Uses 50-token overlap between chunks to maintain context continuity
   - Tracks which pages each chunk comes from

4. **Vector Embeddings** (using Sentence Transformers)
   - Converts text chunks into embeddings using the `all-MiniLM-L6-v2` model
   - Stores embeddings in **Chroma DB** (a vector database)

---

### **3. Question Answering Engine** (`core/services/qa.py`)

When a user asks a question:

1. **Semantic Retrieval**
   - Converts the question into an embedding
   - Queries Chroma DB to find the 5 most relevant document chunks
   - Uses vector similarity search (not just keyword matching)

2. **Extractive QA**
   - Uses a fine-tuned RoBERTa model (`deepset/roberta-base-squad2`)
   - Finds the exact answer span within the retrieved context
   - GPU-accelerated if available (CUDA support)

3. **Confidence Scoring**
   - Calculates confidence score based on model prediction confidence
   - Returns source page numbers where the answer was found

---

### **4. Chat Sessions & Conversation History** 

**Database Models**:
- `ChatSession` - creates unique sessions for each conversation
- `ChatMessage` - stores individual user questions and assistant responses
- Users can resume previous conversations and maintain chat history

---

## 🏗️ Architecture & Workflow

```
User Upload (PDF)
    ↓
[ingestion.py] Extract & Process
    ↓
Chunk Text + Create Embeddings
    ↓
Store in Chroma Vector DB
    ↓
User Asks Question
    ↓
[qa.py] Retrieve relevant chunks
    ↓
RoBERTa Model extracts answer
    ↓
Return answer + source pages + confidence score
    ↓
Store in ChatMessage (history)
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| **Web Framework** | Django 6.0.5 |
| **Database** | SQLite (chat history) |
| **Vector DB** | Chroma (document embeddings) |
| **PDF Processing** | PyMuPDF (fitz) |
| **Embeddings** | Sentence Transformers (all-MiniLM-L6-v2) |
| **QA Model** | RoBERTa (SQuAD 2.0 fine-tuned) |
| **Tokenization** | Tiktoken (OpenAI's tokenizer) |
| **ML Framework** | PyTorch + Transformers |
| **Frontend** | Django templates (HTML/CSS) |

---

## 🎨 User Interface

- **Home Page** - Dashboard showing uploaded documents and chat sessions
- **Upload Page** - Interface to upload new PDFs
- **Chat Interface** - Real-time Q&A with message history and source attribution

---

## 🔑 Key Features

✅ **Fully Offline** - No API calls, everything runs locally  
✅ **Context Awareness** - Maintains conversation history in sessions  
✅ **Source Attribution** - Shows which pages the answer came from  
✅ **Confidence Scores** - Indicates how confident the model is  
✅ **GPU Support** - Leverages CUDA if available  
✅ **Persistent Storage** - Chroma DB stores embeddings permanently

---

## 📊 Data Flow Example

1. User uploads "Test_PDF_Easy.pdf"
2. System extracts text and creates overlapping chunks
3. Each chunk is converted to a 384-dimensional vector embedding
4. Embeddings stored in Chroma with metadata (page numbers, document ID)
5. User asks: "What is this about?"
6. Question converted to embedding → compared with stored vectors
7. Top 5 most similar chunks retrieved
8. RoBERTa model extracts answer from these chunks
9. Answer returned with page numbers and confidence score

This is an intelligent **Retrieval-Augmented Generation (RAG)** system designed for local document intelligence!