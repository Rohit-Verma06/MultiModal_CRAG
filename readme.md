# Multimodal Corrective RAG

A multimodal Retrieval-Augmented Generation (RAG) system built using **LangGraph, LangChain, OpenAI, and FAISS**. It allows users to upload PDFs and images, retrieve relevant information, evaluate retrieval quality, and use web search as a fallback when retrieved documents are insufficient.

The application uses a FastAPI backend and Streamlit frontend to provide an interactive research assistant.

## Features

- **Multimodal Document Ingestion:** Supports PDF documents and images (JPG, JPEG, PNG).
- **Semantic Retrieval:** Uses OpenAI embeddings and FAISS for similarity-based document retrieval.
- **Image Understanding:** Uses GPT-4o-mini to describe uploaded images and extract visible text. Image descriptions are indexed for semantic retrieval.
- **Retrieval Evaluation:** Grades retrieved text using confidence scores and evaluates retrieved images for relevance.
- **Corrective Retrieval:** Uses web search when retrieved documents do not provide sufficient relevant information.
- **Context Refinement:** Filters ambiguous document passages and web-search results at the sentence level.
- **Intelligent Routing:** LangGraph routes queries to document retrieval, web research, or direct conversation.
- **Streaming Interface:** FastAPI streams generated responses to a Streamlit frontend.

## Architecture

```mermaid
flowchart TD
    A[User Query] --> B[LangGraph Router]

    B -->|General Conversation| C[Direct Chat]
    B -->|Document Query| D[FAISS Retriever]
    B -->|Live Information| E[Tavily Web Search]

    D --> F[Retrieval Evaluator]
    
    F -->|Relevant Documents or Images| G[Context Refinement]
    F -->|Insufficient Retrieval| E

    E --> G
    G --> H[Answer Generation]
    C --> I[Response]
    H --> I
```

## How It Works

### 1. Document Ingestion

**PDF Processing**
- Loads PDF documents using PyMuPDF.
- Splits extracted text into chunks of 1,000 characters with an overlap of 200 characters.
- Generates embeddings using OpenAI embeddings.
- Stores the document vectors in a FAISS index.

**Image Processing**
- Converts uploaded images into Base64 representations.
- Uses GPT-4o-mini to identify subjects, describe visual content, and extract visible text.
- Embeds the generated textual descriptions into the same FAISS index.
- Retains the original images in memory for subsequent visual evaluation and answer generation.

### 2. Intelligent Query Routing

A structured-output LLM router determines the appropriate processing path:

- **Retriever:** For questions that can be answered using uploaded documents.
- **Research:** For queries requiring external or up-to-date information.
- **Direct Chat:** For general questions and conversations.

The router can also identify a specific uploaded filename when the user refers to a particular document.

### 3. Retrieval and Evaluation

For document-based questions:

1. Retrieves the top 10 semantically similar chunks from FAISS.
2. Evaluates retrieved text using GPT-4o-mini.
3. Assigns confidence scores to retrieved passages:
   - **0.80–1.00:** Correct
   - **0.30–0.79:** Ambiguous
   - **0.00–0.29:** Incorrect
4. Evaluates retrieved images separately using a multimodal LLM.

If relevant document content or images are found, they are passed forward for answer generation. Otherwise, the workflow proceeds to web research.

### 4. Corrective Web Research

When document retrieval is insufficient, the system uses Tavily to retrieve additional web content.

The retrieved web content and ambiguous document passages are combined and refined through sentence-level relevance filtering.

### 5. Answer Generation

The final generation node combines:
- Relevant document passages.
- Relevant uploaded images.
- Refined contextual information from web research.

GPT-4o-mini generates the final response using the available context.

## Tech Stack

| Component | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI Embeddings |
| Vector database | FAISS |
| Document processing | PyMuPDF |
| Web search | Tavily |
| Backend | FastAPI |
| Frontend | Streamlit |
| Data validation | Pydantic |
| Language | Python |

## Project Structure

```text
MultiModal_CRAG/
│
├── crag_backend.py       # LangGraph workflow and FastAPI backend
├── crag_frontend.py      # Streamlit user interface
│
├── requirements.txt      # Python dependencies
├── .env.example          # Example environment variables
├── .gitignore
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/Rohit-Verma06/MultiModal_CRAG.git

cd MultiModal_CRAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a reference.

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Replace the example values with your own API credentials.

**Never commit your actual `.env` file or API keys to GitHub.**

## Running the Application

The application requires two separate terminals.

**Terminal 1: Start the FastAPI backend**

```bash
uvicorn crag_backend:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2: Start the Streamlit frontend**

```bash
streamlit run crag_frontend.py
```

Open the Streamlit URL displayed in your terminal (usually `http://localhost:8501`).

Upload PDFs or images through the sidebar and start asking questions about their contents.

## Limitations and Privacy

- The FAISS document index and uploaded image store are maintained in memory and are lost when the backend restarts.
- The document index and image store are shared across application sessions. Uploaded documents are not isolated between users.
- Conversation checkpoints use LangGraph's in-memory checkpointer and are lost when the backend restarts.
- The current frontend uses a fixed conversation thread ID. Concurrent browser sessions can therefore share conversation history.
- The application does not implement authentication, per-user document isolation, or rate limiting.
- PDF content is processed using OpenAI embeddings. Images are transmitted to OpenAI for description and visual evaluation. Web-search queries are sent to Tavily.
- Web-search URLs are not currently preserved through the complete answer-generation pipeline, so generated answers do not guarantee auditable source citations.
- Web-only queries without an uploaded document are not reliably supported by the current backend implementation.
- No formal evaluation of retrieval accuracy or answer quality has been performed.

This project is intended for local experimentation and demonstration, not confidential or multi-user production workloads.

---