# RAG Question Answering System

This project is a Retrieval-Augmented Generation (RAG) system using FastAPI, Streamlit, LangChain, FAISS, and OpenAI.

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- OpenAI API Key

### 2. Backend Setup
1. Open a terminal and navigate to the `backend` folder.
2. Create a virtual environment: `python -m venv venv` and activate it.
3. Install dependencies: `pip install -r requirements.txt`
4. Create a `.env` file in the `backend` folder and add your OpenAI key:
   `OPENAI_API_KEY="your-sk-key-here"`
5. Run the FastAPI server: 
   `uvicorn main:app --reload --port 8000`

### 3. Frontend Setup
1. Open a new terminal and navigate to the `frontend` folder.
2. (Optional) Create a separate virtual environment or use the same one.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the Streamlit app:
   `streamlit run app.py`

### 4. Usage
1. Open your browser to the Streamlit URL provided in the terminal (usually `http://localhost:8501`).
2. Use the sidebar to upload a `.pdf` or `.txt` file.
3. Wait for the success message (the document is processed in the background).
4. Use the chat box to ask questions regarding the uploaded documents.