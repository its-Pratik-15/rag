import logging
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Application")

# --------------- state ---------------
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
INDEX_DIR = Path("faiss_index")
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en")

vector_store = None  # will hold the FAISS index after upload
query_cache: dict[str, dict] = {}

if INDEX_DIR.exists():
    try:
        vector_store = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info("Loaded existing FAISS index from disk.")
    except Exception:
        logger.exception("Failed to load FAISS index from disk. Starting fresh.")


# --------------- helpers ---------------

def load_document(file_path: str):
    """Load a PDF or text file and return LangChain Documents."""
    if file_path.endswith(".pdf"):
        return PyPDFLoader(file_path).load()
    elif file_path.endswith(".txt"):
        return TextLoader(file_path, encoding="utf-8").load()
    else:
        raise ValueError("Only .pdf and .txt files are supported.")
 


def build_vector_store(documents):
    """Split documents into chunks and build a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(INDEX_DIR))
    return store




def get_qa_chain(store, k: int = 3):
    """Create a RetrievalQA chain from the vector store."""
    safe_k = max(1, min(k, 10))
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
                "You are a number theory assistant.\n"
                "Use the provided context to answer the question.\n"
                "If the answer is partially present, try to explain it using the context.\n"
                "Only say 'I don't know based on the provided documents' if absolutely nothing relevant is found.\n"
                "Context:{context}\n"
                "Question: {question}\n"
                "Answer in clear, exam-style explanation.\n"
        ),
    )
    
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=store.as_retriever(search_kwargs={"k": safe_k}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return chain


# --------------- routes ---------------

@app.get("/", response_class=HTMLResponse)
async def home():
    return Path("static/index.html").read_text()


class QueryRequest(BaseModel):
    question: str
    k: int = 3


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_store
    
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    # Check file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Only these file types are supported: {allowed}")
    
    # Sanitize filename
    safe_name = Path(file.filename).name
    file_path = UPLOAD_DIR / safe_name
    
    # Save uploaded file
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    logger.info("Uploaded file saved: %s", safe_name)
    
    try:
        # Load and build vector store
        documents = load_document(str(file_path))
        new_store = build_vector_store(documents)
        if vector_store is None:
            vector_store = new_store
        else:
            vector_store.merge_from(new_store)
            vector_store.save_local(str(INDEX_DIR))

        query_cache.clear()
        logger.info("Vector store updated for file: %s", safe_name)
        
        return {
            "message": f"'{safe_name}' uploaded and indexed successfully.",
            "pages": len(documents)
        }
    except Exception as e:
        logger.exception("Failed to process uploaded file: %s", safe_name)
        raise HTTPException(status_code=500, detail=f"Failed to process file: {str(e)}")


@app.post("/query")
async def query_document(req: QueryRequest):
    global vector_store
    
    if vector_store is None:
        raise HTTPException(status_code=400, detail="No document has been uploaded yet. Please upload a document first.")
    
    try:
        normalized_question = req.question.strip().lower()
        safe_k = max(1, min(req.k, 10))
        cache_key = f"k={safe_k}|q={normalized_question}"

        if cache_key in query_cache:
            logger.info("Cache hit for question: %s", req.question)
            return query_cache[cache_key]

        logger.info("Processing question with k=%s", safe_k)
        chain = get_qa_chain(vector_store, k=safe_k)
        result = chain.invoke({"query": req.question})

        response = {
            "answer": result["result"],
            "source_documents": [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in result.get("source_documents", [])
            ],
            "k": safe_k,
        }
        query_cache[cache_key] = response
        return response
    except Exception as e:
        logger.exception("Error while processing question.")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}") 


@app.get("/documents")
async def list_documents():
    files = sorted([f for f in UPLOAD_DIR.iterdir() if f.is_file()], key=lambda f: f.name)
    return {
        "documents": [
            {
                "name": f.name,
                "size_bytes": f.stat().st_size,
                "modified_at": f.stat().st_mtime,
            }
            for f in files
        ]
    }
