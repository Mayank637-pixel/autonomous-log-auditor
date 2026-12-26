
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


KNOWLEDGE_BASE_DIR = Path("data/knowledge_base")
FAISS_INDEX_DIR = Path("data/faiss_index")


def load_documents():
    documents = []

    for file_path in KNOWLEDGE_BASE_DIR.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8",
            )

        elif file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))

        else:
            continue

        documents.extend(loader.load())

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )

    return splitter.split_documents(documents)


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def build_vector_store():
    """Build a fresh FAISS index from knowledge base documents."""

    documents = load_documents()

    if not documents:
        raise ValueError("No documents found in the knowledge base.")

    chunks = split_documents(documents)

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        chunks,
        embeddings,
    )

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(FAISS_INDEX_DIR))

    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")
    print("FAISS index saved.")

    return vector_store


def load_vector_store():
    """Load the previously saved FAISS index."""

    if not (FAISS_INDEX_DIR / "index.faiss").exists():
        raise FileNotFoundError(
            "FAISS index not found. Run build_vector_store() first."
        )

    embeddings = get_embeddings()

    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_knowledge(query: str, k: int = 4):
    """Retrieve the most relevant knowledge chunks."""

    vector_store = load_vector_store()

    results = vector_store.similarity_search(
        query,
        k=k,
    )

    formatted_results = []

    for document in results:
        source = document.metadata.get("source", "Unknown source")

        formatted_results.append(
            f"Source: {source}\n"
            f"Content:\n{document.page_content}"
        )

    return "\n\n---\n\n".join(formatted_results)
