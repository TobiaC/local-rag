import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import faiss
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.document_loaders import (
    PyPDFLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

LLM_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text:latest"
PDF_PATH = "pdfs/"

model = ChatOllama(model=LLM_MODEL)
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

embedding_dim = len(embeddings.embed_query("hello world"))
index = faiss.IndexFlatL2(embedding_dim)

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)

documents = []

for filename in os.listdir(PDF_PATH):
    if filename.lower().endswith(".pdf"):
        file_path = os.path.join(PDF_PATH, filename)
        print("caricamento del file: ", file_path)
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        documents.extend(docs)
print(len(documents))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=750,
    chunk_overlap=200,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(documents)

document_ids = vector_store.add_documents(documents=all_splits)


@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context into state messages."""
    last_query = request.state["messages"][-1].text
    retrieved_docs = vector_store.similarity_search(last_query, k=2, fetch_k=2)

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    system_message = (
        "You are a documentation assistant. Use only the following context in your response:"
        f"\n\n{docs_content}"
        "If you can't find an answer, say you don't know."
        "Answer to questions related to the provided context only."
    )

    return system_message


agent = create_agent(model, tools=[], middleware=[prompt_with_context])
