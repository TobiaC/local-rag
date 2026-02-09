import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

LLM_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text:latest"
PDF_PATH = "pdfs/"

model = ChatOllama(model=LLM_MODEL)
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

documents = []

for filename in os.listdir(PDF_PATH):
    if filename.lower().endswith(".pdf"):
        file_path = os.path.join(PDF_PATH, filename)
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        documents.extend(docs)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=750,
    chunk_overlap=300,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(documents)

vector_store = FAISS.from_documents(all_splits, embedding=embeddings)


@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context into state messages."""
    last_query = request.state["messages"][-1].text
    retrieved_docs = vector_store.max_marginal_relevance_search(
        last_query, k=10, fetch_k=20
    )

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    system_message = (
        "You are a documentation assistant. Use only the following context in your response:"
        f"\n\n{docs_content}"
        "If you can't find an answer, say you don't know."
        "Answer to questions related to the provided context only."
    )

    return system_message


agent = create_agent(model, tools=[], middleware=[prompt_with_context])
