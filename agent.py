import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import phoenix as px
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from phoenix.otel import register

from prompts import query_sys_prompt, sys_prompt

session = px.launch_app()
PROJECT_NAME = "Tracing-local-RAG"
tracer_provider = register(
    project_name=PROJECT_NAME, endpoint="http://localhost:6006/v1/traces"
)

tracer = tracer_provider.get_tracer(__name__)

LLM_MODEL = "llama3.1:latest"
EMBED_MODEL = "nomic-embed-text:latest"
PDF_PATH = "pdfs/"

model = ChatOllama(model=LLM_MODEL)
query_model = ChatOllama(model="llama3.2:latest")
embeddings = OllamaEmbeddings(model=EMBED_MODEL)

documents = []


def load_docs():
    for filename in os.listdir(PDF_PATH):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(PDF_PATH, filename)
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            documents.extend(docs)


load_docs()


def split_text():
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=300,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(documents)
    return all_splits


all_splits = split_text()


vector_store = FAISS.from_documents(all_splits, embedding=embeddings)


@tracer.tool
def retrieve_context_from_query(query):
    retrieved_docs = vector_store.max_marginal_relevance_search(query, k=10, fetch_k=20)
    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return docs_content


@tool("retrieve_context")
def retrieve_context(query):
    """
    Search relevant information in the provided documents to match the user query
    Args:
        query: search terms to look for
    """
    if isinstance(query, dict):

        def extract_string(obj):
            if isinstance(obj, str):
                return obj
            elif isinstance(obj, dict):
                for v in obj.values():
                    res = extract_string(v)
                    if res:
                        return res
            elif isinstance(obj, list):
                for item in obj:
                    res = extract_string(item)
                    if res:
                        return res
            return None

        query = extract_string(query)
        if not query:
            raise ValueError(
                "ERROR: no query string passed to the retrieve_context tool"
            )

    return retrieve_context_from_query(query)


query_rewrite_agent = create_agent(
    model=model, system_prompt=query_sys_prompt, debug=True
)


@tool
def query_rewrite_tool(query: str) -> str:
    """
    Rewrite user query to better match the relevant content and improve retrieval results.
    """
    response = query_rewrite_agent.invoke({"messages": [HumanMessage(query)]})
    return response["messages"][-1].content


agent = create_agent(
    model,
    tools=[retrieve_context, query_rewrite_tool],
    system_prompt=sys_prompt,
    debug=False,
)
