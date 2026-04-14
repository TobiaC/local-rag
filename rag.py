## LLAMA INDEX RAG PIPELINE
# starting point: Building Agentic RAG with Llamaindex course on deeplearning.ai
import os

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    SummaryIndex,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine.router_query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.lmstudio import LMStudio

load_dotenv()

LLM_MODEL = str(os.getenv("LLM_MODEL"))
BASE_URL = str(os.getenv("BASE_URL"))
EMBED_MODEL = str(os.getenv("EMBED_MODEL"))

embedding = OllamaEmbedding(
    model_name=EMBED_MODEL,
)
llm = LMStudio(
    model_name=LLM_MODEL,
    base_url=BASE_URL,
    temperature=0,
    timeout=600,
    is_chat_model=False,
)

# GLOBAL SETTINGS
Settings.llm = llm
Settings.embed_model = embedding

## DOCUMENTS LOADING
documents = SimpleDirectoryReader(input_files=["pdfs/libretto.pdf"]).load_data()

# SPLITTING
splitter = SentenceSplitter(chunk_size=1024)
nodes = splitter.get_nodes_from_documents(documents)
print(nodes)

# INDEX
vector_index = VectorStoreIndex(nodes, embed_model=embedding)
summary_index = SummaryIndex(nodes, embed_model=embedding)

# QUERY ENGINE
summary_query_engine = summary_index.as_query_engine(
    llm=llm,
    response_mode="simple_summarize",
    # use_async=True,
)
vector_query_engine = vector_index.as_query_engine(llm=llm)


summary_tool = QueryEngineTool.from_defaults(
    query_engine=summary_query_engine,
    description=("Useful for summarization questions related to provided documents"),
)

vector_tool = QueryEngineTool.from_defaults(
    query_engine=vector_query_engine,
    description=("Useful for retrieving specific context from provided documents."),
)


query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[
        summary_tool,
        vector_tool,
    ],
    verbose=True,
    llm=llm,
)

response = query_engine.query("come si chiama il candidato?")
print(str(response))
