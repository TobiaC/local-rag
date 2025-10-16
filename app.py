import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_ollama.embeddings import OllamaEmbeddings
from doc_retrieval_agent import DocumentRetrievalAgent

if "agent" not in st.session_state:
    st.session_state.agent = None

if "conversations" not in st.session_state:
    st.session_state.conversations = {"New chat": []}

if "active_conversation" not in st.session_state:
    st.session_state.active_conversation = "New chat"

if "docs_folder" not in st.session_state:
    st.session_state.docs_folder = None


def setup_agent():
    docs_folder = st.session_state.docs_folder
    print(docs_folder)
    persist_directory = "db/chroma"
    model = OllamaLLM(model="gemma3:4b")
    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
    st.session_state.agent = DocumentRetrievalAgent(
        docs_folder, persist_directory, model, embeddings
    )


st.title("Gino")
st.subheader("So solo cose che tutti sanno, il resto non lo so.")

st.session_state.docs_folder = st.text_input(
    "Immetti il percorso della cartella dei tuoi documenti"
)
st.button("Imposta modello", on_click=setup_agent)
st.button(
    "Processa i documenti",
    on_click=lambda x="": st.session_state.agent.process_documents(),
)

# st.sidebar.header("Chat")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

placeholder = st.empty()

if st.session_state.conversations[st.session_state.active_conversation] is None:
    st.session_state.conversations[st.session_state.active_conversation] = []

messages = st.session_state.conversations[st.session_state.active_conversation]

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input():
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.conversations[st.session_state.active_conversation].append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("assistant"):
        response = st.session_state.agent.ask_question(prompt)
        formatted_response = st.session_state.agent.format_answer(response)
        st.write(formatted_response)
    st.session_state.conversations[st.session_state.active_conversation].append(
        {"role": "assistant", "content": formatted_response}
    )
