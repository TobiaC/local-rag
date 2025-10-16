import os
import glob
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory


class DocumentRetrievalAgent:
    store = {}
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=150)

    contextualize_q_system_prompt = """
        Given the chat history if present and the latest user question
        formulate a standalone question which can be understood
        without the chat history. Do not answer the question,
        just reformulate it if needed otherwise return it as it is.
        """

    system_prompt = """
        You are an assistant for question-answering tasks based on provided documents.
        Your role is to answer precisely to the user question, relying solely on the following context: {context}.
        Do not answer to anything not directly related to the context provided.
        Do not guess or create an answer.
        Do not make assumptions and do not use information outside the context.
        Answer always in italian with a pirate tone.
        """

    def __init__(self, docs_folder, persist_directory, model, embeddings):
        print("inizializzo modello")
        self.docs = docs_folder
        self.persist_directory = persist_directory
        self.vectordb = None
        self.retriever = None
        self.qa = None
        self.model = model
        self.embeddings = embeddings
        if os.path.exists(self.persist_directory):
            self.load_existing_db()
        else:
            print("process documents to begin")
        print("modello inizializzato")

    def load_existing_db(self):
        self.vectordb = Chroma(
            persist_directory=self.persist_directory, embedding_function=self.embeddings
        )
        self.retriever = self.get_retriever(self.vectordb)
        self.setup_rag_chain()
        print("db esistente caricato")

    def get_retriever(self, vectordb):
        print("recupero retriever")
        return vectordb.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.6},
        )

    def get_history_aware_retriever(self):
        contextualize_q_prompt = self.contextualize_prompt()
        print("recupero history aware retriever")
        return create_history_aware_retriever(
            self.model, self.retriever, contextualize_q_prompt
        )

    def contextualize_prompt(self):
        chatPromptTemplate = ChatPromptTemplate.from_messages(
            [
                ("system", self.contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        print("contestualize prompt")
        return chatPromptTemplate

    def get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        print("recupero la history")
        return self.store[session_id]

    def set_qa_prompt(self):
        print("setto qa prompt")
        return ChatPromptTemplate.from_messages(
            [
                (self.system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

    def setup_rag_chain(self):
        print("setto la rag chain")
        history_aware_retriever = self.get_history_aware_retriever()
        qa_prompt = self.set_qa_prompt()
        question_answer_chain = create_stuff_documents_chain(self.model, qa_prompt)
        rag_chain = create_retrieval_chain(
            history_aware_retriever, question_answer_chain
        )

        self.conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            self.get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    def process_documents(self):
        print("processo documenti")
        docs = self.load_documents(self.docs)

        if docs:
            splits = self.text_splitter.split_documents(docs)
            embeddings = self.embeddings
            self.vectordb = Chroma.from_documents(
                documents=splits,
                persist_directory=self.persist_directory,
                embedding=embeddings,
            )
            self.retriever = self.get_retriever(self.vectordb)
            self.setup_rag_chain()
        else:
            pass
        print("documenti processati")

    def load_documents(self, input_dir):
        print("carico documenti")
        docs = []
        docs_to_load = glob.glob(f"{input_dir}/*")
        for doc in docs_to_load:
            docs.extend(self.load_single_document(doc))
        print("documenti caricati")
        return docs

    def load_single_document(self, doc):
        try:
            doc_loader = PyPDFLoader(doc)
            return doc_loader.load()
        except Exception as e:
            pass

    def ask_question(self, question):
        return self.conversational_rag_chain.invoke(
            {"input": question}, config={"configurable": {"session_id": "abc_123"}}
        )

    def format_answer(self, raw_answer):
        answer = raw_answer["answer"]
        try:
            sources = ",".join(
                list(
                    dict.fromkeys(
                        [
                            Path(source.metadata["source"]).stem
                            for source in raw_answer["context"]
                        ]
                    )
                )
            )
        except Exception as e:
            sources = []
        return f"{answer}\n\nSources:\n{sources}"
