import streamlit as st

from agent import agent

st.title("Nando")


def generate_response(query):
    with st.chat_message("assistant"):
        placeholder = st.empty()
        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        placeholder.markdown(result["messages"][-1].content)


user_input = st.chat_input("Scrivi qui...")

if user_input:
    # Mostra messaggio utente
    with st.chat_message("user"):
        st.markdown(user_input)

    # Genera risposta
    generate_response(user_input)
