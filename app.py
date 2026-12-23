import streamlit as st
from rag import Index, answer

st.title("NotesGPT")

@st.cache_resource
def load():
    return Index()

question = st.text_input("Ask from your notes")
if question:
    with st.spinner("Searching..."):
        st.write(answer(question, load().search(question)))
