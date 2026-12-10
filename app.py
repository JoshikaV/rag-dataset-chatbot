import streamlit as st
from rag_engine import RAGEngine

st.set_page_config(page_title="College FAQ Assistant", page_icon="🎓", layout="wide")

st.title("🎓 College FAQ Assistant")
st.caption("A Retrieval-Augmented Generation (RAG) chatbot that answers using the supplied FAQ dataset.")

@st.cache_resource(show_spinner="Loading dataset, embedding model, and FAISS index...")
def load_engine():
    return RAGEngine("data/college_faq.csv")

try:
    engine = load_engine()
except Exception as exc:
    st.error(f"Could not initialize the RAG system: {exc}")
    st.info("Check that data/college_faq.csv exists and that the required packages are installed.")
    st.stop()

with st.sidebar:
    st.header("About this chatbot")
    st.write("Answers are generated from the college FAQ dataset using semantic retrieval.")
    st.write(f"**Dataset records:** {len(engine.data)}")
    st.write(f"**Embedding model:** {engine.model_name}")
    st.write(f"**Retrieval threshold:** {engine.similarity_threshold:.2f}")
    st.divider()
    st.caption("If the dataset does not contain the answer, the chatbot should say so.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved source records"):
                for source in message["sources"]:
                    st.markdown(
                        f"**Record {source['record_id']} · Similarity {source['similarity']:.3f}**  \n"
                        f"Question: {source['question']}  \n"
                        f"Answer: {source['answer']}"
                    )

if prompt := st.chat_input("Ask a question about the college..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and preparing an answer..."):
            try:
                result = engine.answer(prompt)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Retrieved source records"):
                        for source in result["sources"]:
                            st.markdown(
                                f"**Record {source['record_id']} · Similarity {source['similarity']:.3f}**  \n"
                                f"Question: {source['question']}  \n"
                                f"Answer: {source['answer']}"
                            )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                st.error(f"An error occurred while generating the answer: {exc}")

if st.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()
