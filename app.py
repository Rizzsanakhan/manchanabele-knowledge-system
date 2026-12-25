import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(page_title="Manchanabele Knowledge System", page_icon="💧")
st.title("💧 Manchanabele Knowledge System")
st.caption("AI-powered dam knowledge assistant")

@st.cache_resource
def setup():
    model = SentenceTransformer(
        "BAAI/bge-m3",
        device="cpu",
        local_files_only=False,
        model_kwargs={"use_safetensors": True}
    )
    db = chromadb.PersistentClient(path="vector_db")
    collection = db.get_collection(
        "manchanabele", embedding_function=None
    )
    return model, collection, genai.Client()

model, collection, client = setup()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask anything about Manchanabele Dam"):
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    st.chat_message("user").write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching dam records..."):
            try:
                vector = model.encode(
                    question, normalize_embeddings=True
                ).tolist()

                results = collection.query(
                    query_embeddings=[vector], n_results=5
                )

                context = "\n\n".join(
                    f"Source: {m['source']}, PDF Page {m['page']}\n{d}"
                    for d, m in zip(
                        results["documents"][0],
                        results["metadatas"][0]
                    )
                )

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=f"""
Answer using only these documents.
Cite filenames and PDF page numbers.
Highlight conflicting values.
Do not invent information.
Treat extracted data as unverified.

Context: {context}
Question: {question}
"""
                )
                answer = response.text
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as e:
                st.error(str(e))

st.sidebar.header("Knowledge Database")
st.sidebar.metric("Indexed chunks", collection.count())
st.sidebar.caption("Technical data pending verification.")
