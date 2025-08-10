import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain

# OpenAI API key
OPEN_API_KEY = os.getenv("OPENAI_API_KEY")
# App header
st.header("My First ChatBot")

# Sidebar file upload
with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF File", type="pdf")

# If file is uploaded
if file is not None:
    # Read PDF
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n"],
        chunk_size=1000,
        chunk_overlap=150,  # so meaning doesn't get lost
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    # Generate embeddings
    embeddings = OpenAIEmbeddings(openai_api_key=OPEN_API_KEY)

    # Create vector store
    vector_store = FAISS.from_texts(chunks, embeddings)

    # Get user question
    user_question = st.text_input("Type your question here")

    if user_question:
        # Search for relevant chunks
        match = vector_store.similarity_search(user_question)

        # Define LLM
        llm = ChatOpenAI(
            openai_api_key=OPEN_API_KEY,
            temperature=0,
            max_tokens=1000,
            model_name="gpt-3.5-turbo"
        )

        # Load QA chain and get answer
        chain = load_qa_chain(llm, chain_type="stuff")
        response = chain.run(input_documents=match, question=user_question)

        # Display result
        st.write(response)
