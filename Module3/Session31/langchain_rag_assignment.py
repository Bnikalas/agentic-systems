import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser  # Convert LLM message to plain string
from langchain_core.prompts import ChatPromptTemplate  # Build chat-style prompt with variables
from langchain_core.runnables import RunnablePassthrough
from langchain_openrouter import ChatOpenRouter

base_path = Path('policies')

def create_doc():

    base_path = Path('policies')
    base_path.mkdir(parents=True, exist_ok=True)

    doc = {"opening_hours.md" : '''# Opening Hours

    The café opens at 8:00 AM and closes at 10:00 PM on weekdays.
    Weekend hours are 9:00 AM to 11:00 PM.
    Orders after kitchen cutoff (30 minutes before closing) are not accepted.
    ''',
    "loyalty.md" : '''# Loyalty Rules

    Every 10 paid drinks earns one free regular coffee.
    Loyalty points reset every 1 January.
    Free drinks cannot be stacked with festival discounts on the same bill.
    '''}

    for filename,content in doc.items():
        filepath = base_path/filename
        filepath.write_text(content.strip(), encoding="utf-8")
        print(f'create file : {filename} at location {filepath}')


# Step -2 --> load document files

def load_doc(base_path):

    loader = DirectoryLoader(str(base_path),glob="**/*.md",loader_cls=TextLoader,loader_kwargs={"encoding": "utf-8"})
    documents = loader.load()  # Returns a list of LangChain Document objects
    #print(f"Original documents loaded: {documents}")

    text_splitter = RecursiveCharacterTextSplitter(  # Standard LangChain splitter
    chunk_size=800,  # Max characters per chunk (demo value)
    chunk_overlap=120,  # Shared tail between neighbouring chunks (~15%)
    add_start_index=True,  # Store where each chunk began in the source file
    )
    chunks = text_splitter.split_documents(documents)  # Apply splitting to loaded documents
    #print(f"Chunks generated: {chunks}")

    embeddings = HuggingFaceEmbeddings(model="thenlper/gte-large")  # Wrapper that calls OpenAI embeddings API

    vector_store = Chroma(  # Connect to (or create) a persisted Chroma database
        collection_name='cafe_policy_docs',  # Name of the collection for these handbook chunks
        embedding_function=embeddings,  # Model used to embed chunks and later queries
        host="localhost", port =8000,  # Save vectors under chroma_db/ for reuse
    )
    vector_store.add_documents(chunks)  # Embed each chunk and store in Chroma


def format_docs(docs):  # Join retrieved Document objects into one context string
    return "\n\n".join(doc.page_content for doc in docs) 


def get_relevant_documents(question):

    embeddings = HuggingFaceEmbeddings(model_name="thenlper/gte-large")  # SAME model as ingest, or retrieval breaks

    vector_store = Chroma(  # reload the persisted Chroma — no re-ingest happens in this stage
        collection_name='cafe_policy_docs',  # same collection name as ingest
        embedding_function=embeddings,  # same embedding function as ingest
        host="localhost", port =8000,  # same folder as ingest
    )

    retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k": 3})

    RAG_PROMPT = ChatPromptTemplate.from_template(  # Grounded prompt: context + question
    """You are a helpful campus café Q&A assistant.
    Use only the retrieved context to answer the user's question.
    If the answer is present in the context, answer clearly.
    If the answer is not present in the context, say: I don't know based on the provided documents.
    Do not use outside knowledge.
    Mention the source file name wherever possible.

    Context:
    {context}

    Question:
    {question}
    """
    )


    llm = ChatOpenRouter(model="nvidia/nemotron-3-ultra-550b-a55b:free",temperature=0)

    rag_chain = (  # Full LCEL RAG pipeline WITH retrieval
        {
            "context": retriever | format_docs,  # Retrieve chunks and format as one string
            "question": RunnablePassthrough(),  # Forward user question unchanged
        }
        | RAG_PROMPT  # Insert context + question into template
        | llm  # Generate answer
        | StrOutputParser()  # Return plain string (note the parentheses)
    )

    with_rag = rag_chain.invoke(question)
    print(with_rag)



if __name__ == "__main__":

    load_dotenv(override=True)  # read a local .env file and load its values (e.g. GROQ_API_KEY) into os.environ
    if not os.environ.get("OPENROUTER_API_KEY"):  # fail early with a friendly message, not a stack trace
        raise SystemExit("OPENROUTER_API_KEY is not set. Add it to a .env file: OPENROUTER_API_KEY=your-key-here")

    load_doc(base_path)

    queries = ['What time does the café close on weekdays?','What is the employee yoga class schedule?']

    for question in queries:
        print("\nQ:", question)
        get_relevant_documents(question)


