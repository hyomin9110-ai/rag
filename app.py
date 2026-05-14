import os
import warnings
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "hanwha_gain_180529.pdf"
CHROMA_DIR = BASE_DIR / "chroma_db"
EMBEDDING_MODEL = "jhgan/ko-sbert-nli"
LLM_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
ADD_BATCH_SIZE = 16

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "당신은 정확한 보험 약관 분석가입니다. 반드시 제공된 [Context]만을 바탕으로 "
            "[Question]에 답하세요. [Context]에 없는 내용은 절대 지어내지 말고 "
            "'제공된 약관에서는 확인할 수 없습니다'라고 답변하세요.",
        ),
        ("human", "[Context]\n{context}\n\n[Question]\n{question}"),
    ]
)


load_dotenv(dotenv_path=BASE_DIR / ".env", encoding="utf-8")
warnings.filterwarnings("ignore", message="Unverified HTTPS request")


def make_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_and_split_pdf(pdf_path: Path):
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks: {len(chunks)}", flush=True)
    return chunks


def existing_chroma_count(vectorstore: Chroma) -> int:
    try:
        return int(vectorstore._collection.count())
    except Exception:
        return 0


def build_or_load_vectorstore(embeddings: HuggingFaceEmbeddings) -> Chroma:
    vectorstore = Chroma(
        collection_name="hanwha_gain_terms",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    if existing_chroma_count(vectorstore) > 0:
        st.sidebar.success("데이터 준비 완료")
        return vectorstore

    with st.status("약관 데이터를 준비하는 중입니다.", expanded=True) as status:
        st.write("PDF를 로드하고 텍스트를 분할합니다.")
        chunks = load_and_split_pdf(PDF_PATH)
        st.write(f"분할된 총 Chunk 개수: {len(chunks)}")

        progress = st.progress(0, text="Vector DB에 청크를 저장하는 중입니다.")
        total = len(chunks)

        for start in tqdm(range(0, total, ADD_BATCH_SIZE), desc="Embedding chunks"):
            end = min(start + ADD_BATCH_SIZE, total)
            batch = chunks[start:end]
            ids = [f"chunk-{index}" for index in range(start, end)]
            vectorstore.add_documents(batch, ids=ids)
            progress.progress(end / total, text=f"Vector DB 저장 중: {end}/{total}")

        vectorstore.persist()
        progress.progress(1.0, text="Vector DB 저장 완료")
        status.update(label="약관 데이터 준비 완료", state="complete", expanded=False)

    st.sidebar.success("데이터 준비 완료")
    return vectorstore


def make_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY가 설정되지 않았습니다. 프로젝트 루트에 .env 파일을 만들어 주세요.")
        st.code("OPENAI_API_KEY=your_openai_api_key_here", language="bash")
        st.stop()

    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=api_key,
        temperature=0,
        http_client=httpx.Client(verify=False),
    )


def format_context(docs) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page")
        page_text = f"{page + 1}쪽" if isinstance(page, int) else "쪽 정보 없음"
        formatted.append(f"[문서 {index} / {page_text}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def render_messages():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("contexts"):
                with st.expander("AI가 참고한 약관 원본 보기"):
                    for index, doc in enumerate(message["contexts"], start=1):
                        page = doc.metadata.get("page")
                        page_text = f"{page + 1}쪽" if isinstance(page, int) else "쪽 정보 없음"
                        st.markdown(f"**Context {index} ({page_text})**")
                        st.write(doc.page_content)


def main():
    st.set_page_config(page_title="한화 실손의료보험 약관 AI 챗봇", page_icon="💬")
    st.title("한화 실손의료보험 약관 AI 챗봇")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    llm = make_llm()
    embeddings = make_embeddings()
    vectorstore = build_or_load_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    render_messages()

    question = st.chat_input("약관에 대해 궁금한 내용을 입력하세요.")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("약관 원문을 검색하고 답변을 생성하는 중입니다."):
            docs = retriever.invoke(question)
            context = format_context(docs)
            response = llm.invoke(PROMPT.format_messages(context=context, question=question))
            answer = response.content

        st.markdown(answer)
        with st.expander("AI가 참고한 약관 원본 보기"):
            for index, doc in enumerate(docs, start=1):
                page = doc.metadata.get("page")
                page_text = f"{page + 1}쪽" if isinstance(page, int) else "쪽 정보 없음"
                st.markdown(f"**Context {index} ({page_text})**")
                st.write(doc.page_content)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "contexts": docs}
    )


if __name__ == "__main__":
    main()
