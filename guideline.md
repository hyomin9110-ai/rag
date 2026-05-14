# [Project Prompt] 무배당 한화 실손의료보험 약관 기반 RAG 챗봇 웹 서비스 구축
## 1. 프로젝트 개요
-**목표:** 보험 약관 PDF를 파싱하여 RAG 파이프라인을 구축하고, **Streamlit**을 활용해 웹 챗봇 UI를 구현할 것.
-**사용 데이터:** [무배당 한화 실손의료보험 약관](https://m.hwgeneralins.com/upload/hmpag_upload/product/hanwha_gain_180529.pdf)
-**핵심 아키텍처 (하이브리드 구조):**
-**Embedding:** 로컬 환경 HuggingFace오픈소스 모델 (`jhgan/ko-sbert-nli`)
-**Vector DB:** 로컬 Chroma DB (`./chroma_db`)
-**LLM:** OpenAI 모델 (`gpt-4o-mini`)
-**제약 조건:**
1. **보안:** OpenAI API Key는 코드에 하드코딩하지 말고, `python-dotenv`를 활용해 `.env` 파일에서 불러올 것.
2. **시각화:** 데이터 처리(Chunking, Embedding) 시 **`tqdm`과 Streamlit의 `st.progress()`를 활용하여 터미널과 웹 UI 모두에 진행 상태(Progress Bar)를 시각적으로 표시**할 것.
3. **검증 UI:** 웹 UI에는 검색기(Retriever)가 참고한 '약관 원문(Context)'을 확인할 수 있는 토글(Expander)을 반드시 구현할 것.
4. **인코딩:** 한글 텍스트 깨짐 방지를 위해 모든 파일 및 텍스트 입출력 로직에 명시적으로 `encoding='utf-8'`을 설정할 것.
5. **네트워크 우회 (중요):** 사내망/프록시 환경을 고려하여 OpenAI API 호출 시 **TLS/SSL 인증서 검증을 우회**하도록 설정할 것.
---
## 2. 개발 환경 설정 가이드
```bash
# 1. uv가상환경 생성 및 활성화
uvvenv
# Windows: .venv\Scripts\activate / Mac,Linux: source .venv/bin/activate
# 2. 필수 패키지 설치
uvpip install streamlitlangchainlangchain-openailangchain-community langchain-huggingfacechromadbpypdfsentence-transformers requests python-dotenvtqdmhttpx