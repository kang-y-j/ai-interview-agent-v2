import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from crewai import Agent, Task, Crew, LLM

load_dotenv()

st.title("🤖 AI 면접관 에이전트")
st.write("이력서 기반으로 면접 질문을 생성하고 답변을 평가해줍니다.")

# 1. PDF 업로드
uploaded_file = st.file_uploader("이력서 PDF를 업로드하세요", type="pdf")

if uploaded_file:
    # 2. 업로드된 파일 저장
    with open("temp_resume.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("이력서 업로드 완료!")

    if st.button("면접 시작"):
        with st.spinner("이력서 분석 중..."):
            # 3. RAG 설정
            embeddings = OpenAIEmbeddings()
            loader = PyPDFLoader("temp_resume.pdf")
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=300,
                chunk_overlap=50
            )
            chunks = text_splitter.split_documents(documents)
            vectorstore = FAISS.from_documents(chunks, embeddings)

            def search_resume(query):
                docs = vectorstore.similarity_search(query, k=3)
                return "\n".join([doc.page_content for doc in docs])

            resume_content = search_resume("스킬 프로젝트 경험 학력 자격증")

            # 4. 질문 생성
            llm = LLM(model="gpt-4o-mini")

            interviewer = Agent(
                role="interviewer",
                goal="Create sharp interview questions based on the resume",
                backstory="You are a professional AI developer interviewer.",
                llm=llm,
                verbose=False
            )

            task1 = Task(
                description=f"""아래 이력서 내용을 보고 면접 질문 3개를 한국어로 만들어줘.
번호를 붙여서 질문만 출력하고 다른 설명은 하지마.

이력서 내용:
{resume_content}
""",
                expected_output="번호가 붙은 면접 질문 3개",
                agent=interviewer
            )

            crew1 = Crew(agents=[interviewer], tasks=[task1], verbose=False)
            result1 = crew1.kickoff()
            questions_text = str(result1)

            # 5. 질문 파싱
            questions = []
            for line in questions_text.strip().split("\n"):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith("-")):
                    questions.append(line)

            st.session_state.questions = questions
            st.session_state.resume_content = resume_content
            st.session_state.vectorstore = vectorstore
            st.session_state.started = True

# 6. 질문 & 답변 UI
if "started" in st.session_state and st.session_state.started:
    st.subheader("📋 면접 질문")

    answers = []
    for i, q in enumerate(st.session_state.questions):
        st.write(f"**{q}**")
        answer = st.text_area(f"답변 {i+1}", key=f"answer_{i}")
        answers.append(answer)

    if st.button("답변 제출 및 평가"):
        llm = LLM(model="gpt-4o-mini")

        evaluator = Agent(
            role="evaluator",
            goal="Evaluate the applicant's answer and give detailed feedback in Korean",
            backstory="You are an expert hiring consultant who evaluates interview answers fairly.",
            llm=llm,
            verbose=False
        )

        for i, (question, answer) in enumerate(zip(st.session_state.questions, answers)):
            if answer.strip():
                with st.spinner(f"질문 {i+1} 평가 중..."):
                    task_eval = Task(
                        description=f"""아래 면접 질문과 지원자의 답변을 평가해줘. 한국어로 답해줘.

면접 질문: {question}
지원자 답변: {answer}

평가 항목:
1. 답변의 구체성 (1-5점)
2. 기술적 이해도 (1-5점)
3. 개선할 점
4. 잘한 점
""",
                        expected_output="답변 평가 및 피드백",
                        agent=evaluator
                    )

                    crew_eval = Crew(agents=[evaluator], tasks=[task_eval], verbose=False)
                    result_eval = crew_eval.kickoff()

                    st.subheader(f"📊 질문 {i+1} 평가 결과")
                    st.write(result_eval.raw)
                    st.divider()