# 🤖 AI 면접관 에이전트 v2

이력서 PDF와 지원 직무를 바탕으로 모의 면접을 진행하는 웹 앱입니다. 면접관은 답변에 따라 꼬리질문을 이어가고, 면접이 끝나면 코치가 답변별 개선 예시와 종합 피드백을 제공합니다.

[라이브 데모](https://kfccckyj-ai-interview-agent.hf.space) · [로컬 실행](#로컬-실행) · [질문 생성 실험](#질문-생성-실험) · [이력서 검색 실험](#이력서-검색-실험)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![CrewAI](https://img.shields.io/badge/CrewAI-Agents-orange)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--5--mini-412991?logo=openai&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging_Face-Spaces-FFD21E)

## 프로젝트 배경

[첫 번째 버전](https://github.com/kang-y-j/ai-interview-agent)은 LangChain과 LangGraph로 구현한 터미널 기반 면접 도구였습니다. v2에서는 지원자가 이력서 내용을 다시 입력할 필요가 없도록 PDF 검색을 도입하고, CrewAI로 면접관과 코치의 역할을 분리했습니다.

구현 후에는 두 가지를 검증했습니다. 먼저 직무와 경력에 맞는 질문을 한 번에 하나씩 만들려면 어떤 지시가 필요한지 비교했습니다. 이어서 짧은 이력서의 일부만 검색해도 여러 프로젝트를 고르게 물을 수 있는지 확인했습니다.

## 면접 진행 방식

1. **이력서와 지원 조건 입력** — PDF를 올리고 AI/ML, 백엔드, 데이터 분석 등 9개 직무 분야 중 하나와 신입·주니어·시니어 중 한 수준을 선택합니다.
2. **기본 질문 3개 생성** — 이력서에서 관련 내용을 찾고, 검색된 텍스트의 한글과 영문자 비율로 한국어 또는 영어를 선택합니다. 직무와 경력 수준에 맞춰 질문마다 한 가지 주제에 집중합니다.
3. **답변과 꼬리질문** — 답변이 추상적이면 면접관이 같은 주제를 더 구체적으로 묻습니다. 기본 질문당 꼬리질문은 최대 2회입니다.
4. **답변별 코칭** — 면접이 끝나면 구체성·직무 이해도·전달력을 각각 5점 척도로 평가하고, 강점과 보완점, 개선된 답변 예시를 제시합니다.
5. **종합 피드백** — 전체 문답을 바탕으로 반복해서 나타난 강점과 개선점, 다음 면접 준비 방법, 10점 척도의 종합 점수를 제공합니다.

> **면접 흐름 예시** · 동작 설명을 위해 작성한 예시입니다.
>
> **면접관**　레시피 추천 기능에 Redis를 도입한 이유는 무엇인가요?
>
> **지원자**　같은 요청에 LLM이 레시피를 다시 생성하는 시간을 줄이기 위해서입니다.
>
> **꼬리질문**　두 추천 요청이 같다고 판단하는 기준은 무엇이었나요?

## 서비스 구조

```mermaid
flowchart TD
    A["Streamlit · PDF 업로드 및 직무 선택"] --> B["FastAPI · 업로드 검증"]
    B --> C["PyPDFLoader · 페이지별 텍스트 추출 및 청킹"]
    C --> D["OpenAI Embeddings · FAISS 인덱스 생성"]
    D --> E["상위 3개 청크 검색 및 언어 감지"]
    E --> F["면접관 · 기본 질문 3개 생성"]
    F --> G["사용자 답변"]
    G --> H{"꼬리질문이 필요한가?"}
    H -->|"필요 · 최대 2회"| I["면접관 · 꼬리질문 생성"]
    I --> G
    H -->|"다음 기본 질문"| G
    H -->|"면접 완료"| J["면접 코치 · 답변별 평가 및 종합 피드백"]
```

### 검색과 생성

[검색 코드](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/backend/rag.py)는 PDF를 페이지별로 읽고 최대 300자, 목표 중복 50자로 나눕니다. OpenAI Embeddings로 청크를 벡터화하고 FAISS 인덱스를 만듭니다. 첫 질문을 만들 때는 `스킬 프로젝트 경험 학력 자격증`으로 상위 청크 3개를 한 번 검색합니다. 직무와 경력 수준은 질문 생성 단계에서 반영합니다.

### 에이전트 역할과 모델

[FastAPI 백엔드](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/backend/agents.py)와 [Hugging Face 배포용 코드](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/huggingface/agents.py)는 아래 네 작업에 모두 **`gpt-5-mini`**를 사용합니다.

| 역할 | 작업 | 판단에 사용하는 정보 |
|---|---|---|
| 면접관 | 기본 질문 생성 | 이력서 검색 결과, 직무, 경력 수준 |
| 면접관 | 꼬리질문 판단 및 생성 | 현재 질문과 답변, 이전 질문 목록 |
| 면접 코치 | 답변별 평가 | 해당 질문과 답변, 지원 조건 |
| 면접 코치 | 종합 피드백 | 전체 면접 기록, 지원 조건 |

서비스는 면접관과 코치의 역할을 나눕니다. 이 중 **기본 질문 생성 단계**는 한 명의 면접관이 맡습니다. 출제자와 검수자를 따로 둔 구성은 아래 V4 실험에서 비교했습니다.

### 실행 환경과 API

| 환경 | 구성 |
|---|---|
| 로컬 | [Streamlit 화면](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/frontend/app.py)이 HTTP로 [FastAPI 서버](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/backend/main.py)를 호출합니다. 요청 데이터는 Pydantic으로 검증합니다. |
| Hugging Face Spaces | [통합 Streamlit 앱](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/huggingface/app.py)이 검색과 에이전트 함수를 직접 호출합니다. 별도 FastAPI 서버 없이 실행하며, Space의 Secrets에 `OPENAI_API_KEY`를 설정합니다. |

<details>
<summary>로컬 FastAPI 엔드포인트</summary>

| 요청 | 동작 |
|---|---|
| `POST /upload` | PDF로 벡터 인덱스를 만들고 세션 ID 반환 |
| `POST /questions/{session_id}` | 해당 이력서에서 근거를 검색하고 기본 질문과 언어 반환 |
| `POST /followup` | 꼬리질문 필요 여부와 질문 반환 |
| `POST /evaluate` | 질문 하나와 답변 하나에 대한 코칭 |
| `POST /overall-feedback` | 전체 면접 기록에 대한 종합 평가 |

</details>

### 개인정보와 세션 관리

- 두 구현 모두 업로드를 5 MiB로 제한하고 `%PDF-` 헤더를 검사합니다. PDF 처리 후 임시 파일을 삭제합니다.
- FastAPI 서버는 세션별 FAISS 인덱스를 메모리에 보관합니다. 생성 후 1시간이 지난 세션은 업로드나 조회 시 정리합니다. 서버를 재시작하면 세션이 사라집니다.
- FastAPI에서 `APP_API_KEY`를 설정하면 주요 요청의 `X-API-Key` 헤더를 확인합니다. 브라우저의 허용 출처는 `ALLOWED_ORIGINS`로 설정합니다.
- 임베딩 생성에는 이력서 청크가, 면접 진행에는 검색 결과와 문답이 OpenAI API로 전송됩니다. 데모에는 연락처 등 개인 식별 정보를 제거한 PDF를 권장합니다.

## 로컬 실행

Python 3.13 기준입니다. 다음 명령은 Windows PowerShell에서 실행합니다.

```powershell
git clone https://github.com/kang-y-j/ai-interview-agent-v2.git
cd ai-interview-agent-v2
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

저장소 루트에 `.env`를 생성합니다. OpenAI API 호출에는 사용료가 발생합니다.

```dotenv
OPENAI_API_KEY=your_openai_api_key
# 선택 사항
# APP_API_KEY=your_shared_key
# API_URL=http://127.0.0.1:8000
# ALLOWED_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
```

저장소 루트에서 터미널 두 개를 열고 각각 실행합니다. 백엔드가 시작되면 [API 문서](http://127.0.0.1:8000/docs)에서 요청 형식을 확인할 수 있습니다.

```powershell
# 터미널 1 · 백엔드
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload --port 8000
```

```powershell
# 터미널 2 · 프론트엔드
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

<details>
<summary>저장소 구성</summary>

```text
ai-interview-agent-v2/
├── backend/           FastAPI 서버, 이력서 검색, 에이전트
├── frontend/          로컬 Streamlit 화면
├── huggingface/       Spaces 배포용 통합 앱과 의존성
├── eval/              질문 생성 프롬프트와 에이전트 구성 평가
├── benchmarks/
│   └── resume/        초기 앱, 검색 실험 코드, 집계표와 결과 분석
└── requirements.txt   로컬 서비스 의존성
```

</details>

## 검증에 사용한 모델

| 구분 | 모델 | 확인한 내용 |
|---|---|---|
| 현재 앱과 배포용 코드 | `gpt-5-mini` | 기본 질문, 꼬리질문, 답변 평가, 종합 피드백 |
| 질문 생성 실험 | V0는 `gpt-4o-mini`, V1~V4는 `gpt-5-mini` | 같은 평가 기준으로 생성 모델, 지시문, 검수 단계 비교 |
| 질문 채점 | `gpt-4o` | 생성한 질문을 네 가지 기준으로 채점 |
| 초기 앱의 이력서 검색 실험 | E5 Small, BGE Reranker v2 M3, `gpt-4o-mini` | 검색 순위와 입력 방식에 따른 프로젝트 반영도 비교 |

## 질문 생성 실험

**질문 하나에 여러 주제가 섞이는 문제를 어떻게 줄였을까?**

AI/ML·백엔드·데이터 분석 신입 이력서 3개에서 버전별로 총 9문항을 생성했습니다. 별도 심사 모델인 `gpt-4o`가 각 문항의 난이도, 직무 관련성, 이력서 근거, 단일 주제 여부를 각각 0점 또는 1점으로 채점했습니다. 표는 기준별 통과율과 네 기준의 평균입니다.

| 버전 | 변경한 조건 | 난이도 | 직무 관련성 | 이력서 근거 | 단일 주제 | 평균 |
|---|---|---:|---:|---:|---:|---:|
| V0 | 초기 지시문과 `gpt-4o-mini` | 100% | 89% | 100% | 100% | 97% |
| V1 | 생성 모델만 `gpt-5-mini`로 변경 | 89% | 100% | 100% | 22% | 75% |
| V2 | 직무·난이도·근거 조건 명시 | 100% | 100% | 100% | 11% | 78% |
| **V3** | **한 문항에 한 주제만 묻도록 명시** | **100%** | **100%** | **100%** | **100%** | **100%** |
| V4 | 출제자 생성 후 검수자가 수정 | 89% | 100% | 100% | 78% | 92% |

V2에서 V3로 바꾸자 단일 주제 기준을 통과한 질문이 9개 중 1개에서 9개로 늘었습니다. 검수 단계를 추가한 V4는 같은 기준에서 7개가 통과했습니다. 이 결과를 바탕으로 기본 질문 생성에는 V3를 채택했습니다.

V4는 [당시 구현](https://github.com/kang-y-j/ai-interview-agent-v2/commit/59412e3)에서 측정한 기록입니다. 표본이 작고 모델이 채점했으므로 이 수치는 해당 질문 세트에서의 상대 비교로 해석합니다.

[프롬프트 비교 결과](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/eval/results.md) · [단일·다중 에이전트 비교 결과](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/eval/results_multiagent.md)

## 이력서 검색 실험

**특정 정보를 잘 찾으면 첫 면접 질문지도 여러 경험을 고르게 다룰까?**

[초기 Streamlit 앱](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/benchmarks/resume/README.md)을 기준으로 3페이지 이력서 한 개를 분석했습니다. 2,594자를 청크 11개로 분할하고 E5 Small과 NumPy로 검색한 뒤 BGE로 후보를 재정렬했습니다. 이 실험의 질문 생성 모델은 `gpt-4o-mini`입니다.

### 구체적인 질문 20개로 검색했을 때

합성 질문 20개에 대한 근거 27개를 PDF 원문에서 확인했습니다. 청크 경계에서는 AICE 자격명과 취득 연월이 35자 중복돼 두 청크에 남았지만, `FastAPI`는 `Fa`와 `stAPI`로 갈라졌습니다. 청크 번호가 바뀌어도 채점할 수 있도록 근거의 원문 위치를 기준으로 정답을 연결했습니다.

| 검색 방식 | Recall@3 | nDCG@3 | 상위 3개로 모든 근거를 찾은 질문 |
|---|---:|---:|---:|
| E5 단독 | 92.5% | 0.8647 | 18/20 |
| E5 상위 5개 → BGE | 95.0% | 0.8938 | 19/20 |
| E5 상위 10개 → BGE | 100% | 0.9438 | 20/20 |

후보 10개를 한 쌍씩 재평가하자 CPU에서 질문당 추정 검색 시간이 약 26ms에서 2,517ms로 늘었습니다. 여기서 Recall@3는 **정답 청크를 찾은 비율**입니다. 앞선 V3의 100%는 **생성된 질문이 심사 기준을 통과한 비율**입니다.

### 고정 검색어 하나로 면접 질문 3개를 만들었을 때

입력 방식별로 3회씩 총 27문항을 생성했습니다. 프로젝트 이름이나 고유한 구현 과제로 특정 경험을 식별할 수 있는 문항을 집계했습니다.

| 입력 방식 | 특정 프로젝트를 묻는 문항 | 다룬 프로젝트 종류 | 평균 입력 토큰 | 평균 합산 시간 |
|---|---:|---:|---:|---:|
| 이력서 전체 입력 | 9/9 | 3/3 | 1,312 | 3.14초 |
| E5 상위 3개 | 2/9 | 1/3 | 484 | 3.20초 |
| E5 상위 10개 → BGE 상위 3개 | 3/9 | 1/3 | 456 | 4.86초 |

검색을 사용한 두 방식에서는 학력·기술과 자격증이 상위 청크 세 개 중 두 개를 차지했습니다. **이 이력서에서는 전체 입력만 매회 세 프로젝트를 모두 다뤘습니다.** 시간은 문서 임베딩을 포함한 검색과 API 응답을 합산했으며 전체 입력과 E5의 평균 차이는 회차별 변동보다 작았습니다.

현재 서비스는 OpenAI Embeddings와 FAISS를 사용합니다. 초기 앱의 결과를 현재 서비스에 적용하기 전에 V3 지시문과 `gpt-5-mini`로 같은 비교를 반복할 계획입니다.

[리랭킹 실험 기록](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/benchmarks/resume/reranking_notes.md) · [생성 질문 및 비용 분석](https://github.com/kang-y-j/ai-interview-agent-v2/blob/main/benchmarks/resume/interview_comparison.md)

## 다음 단계

- [ ] 이력서 길이와 프로젝트 수를 달리해 전체 입력, 고정 검색어, 프로젝트별 검색 비교
- [ ] 동일한 V3 지시문에서 생성 모델별 질문 품질과 API 비용 비교
- [ ] 서버 재시작 후에도 세션 만료 정책을 유지할 수 있는 외부 저장소 검토
- [ ] 면접 결과 PDF 리포트와 음성 답변 입력 지원

---

**강영재** · 개인 프로젝트 · 2026년 6월 서비스 개발, 12월 이력서 검색 실험

서비스 설계, 구현, 보안 점검, Hugging Face Spaces 배포 및 평가를 담당했습니다.
