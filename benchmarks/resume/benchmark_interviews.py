"""Prepare locally by default. --generate sends masked context to GPT-4o-mini."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from dotenv import dotenv_values
from openai import OpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from inspect_embeddings import load_model, embed, cosine_scores
from benchmark_rerank import bge_scorer

ROOT = Path(__file__).resolve().parent
QUERY = "스킬 프로젝트 경험 학력 자격증"
MODEL = "gpt-4o-mini"
MODES = ["full", "rag", "bge"]


def mask(text):
    lines = []
    for line in text.splitlines():
        if re.search(r"이메일|휴대폰|주소|https?://|@|1999|010[- ]|희망연봉", line):
            continue
        line = re.sub(r"-?\s*3,400~3,600만원", "", line)
        line = re.sub(r"^[가-힣]{3}(?=신입| 자기소개서)", "", line)
        lines.append(line)
    return "\n".join(lines)


def prepare():
    # Masking was reviewed for this PDF only.
    if hashlib.sha256((ROOT / "resume.pdf").read_bytes()).hexdigest() != (
        "7340adbfe4e76e2b2ea8cca2b6601ae80107314f44cc292c366351eed48853ec"
    ):
        raise ValueError("새 이력서의 개인정보 처리 규칙을 먼저 확인하세요.")
    tok, model = load_model()
    score = bge_scorer()
    pages = PyPDFLoader(str(ROOT / "resume.pdf")).load()
    texts = [c.page_content for c in RecursiveCharacterTextSplitter(
        chunk_size=300, chunk_overlap=50).split_documents(pages)]
    if len(texts) != 11:
        raise ValueError("Check resume version and redaction rules")
    full = mask("\n".join(p.page_content for p in pages))
    embed(["query: " + QUERY], tok, model)
    score(QUERY, texts[0])
    results = []
    for _ in range(3):
        start = time.perf_counter()
        docs = embed(["passage: " + t for t in texts], tok, model)
        query = embed(["query: " + QUERY], tok, model)[0]
        order = np.argsort(-cosine_scores(docs, query), kind="stable").tolist()
        first = time.perf_counter()
        ranked = sorted(order[:10], key=lambda i: -score(QUERY, texts[i]))
        end = time.perf_counter()
        results.append(dict(full=0, rag=first-start, bge=end-start))
    selected = {"rag": order[:3], "bge": ranked[:3]}
    contexts = {"full": full, **{m: mask("\n".join(texts[i] for i in ids))
                                for m, ids in selected.items()}}
    print(selected, results, flush=True)
    return contexts, selected, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    contexts, selected, times = prepare()
    if not args.generate:
        print(contexts["full"][:480])
        return
    path = ROOT / "interview_results.json"
    data = dict(model=MODEL, chunks={m: [f"C{i+1:02}" for i in ids] for m, ids in selected.items()},
                times=times, runs=[])
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["chunks"] != data["chunks"] or saved["model"] != MODEL:
            raise ValueError("Existing run differs")
        data = saved
    client = OpenAI(api_key=dotenv_values(ROOT / ".env")["OPENAI_API_KEY"],
                    base_url="https://api.openai.com/v1", max_retries=0, timeout=45)
    for r in range(3):
        for mode in MODES[r:] + MODES[:r]:
            if any(x["mode"] == mode and x["round"] == r+1 for x in data["runs"]):
                continue
            prompt = ("아래 이력서 내용을 보고 면접 질문 3개를 한국어로 만들어줘.\n"
                      "번호를 붙여서 질문만 출력하고 다른 설명은 하지마.\n\n이력서 내용:\n" + contexts[mode])
            start = time.perf_counter()
            try:
                res = client.chat.completions.create(model=MODEL, temperature=0.3,
                    max_completion_tokens=400, store=False, messages=[
                        {"role":"system","content":"You are a professional AI developer interviewer. Create sharp interview questions based on the resume."},
                        {"role":"user","content":prompt}])
            except Exception as err:
                raise SystemExit(f"{type(err).__name__} {getattr(err,'code',None)}") from None
            seconds = time.perf_counter()-start
            usage = res.usage
            cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0
            usd = (usage.prompt_tokens*.15 - cached*.075 + usage.completion_tokens*.60)/1e6
            row = dict(round=r+1, mode=mode, model=res.model, input=usage.prompt_tokens,
                       cached=cached, output=usage.completion_tokens, usd=usd, llm_s=seconds,
                       total_s=seconds+data["times"][r][mode], questions=res.choices[0].message.content)
            data["runs"].append(row)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(mode, r+1, seconds, usd, flush=True)


if __name__ == "__main__":
    main()
