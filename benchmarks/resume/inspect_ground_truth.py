"""Resolve page quotes to source offsets and check chunk coverage locally."""
import argparse
import hashlib
import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent


def locate(text, quote):
    # PDF 줄바꿈으로 끊긴 단어를 찾되 좌표는 원문 기준으로 복원한다.
    positions = [i for i, char in enumerate(text) if not char.isspace()]
    compact = "".join(text[i] for i in positions)
    target = "".join(quote.split())
    start = compact.find(target)
    if not target or start < 0 or compact.find(target, start + 1) >= 0:
        raise ValueError(f"원문에서 근거를 하나로 특정할 수 없습니다: {quote}")
    return positions[start], positions[start + len(target) - 1] + 1


def load_dataset(size=300, overlap=50):
    data = json.loads((ROOT / "ground_truth.json").read_text(encoding="utf-8"))
    pdf = ROOT / "resume.pdf"
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != data["pdf_sha256"]:
        raise ValueError("이력서 파일이 변경됐습니다. 정답 근거를 다시 검토하세요.")
    pages = PyPDFLoader(str(pdf)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    ).split_documents(pages)
    spans = []
    for i, chunk in enumerate(chunks, 1):
        page = chunk.metadata["page"] + 1
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        if start < 0 or pages[page-1].page_content[start:end] != chunk.page_content:
            raise ValueError(f"C{i:02} 원문 좌표 오류")
        spans.append((page, start, end))

    questions = data["questions"]
    for key in ("id", "query"):
        if len({q[key] for q in questions}) != len(questions):
            raise ValueError(f"중복된 {key}")
    for q in questions:
        if not q["evidence"] or not q["query"].strip():
            raise ValueError(q["id"])
        for item in q["evidence"]:
            page = item["page"]
            if not 1 <= page <= len(pages):
                raise ValueError(q["id"])
            a, b = locate(pages[page-1].page_content, item["quote"])
            item.update(start=a, end=b)
            # 같은 근거 전체를 담은 청크 중 하나만 검색해도 충족된다.
            item["alternatives"] = [
                f"C{i:02}" for i, (p, left, right) in enumerate(spans, 1)
                if p == page and left <= a and b <= right
            ]
    return chunks, questions


def main():
    parser = argparse.ArgumentParser(description="질문별 필수 근거와 해당 청크 확인")
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--show-evidence", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.size:
        parser.error("0 <= overlap < size 조건을 확인하세요.")
    chunks, questions = load_dataset(args.size, args.overlap)
    print(f"청크 {len(chunks)}개 | 질문 {len(questions)}개 | / = 또는, + = 모두 필요")
    split = 0
    for q in questions:
        groups = []
        for e in q["evidence"]:
            if not e["alternatives"]:
                split += 1
            groups.append("/".join(e["alternatives"]) or "단일 청크에 근거 전체 없음")
        print(q["id"], " + ".join(dict.fromkeys(groups)), "|", q["query"])
        if args.show_evidence:
            for e, group in zip(q["evidence"], groups):
                print(f"  {group} p{e['page']} [{e['start']}:{e['end']}] {e['quote']}")
    print(f"단일 청크에 온전히 포함되지 않은 근거 {split}건")


if __name__ == "__main__":
    main()
