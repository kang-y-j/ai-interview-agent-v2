"""Inspect resume chunks locally without embeddings or API calls."""

import argparse
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def main():
    parser = argparse.ArgumentParser(description="이력서 PDF 청크와 중복 구간 확인")
    parser.add_argument("pdf", nargs="?", type=Path, default=Path(__file__).with_name("resume.pdf"))
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--show-text", action="store_true", help="개인정보를 포함한 청크 원문 출력")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.size:
        parser.error("0 <= overlap < size 조건을 확인하세요.")

    pages = PyPDFLoader(str(args.pdf)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.size, chunk_overlap=args.overlap, add_start_index=True
    )
    chunks = splitter.split_documents(pages)
    print(f"{args.pdf.name} | {len(pages)}페이지 | {sum(len(p.page_content) for p in pages)}자"
          f" | {len(chunks)}개 청크 | size={args.size}, overlap={args.overlap}")
    ends = {}
    for number, chunk in enumerate(chunks, 1):
        page = chunk.metadata["page"]
        start = chunk.metadata["start_index"]
        text = chunk.page_content
        end = start + len(text)
        if start < 0 or pages[page].page_content[start:end] != text:
            raise ValueError(f"C{number} 원문 위치를 확인할 수 없습니다.")
        # 같은 페이지의 원문 위치로 계산한다. 생략된 줄바꿈은 중복이 아니다.
        overlap = max(0, ends.get(page, 0) - start)
        print(f"C{number:02} | p{page+1} [{start}:{end}] | {len(text)}자 | 앞 청크와 중복 {overlap}자")
        if args.show_text:
            print(text, end="\n\n")
        ends[page] = end


if __name__ == "__main__":
    main()
