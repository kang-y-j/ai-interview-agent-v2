"""Local embedding and cosine similarity exercise. No API calls."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_model():
    folder = Path(snapshot_download(
        "Xenova/multilingual-e5-small", local_files_only=True,
        revision="761b726dd34fb83930e26aab4e9ac3899aa1fa78",
    ))
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    tokenizer.no_truncation()
    session = ort.InferenceSession(str(folder / "onnx/model_quantized.onnx"),
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts, tokenizer, session):
    tokens = tokenizer.encode_batch(texts)
    if any(len(t.ids) > 512 for t in tokens):
        raise ValueError("512토큰을 초과했습니다. 질문이나 청크를 줄여 주세요.")
    inputs = {
        "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
        "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
        "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64),
    }
    hidden = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
    # 문장 길이를 맞추려고 넣은 패딩은 빼고 토큰 벡터의 평균을 구한다.
    mask = inputs["attention_mask"][:, :, None]
    return (hidden * mask).sum(axis=1) / mask.sum(axis=1)


def cosine_scores(documents, query):
    # 각 행은 청크 하나. @ 연산으로 모든 청크와 질문의 내적을 계산한다.
    dots = documents @ query
    lengths = np.linalg.norm(documents, axis=1) * np.linalg.norm(query)
    return np.divide(dots, lengths, out=np.full(len(dots), np.nan), where=lengths > 1e-12)


def main():
    parser = argparse.ArgumentParser(description="이력서 청크와 질문의 코사인 유사도 비교")
    parser.add_argument("query", nargs="?", default="불필요한 LLM 호출을 어떻게 줄였는가?")
    parser.add_argument("--show-text", action="store_true", help="상위 3개 원문 출력 (개인정보 포함 가능)")
    args = parser.parse_args()

    pages = PyPDFLoader(str(Path(__file__).with_name("resume.pdf"))).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50).split_documents(pages)
    if len(chunks) < 2:
        parser.error("비교할 청크가 두 개 이상 필요합니다.")

    if not args.query.strip():
        parser.error("질문을 입력하세요.")
    tokenizer, session = load_model()
    # E5 검색용 접두사를 붙이고 문서와 질문을 따로 계산한다.
    documents = embed(["passage: " + c.page_content for c in chunks], tokenizer, session)
    query = embed(["query: " + args.query], tokenizer, session)[0]
    scores = cosine_scores(documents, query)
    if not np.isfinite(scores).all():
        parser.error("유효한 유사도를 계산하지 못했습니다.")
    print("질문", args.query)
    print("E5 Small | 청크 행렬", documents.shape, "| 질문 벡터", query.shape)
    print("질문 벡터 앞 8개", np.round(query[:8], 4))
    print("순위  청크   코사인   페이지")
    for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1):
        chunk = chunks[i]
        print(f"{rank:2}    C{i+1:02}  {scores[i]:7.4f}   p{chunk.metadata['page']+1}")
        if rank == 1:
            print("      1위 벡터 앞 8개", np.round(documents[i, :8], 4))
            print(f"      내적 {documents[i] @ query:.6f} / "
                  f"({np.linalg.norm(documents[i]):.6f} × {np.linalg.norm(query):.6f}) = {scores[i]:.4f}")
        if args.show_text and rank <= 3:
            print(chunk.page_content, "\n")


if __name__ == "__main__":
    main()
