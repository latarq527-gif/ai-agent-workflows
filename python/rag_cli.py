#!/usr/bin/env python3
"""Ask questions over your own documents and get answers with citations.

Pipeline: load documents -> split into chunks -> embed -> retrieve -> answer.

Two modes:

  --dry-run   No API key, no network, no third-party packages. Chunks are
              ranked with a small TF-IDF scorer and the answer is an
              extractive preview built from the best chunk. It exercises the
              whole path (loading, chunking, retrieval, citation formatting)
              without calling a model, so anyone can try the repo.

  default     LangChain: OpenAIEmbeddings + InMemoryVectorStore + ChatOpenAI.
              The model answers from the retrieved chunks only and has to
              cite them as [1], [2], ...

Examples:

  python rag_cli.py --docs examples/sample_docs --question "How are chunks scored?" --dry-run
  OPENAI_API_KEY=sk-... python rag_cli.py --docs ./papers --question "What is the retrieval step?"

Use --json for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".rst"}
PDF_SUFFIXES = {".pdf"}

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06ff]+")
SENTENCE_RE = re.compile(r"(?<=[.!?\u061f])\s+")
SEPARATORS = ("\n\n", "\n", ". ", " ")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does for from had has have how
    i if in into is it its of on or our so than that the their them then there these
    they this to was we were what when where which who why will with would you your
    about after all also any because been before between both each more most not only
    other over same some such use used using very""".split()
)

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages given to you.\n"
    "Rules:\n"
    "1. Use only facts that appear in the context.\n"
    "2. Cite every claim with the number of the passage it came from, like [1] or [2].\n"
    "3. If the context does not contain the answer, say so plainly and do not guess.\n"
    "4. Keep the answer short. Quote a short phrase from the passage when the wording matters."
)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Chunk:
    source: str
    page: int | None
    index: int
    text: str

    def label(self) -> str:
        where = self.source if self.page is None else f"{self.source} p.{self.page}"
        return f"{where} (chunk {self.index})"


@dataclass
class Hit:
    chunk: Chunk
    score: float | None = None


def split_text(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, cutting on paragraph, line, sentence, then word."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = -1
            for sep in SEPARATORS:
                idx = window.rfind(sep)
                if idx >= size // 3:
                    cut = start + idx + len(sep)
                    break
            if cut == -1:
                space = text.rfind(" ", start, end)
                cut = space if space > start else end
            end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def read_pdf(path: Path) -> list[tuple[int, str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(f"Reading {path} needs pypdf. Install it with: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        pages.append((number, page.extract_text() or ""))
    return pages


def read_document(path: Path) -> list[tuple[int | None, str]]:
    if path.suffix.lower() in PDF_SUFFIXES:
        return read_pdf(path)
    return [(None, path.read_text(encoding="utf-8", errors="replace"))]


def collect_files(inputs: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            files.extend(
                sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES | PDF_SUFFIXES)
            )
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"No such file or folder: {raw}")

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def load_chunks(inputs: Sequence[str], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    files = collect_files(inputs)
    if not files:
        raise SystemExit("No .md, .txt or .pdf files found in the paths you gave.")

    chunks: list[Chunk] = []
    for path in files:
        source = str(path)
        for page, text in read_document(path):
            for index, piece in enumerate(split_text(text, chunk_size, chunk_overlap)):
                chunks.append(Chunk(source=source, page=page, index=index, text=piece))

    if not chunks:
        raise SystemExit("Files were found but no text came out of them. Scanned PDFs need OCR before this tool can read them.")
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def retrieve_lexical(chunks: Sequence[Chunk], question: str, top_k: int) -> list[Hit]:
    """TF-IDF cosine ranking. Standard library only, deterministic, no model call."""
    token_lists = [tokenize(chunk.text) for chunk in chunks]
    document_frequency: Counter[str] = Counter()
    for tokens in token_lists:
        document_frequency.update(set(tokens))

    total = len(chunks)
    vectors: list[dict[str, float]] = []
    for tokens in token_lists:
        term_frequency = Counter(tokens)
        vector = {
            term: (1.0 + math.log(count)) * math.log((1.0 + total) / (1.0 + document_frequency[term])) + 1.0
            for term, count in term_frequency.items()
        }
        norm = math.sqrt(sum(weight * weight for weight in vector.values())) or 1.0
        vectors.append({term: weight / norm for term, weight in vector.items()})

    query_terms = Counter(tokenize(question))
    query_vector = {
        term: (1.0 + math.log(count)) * math.log((1.0 + total) / (1.0 + document_frequency.get(term, 0))) + 1.0
        for term, count in query_terms.items()
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_vector.values())) or 1.0
    query_vector = {term: weight / query_norm for term, weight in query_vector.items()}

    scored: list[Hit] = []
    for chunk, vector in zip(chunks, vectors):
        score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
        scored.append(Hit(chunk=chunk, score=score))

    scored.sort(key=lambda hit: hit.score or 0.0, reverse=True)
    matching = [hit for hit in scored if (hit.score or 0.0) > 0.0][:top_k]
    if matching:
        return matching
    # Nothing shares a word with the question: still show the leading chunks so the
    # caller can see what is indexed, but say so in the report.
    return scored[:top_k]


def retrieve_embeddings(
    chunks: Sequence[Chunk],
    question: str,
    top_k: int,
    embedding_model: str,
    base_url: str | None,
) -> list[Hit]:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model=embedding_model, base_url=base_url)
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(
        [
            Document(
                page_content=chunk.text,
                metadata={"source": chunk.source, "page": chunk.page, "chunk": chunk.index},
            )
            for chunk in chunks
        ]
    )
    hits: list[Hit] = []
    for document, score in store.similarity_search_with_score(question, k=top_k):
        metadata = document.metadata
        hits.append(
            Hit(
                chunk=Chunk(
                    source=str(metadata.get("source", "unknown")),
                    page=metadata.get("page"),
                    index=int(metadata.get("chunk", 0)),
                    text=document.page_content,
                ),
                score=float(score),
            )
        )
    return hits


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
def answer_extractive(question: str, hits: Sequence[Hit]) -> str:
    """Dry-run answer: the two sentences of the best chunk that overlap the question most."""
    if not hits:
        return "Nothing was retrieved, so there is no answer to show."

    best = hits[0].chunk
    sentences = [" ".join(s.split()) for s in SENTENCE_RE.split(best.text) if s.strip()]
    if not sentences:
        return best.text[:600]

    question_terms = set(tokenize(question))
    order = sorted(
        range(len(sentences)),
        key=lambda i: sum(1 for term in tokenize(sentences[i]) if term in question_terms),
        reverse=True,
    )
    picked = [sentences[i] for i in sorted(order[:2])]
    return " ".join(picked)[:600]


def answer_with_llm(
    question: str,
    hits: Sequence[Hit],
    model: str,
    base_url: str | None,
) -> str:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    context = "\n\n".join(f"[{position}] {hit.chunk.label()}\n{hit.chunk.text}" for position, hit in enumerate(hits, 1))
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )
    llm = ChatOpenAI(model=model, temperature=0, base_url=base_url)
    reply = llm.invoke(prompt.format_messages(context=context, question=question))
    content = reply.content
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def shorten(text: str, limit: int = 240) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


def render_text(question: str, hits: Sequence[Hit], answer: str, mode: str, files: int, chunks: int) -> str:
    lines = [
        f"Question: {question}",
        f"Mode: {mode}",
        f"Indexed: {files} file(s), {chunks} chunk(s)",
        "",
        f"Retrieved {len(hits)} chunk(s):",
    ]
    for position, hit in enumerate(hits, 1):
        score = "" if hit.score is None else f"  score={hit.score:.3f}"
        lines.append(f"  [{position}] {hit.chunk.label()}{score}")
        lines.append(f"      {shorten(hit.chunk.text)}")
    lines += ["", "Answer:", answer, "", "Sources:"]
    for position, hit in enumerate(hits, 1):
        lines.append(f"  [{position}] {hit.chunk.label()}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions over local documents and get answers with citations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--docs", nargs="+", required=True, help="Files or folders to index (.md, .txt, .pdf).")
    parser.add_argument("--question", required=True, help="The question to answer.")
    parser.add_argument("--dry-run", action="store_true", help="No API key, no network: lexical retrieval plus an extractive answer.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"Chunks to retrieve (default {DEFAULT_TOP_K}).")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help=f"Characters per chunk (default {DEFAULT_CHUNK_SIZE}).")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help=f"Overlapping characters between chunks (default {DEFAULT_CHUNK_OVERLAP}).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Chat model (default {DEFAULT_MODEL}).")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help=f"Embedding model (default {DEFAULT_EMBEDDING_MODEL}).")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL, for example a local or self-hosted endpoint.")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.chunk_size < 100:
        print("--chunk-size must be at least 100 characters.", file=sys.stderr)
        return 2
    if args.chunk_overlap >= args.chunk_size:
        print("--chunk-overlap must be smaller than --chunk-size.", file=sys.stderr)
        return 2

    chunks = load_chunks(args.docs, args.chunk_size, args.chunk_overlap)
    files = len({chunk.source for chunk in chunks})

    if args.dry_run:
        mode = "dry-run (lexical retrieval, extractive answer, no model call)"
        hits = retrieve_lexical(chunks, args.question, args.top_k)
        answer = answer_extractive(args.question, hits)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            print(
                "OPENAI_API_KEY is not set. Export it, or run with --dry-run to try the tool without a key.",
                file=sys.stderr,
            )
            return 2
        mode = f"langchain (embeddings={args.embedding_model}, model={args.model})"
        hits = retrieve_embeddings(chunks, args.question, args.top_k, args.embedding_model, args.base_url)
        answer = answer_with_llm(args.question, hits, args.model, args.base_url)

    if args.json:
        payload = {
            "question": args.question,
            "mode": mode,
            "indexed": {"files": files, "chunks": len(chunks)},
            "retrieved": [
                {
                    "citation": position,
                    "source": hit.chunk.source,
                    "page": hit.chunk.page,
                    "chunk": hit.chunk.index,
                    "score": hit.score,
                    "text": hit.chunk.text,
                }
                for position, hit in enumerate(hits, 1)
            ],
            "answer": answer,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_text(args.question, hits, answer, mode, files, len(chunks)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
