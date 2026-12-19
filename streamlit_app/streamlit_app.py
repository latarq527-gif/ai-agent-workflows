"""Ask questions over your own documents and get answers with citations.

A small web front end for the same pipeline as `python/rag_cli.py`:

    load documents -> split into chunks -> retrieve -> answer with [1] [2]

Two ways to run it:

* **Dry run (no key)** - lexical TF-IDF retrieval plus an extractive answer.
  No model is called and nothing is sent to a provider. This is the default
  until a key is entered.
* **Model answer** - the retrieved passages are sent to the fixed endpoint of
  the provider the visitor picks (Gemini, Groq or OpenRouter) and the model
  writes the answer using only those passages, citing them as [1], [2], ...

Where the data goes: this app runs on Streamlit Community Cloud, so an uploaded
document and a typed API key are processed on the app's server, not in the
browser. The key is held in server memory for that session only, is never
written to disk and never logged, and is sent only to the selected provider
together with the question and the retrieved passages. In dry-run mode nothing
is sent to a provider, but the document is still processed on the server.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import requests
import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - requirements.txt installs pypdf
    PdfReader = None

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
TEXT_SUFFIXES = {"md", "markdown", "txt", "text", "rst"}
PDF_SUFFIXES = {"pdf"}

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4
MAX_CHUNKS = 3000
MAX_FILE_MB = 25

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
    "4. Keep the answer short. Quote a short phrase from the passage when the wording matters.\n"
    "5. Answer in the language the question is written in."
)

# OpenAI-compatible endpoints. `models` is a fallback order: if the first model
# name is retired, the next one is tried.
PROVIDERS = {
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"],
        "key_hint": "AI Studio key (aistudio.google.com/apikey), starts with AIza",
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "key_hint": "Groq key from console.groq.com/keys, starts with gsk_",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct:free",
            "openai/gpt-4o-mini",
        ],
        "key_hint": "OpenRouter key from openrouter.ai/keys, starts with sk-or-",
    },
}

SAMPLE_DOC = """# RAG pipeline notes

Retrieval-augmented generation answers a question in two steps. First the
documents are split into chunks and the chunks most similar to the question are
retrieved. Then a language model writes the answer using only those chunks, and
it cites them as [1], [2] so the reader can check the source.

## Chunking

Chunks are about 900 characters with 120 characters of overlap. The splitter
tries a paragraph break first, then a line break, then a sentence end, then a
space, so a chunk rarely ends in the middle of a word. Overlap keeps a sentence
that straddles a boundary readable in both chunks.

## Retrieval

The default retriever scores chunks with TF-IDF cosine similarity. TF-IDF needs
no model and no network, which is why the dry-run mode can work offline. Dense
embedding retrieval is better for paraphrased questions; TF-IDF is better for
exact names, numbers and product codes.

## Answering

The answer must come from the retrieved context only. If the context does not
contain the answer, the model says so instead of guessing. Every claim carries
the number of the passage it came from.
"""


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
    score: float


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


def read_pdf(data: bytes) -> list[tuple[int, str]]:
    if PdfReader is None:
        raise RuntimeError("PDF support needs pypdf. Install the requirements again.")
    reader = PdfReader(io.BytesIO(data))
    pages: list[tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            pages.append((number, page.extract_text() or ""))
        except Exception:  # a damaged page should not kill the whole upload
            pages.append((number, ""))
    return pages


def read_document(name: str, data: bytes) -> list[tuple[int | None, str]]:
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix in PDF_SUFFIXES:
        return read_pdf(data)
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return [(None, data.decode(encoding))]
        except UnicodeDecodeError:
            continue
    return [(None, data.decode("utf-8", errors="replace"))]


def build_chunks(files: tuple[tuple[str, bytes], ...], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Parse and chunk uploaded files. Never cached across sessions: see cached_chunks."""
    chunks: list[Chunk] = []
    for name, data in files:
        for page, text in read_document(name, data):
            for index, piece in enumerate(split_text(text, chunk_size, chunk_overlap)):
                chunks.append(Chunk(source=name, page=page, index=index, text=piece))
                if len(chunks) >= MAX_CHUNKS:
                    return chunks
    return chunks


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def retrieve(chunks: Sequence[Chunk], question: str, top_k: int) -> list[Hit]:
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

    scored = [
        Hit(chunk=chunk, score=sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items()))
        for chunk, vector in zip(chunks, vectors)
    ]
    scored.sort(key=lambda hit: hit.score, reverse=True)
    matching = [hit for hit in scored if hit.score > 0.0][:top_k]
    return matching or scored[:top_k]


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
    picked = [_plain(sentences[i]) for i in sorted(order[:2])]
    return " ".join(p for p in picked if p)[:600]


def _plain(text: str) -> str:
    """Drop markdown heading, quote and bullet markers so an excerpt reads as prose."""
    return text.lstrip("#>-* ").strip()


def build_context(hits: Sequence[Hit]) -> str:
    return "\n\n".join(f"[{position}] {hit.chunk.label()}\n{hit.chunk.text}" for position, hit in enumerate(hits, 1))


def call_model(question: str, hits: Sequence[Hit], base_url: str, api_key: str, model: str) -> tuple[str, str]:
    """Ask an OpenAI-compatible chat endpoint. Returns (answer, model actually used)."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload_base = {
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}",
            },
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_error = ""
    for candidate in dict.fromkeys([model] + [m for m in _provider_models(model)]):
        payload = dict(payload_base, model=candidate)
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=90)
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not reach {base_url}: {exc}") from exc

        if response.status_code == 200:
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (KeyError, IndexError, ValueError):
                raise RuntimeError("The provider answered in an unexpected shape. Check the base URL and model.")
            return (content or "").strip(), candidate

        last_error = _read_error(response)
        if response.status_code not in (400, 404, 422):
            break

    raise RuntimeError(last_error or "The provider rejected the request.")


def _provider_models(model: str) -> list[str]:
    for provider in PROVIDERS.values():
        if model in provider["models"]:
            return provider["models"]
    return []


def _read_error(response: requests.Response) -> str:
    try:
        body = response.json()
        message = body.get("error", {})
        if isinstance(message, dict):
            message = message.get("message") or message
        message = message or body
    except ValueError:
        message = response.text[:400]
    return f"Provider error {response.status_code}: {message}"


def shorten(text: str, limit: int = 260) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3].rstrip() + "..."


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Ask your documents", page_icon="📚", layout="wide")

st.title("📚 Ask your documents")
st.markdown(
    "Upload a PDF, Markdown or text file, ask a question, and get an answer with citations "
    "`[1]` `[2]` pointing at the passages it came from. Same pipeline as "
    "[`python/rag_cli.py`](https://github.com/latarq527-gif/ai-agent-workflows/blob/main/python/rag_cli.py): "
    "chunk → retrieve → answer."
)
st.caption(
    "واجهة عربية كذلك: ارفع ملف PDF أو نص، اكتب سؤالك، وهتلاقي الإجابة مع المصادر [1] [2]."
)

with st.expander("Privacy · الخصوصية (read this before uploading)"):
    st.markdown(
        "**English.** This app runs on Streamlit Community Cloud, so the document you upload and the API "
        "key you type are processed on the app's server, not in your browser. Your document, the passages "
        "extracted from it and the key all stay in server memory for your session only: nothing is written "
        "to disk, nothing is logged, and nothing is kept in a shared cache that outlives the session. The "
        "key is sent only to the provider you select, together with your question and the retrieved "
        "passages. With no key the app runs in dry-run mode: no model is called and nothing is sent to any "
        "provider, but your file is still processed on the server. Do not upload anything you would not "
        "process on someone else's server."
    )
    st.markdown(
        "**بالعربي.** التطبيق شغال على سيرفرات Streamlit Community Cloud، يعني الملف اللي بترفعه والمفتاح "
        "اللي بتكتبه بيتعالجوا على سيرفر التطبيق، مش في المتصفح بتاعك. الملف بتاعك والمقاطع اللي بتتسحب منه "
        "والمفتاح كلهم بيتحفظوا في ذاكرة السيرفر للجلسة بتاعتك بس: مفيش أي حاجة بتتكتب على القرص، ومفيش أي "
        "حاجة بتتسجل في اللوجز، ومفيش أي حاجة بتتحفظ في كاش مشترك بيفضل بعد ما الجلسة تخلص. والمفتاح بيتبعت "
        "للمزوّد اللي تختاره هو بس، مع سؤالك والمقاطع اللي اتسحبت. لو مفيش مفتاح، التطبيق بيشتغل في وضع "
        "dry-run: مفيش أي نداء موديل ومفيش أي حاجة بتتبعت لأي مزوّد، بس الملف لسه بيتعالج على السيرفر. "
        "مترفعش أي حاجة مش مرتاح إنها تتعالج على سيرفر حد تاني."
    )

with st.sidebar:
    st.header("Model")
    provider_name = st.selectbox("Provider", list(PROVIDERS), index=0)
    provider = PROVIDERS[provider_name]
    api_key = st.text_input(
        "API key",
        type="password",
        help=provider["key_hint"],
        placeholder="Leave empty to try the dry run",
    )
    base_url = provider["base_url"]
    st.text_input("Endpoint (fixed per provider)", value=base_url, disabled=True)
    st.caption("Your key and the retrieved passages go to this address only.")
    model = st.text_input("Model", value=provider["models"][0])

    st.divider()
    st.header("Retrieval")
    top_k = st.slider("Passages to retrieve", 1, 8, DEFAULT_TOP_K)
    chunk_size = st.slider("Chunk size (characters)", 400, 2000, DEFAULT_CHUNK_SIZE, step=100)

    st.divider()
    st.caption(
        "**Where your data goes.** This app runs on Streamlit Community Cloud, so a document you upload "
        "and a key you type are processed on the app's server, not in your browser. The document, the "
        "passages extracted from it and the key stay in server memory for this session only: never written "
        "to disk, never logged, and never kept in a cache that outlives the session. The key is sent only "
        "to the provider you pick above, together with your question and the retrieved passages. In dry-run "
        "mode no model is called and nothing goes to a provider, but your document is still processed on "
        "the server. Please do not upload anything you would not process on someone else's server."
    )

dry_run = not api_key.strip()

st.subheader("1. Choose a document")
st.caption("The built-in sample is selected by default, so you can try the app without uploading anything.")

use_sample = st.checkbox("Use the built-in sample document (no upload)", value=True)

files = st.file_uploader(
    "Or upload your own documents (optional)",
    type=sorted(TEXT_SUFFIXES | PDF_SUFFIXES),
    accept_multiple_files=True,
    help="PDF, MD, TXT or RST. Uploading sends the file to the app's server.",
)
st.caption("PDF, Markdown, or plain text · your own files replace the sample")

documents: list[tuple[str, bytes]] = []
for upload in files or []:
    data = upload.getvalue()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        st.error(f"{upload.name} is larger than {MAX_FILE_MB} MB. Split it and upload the parts.")
        continue
    documents.append((upload.name, data))

if not documents and use_sample:
    documents.append(("sample-rag-notes.md", SAMPLE_DOC.encode("utf-8")))

def cached_chunks(documents: list[tuple[str, bytes]], chunk_size: int) -> list[Chunk]:
    """Reuse the chunk list across reruns of THIS session only.

    The result lives in st.session_state, which Streamlit destroys when the
    browser session ends. It is never written to st.cache_data or any other
    process-wide store, so one visitor's document text cannot survive into
    another visitor's session or outlive its own.
    """
    digest = hashlib.sha256()
    for name, data in documents:
        digest.update(name.encode("utf-8", "replace"))
        digest.update(hashlib.sha256(data).digest())
    digest.update(f"|{chunk_size}|{DEFAULT_CHUNK_OVERLAP}".encode())
    key = digest.hexdigest()

    store = st.session_state.get("chunk_store")
    if not isinstance(store, dict) or store.get("key") != key:
        store = {"key": key, "chunks": build_chunks(tuple(documents), chunk_size, DEFAULT_CHUNK_OVERLAP)}
        st.session_state["chunk_store"] = store
    return store["chunks"]


if documents:
    chunks = cached_chunks(documents, chunk_size)
else:
    chunks = []

if documents:
    pages = len({(c.source, c.page) for c in chunks})
    st.caption(
        f"Indexed **{len(documents)} file(s)**, {pages} page(s), **{len(chunks)} chunk(s)**. "
        + ("Dry run: lexical retrieval, no key, no network." if dry_run else f"Answers from **{model}**.")
    )
else:
    st.info("Tick the sample document above, or upload a file, to start.")

st.subheader("2. Ask a question")
question = st.text_input("Your question", placeholder="How does retrieval work?")

ask = st.button("Ask", type="primary", disabled=not (documents and question.strip()))

if ask:
    hits = retrieve(chunks, question, top_k)
    if dry_run:
        st.info(
            "**Dry run.** No API key was entered, so the answer below is an extractive preview built from "
            "the best matching passage. Retrieval and citations are real; no model wrote the text."
        )
        answer = answer_extractive(question, hits)
        used_model = None
    else:
        with st.spinner(f"Asking {model}..."):
            try:
                answer, used_model = call_model(question, hits, base_url, api_key.strip(), model)
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()

    st.subheader("Answer")
    st.markdown(answer)

    if not hits:
        st.warning("No passages matched. Try a different question or a smaller chunk size.")
    else:
        st.subheader("Sources")
        for position, hit in enumerate(hits, 1):
            with st.expander(f"[{position}] {hit.chunk.label()} · score {hit.score:.3f}"):
                st.write(hit.chunk.text)
        st.caption(
            "Retrieval: TF-IDF cosine over chunks. "
            + ("Answer: extractive dry run." if dry_run else f"Answer: {used_model}.")
        )

st.divider()
st.caption(
    "Open source, MIT licensed. Documents are processed in memory on the app's server for this session only; "
    "this app writes nothing to disk and keeps no document cache across sessions. Scanned PDFs need OCR before "
    "this can read them, and Arabic PDFs may extract imperfectly depending on the file."
)
