# ai-agent-workflows

Two n8n workflows and one Python CLI that show how I put LLM systems together:
retrieval-augmented answering over your own documents, and a tool-using agent
with conversation memory.

Both workflows are exported n8n files you can import as they are. The CLI is a
working script, and it has a `--dry-run` mode that runs with no API key, no
network and no extra packages, so you can try it in a minute.

## What's inside

| Path | What it is |
| --- | --- |
| `workflows/rag-pdf-qa.json` | n8n: Google Drive trigger, PDF text extraction, chunking, embeddings, in-memory vector store, chat agent that answers with sources |
| `workflows/agent-tools-memory.json` | n8n: webhook to AI agent with a calculator, a Wikipedia search tool and an HTTP API tool, plus conversation memory |
| `python/rag_cli.py` | LangChain CLI: load documents, chunk, embed, retrieve, answer with `[1]`-style citations |
| `examples/sample_docs/` | Two short documents so the CLI has something to read on the first run |

## Architecture

### RAG over PDFs: `workflows/rag-pdf-qa.json`

One workflow, two entry points. The top branch builds the index, the bottom
branch answers questions from it.

```mermaid
flowchart LR
  A[Google Drive<br/>new PDF] --> B[Download file]
  B --> C[Extract text]
  C --> D[Prepend source line]
  D --> E[Default Data Loader]
  S[Recursive<br/>text splitter] --> E
  E --> V[(In-memory<br/>vector store)]
  Em1[OpenAI<br/>embeddings] --> V
  Q[Chat trigger] --> Ag[RAG agent]
  M[OpenAI chat model] --> Ag
  V -.->|retrieve as tool| Ag
  Em2[OpenAI embeddings<br/>query] -.-> Ag
```

The agent has one tool, the vector store in `retrieve-as-tool` mode. Its system
message tells it to search first, answer only from the returned chunks, name the
`Source:` line the chunk carries, and say plainly when the knowledge base has no
answer.

### Tool-using agent with memory: `workflows/agent-tools-memory.json`

```mermaid
flowchart LR
  W[POST /webhook/agent-chat] --> Ag[AI Agent]
  M[OpenAI chat model] --> Ag
  Mem[Simple memory<br/>keyed by sessionId] --> Ag
  T1[Calculator] --> Ag
  T2[Wikipedia search] --> Ag
  T3[HTTP request API<br/>with fromAI query] --> Ag
  Ag --> R[Respond to webhook<br/>JSON answer]
  Ag -.->|optional| T[Telegram send message]
```

`POST /webhook/agent-chat` with `{"message": "...", "sessionId": "..."}`. The
memory node is keyed by `sessionId`, so a follow-up question can refer to the
previous turn. The HTTP tool fills its query from the model with `$fromAI()`,
which is the pattern for any API without a dedicated node. The Telegram node is
included but disabled until you add a credential and a chat id.

## Run the Python CLI

### No key needed

```bash
git clone https://github.com/latarq527-gif/ai-agent-workflows.git
cd ai-agent-workflows
python3 python/rag_cli.py --docs examples/sample_docs \
  --question "How are chunks scored in dry-run mode?" --dry-run
```

Output on the bundled sample documents:

```text
Question: How are chunks scored in dry-run mode?
Mode: dry-run (lexical retrieval, extractive answer, no model call)
Indexed: 2 file(s), 5 chunk(s)

Retrieved 4 chunk(s):
  [1] examples/sample_docs/rag-pipeline-notes.md (chunk 1)  score=0.167
      AI embedding model, stores the vectors in an in-memory vector store, and retrieves the chunks closest to the question. The `--dry-run` mode does something simpler: it scores every chunk with TF-IDF cosine similarity over words. A chunk g...
  [2] examples/sample_docs/rag-pipeline-notes.md (chunk 2)  score=0.136
      answer only from those passages, to cite the number it used, and to say plainly when the answer is not in the context. In `--dry-run` there is no model call. The answer is an extractive preview: the two sentences from the best chunk that...
  [3] examples/sample_docs/n8n-workflow-notes.md (chunk 0)  score=0.073
      # Notes on the n8n workflows Both workflow files in `workflows/` are exported n8n workflows. Import them through the n8n editor with Workflow menu, then Import from File. ## rag-pdf-qa.json This workflow has two entry points. Ingestion:...
  [4] examples/sample_docs/rag-pipeline-notes.md (chunk 0)  score=0.065
      # Notes on the RAG pipeline This folder holds two short documents so the CLI has something to read. They describe how the script and the n8n workflows in this repository work. ## Loading Every file is read once. Markdown and plain text f...

Answer:
AI embedding model, stores the vectors in an in-memory vector store, and retrieves the chunks closest to the question. The `--dry-run` mode does something simpler: it scores every chunk with TF-IDF cosine similarity over words.

Sources:
  [1] examples/sample_docs/rag-pipeline-notes.md (chunk 1)
  [2] examples/sample_docs/rag-pipeline-notes.md (chunk 2)
  [3] examples/sample_docs/n8n-workflow-notes.md (chunk 0)
  [4] examples/sample_docs/rag-pipeline-notes.md (chunk 0)
```

Dry-run mode scores chunks with TF-IDF cosine similarity over words and prints
an extractive preview of the best chunk. No model is called. It shows the
plumbing (loading, chunking, retrieval, citation formatting) and it is honest
about being lexical: it matches wording, not meaning.

### With a model

```bash
pip install -r python/requirements.txt
export OPENAI_API_KEY=sk-...
python3 python/rag_cli.py --docs ./papers --question "What does the paper say about reranking?"
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--docs` | required | Files or folders to index (`.md`, `.txt`, `.pdf`); folders are read recursively |
| `--question` | required | The question to answer |
| `--dry-run` | off | No key, no network, lexical retrieval, extractive answer |
| `--top-k` | `4` | Chunks to retrieve |
| `--chunk-size` | `900` | Characters per chunk |
| `--chunk-overlap` | `120` | Overlapping characters between chunks |
| `--model` | `gpt-4o-mini` | Chat model |
| `--embedding-model` | `text-embedding-3-small` | Embedding model |
| `--base-url` | none | OpenAI-compatible endpoint (local model, Groq, OpenRouter and so on) |
| `--json` | off | Print the result as JSON, including every retrieved chunk |

### How it works

1. **Load.** Markdown and text files are read as UTF-8. PDFs are read page by
   page with `pypdf`, and the page number travels with the text.
2. **Chunk.** Text is cut into overlapping chunks, breaking on a paragraph, then
   a line, then a sentence, then a word. The overlap keeps a sentence that falls
   on a border whole in at least one chunk.
3. **Embed.** In the default mode each chunk goes through an OpenAI embedding
   model into a LangChain `InMemoryVectorStore`.
4. **Retrieve.** The question is embedded the same way and the closest chunks
   come back, each with its source file, page and chunk number.
5. **Answer.** The chunks are numbered `[1]`, `[2]`, `[3]` and passed to the chat
   model. The system prompt requires a citation number on every claim and a
   plain "not in the context" when the answer is missing.

The script prints the retrieved chunks, the answer and the source list, so the
answer can be checked against what was actually retrieved.

## Import the n8n workflows

1. In n8n: **Workflow menu > Import from File** and pick a file from `workflows/`.
2. Add credentials on the nodes that need them:
   - `rag-pdf-qa.json`: Google Drive OAuth2, plus an OpenAI credential on the two
     embeddings nodes and the chat model node.
   - `agent-tools-memory.json`: an OpenAI credential on the chat model node.
3. In `rag-pdf-qa.json`, open **New PDF in Drive** and pick the Drive folder to
   watch. The field is empty on purpose, since a folder id from my account would
   not work in yours.
4. Upload a PDF with a text layer to that folder, wait for the run to finish,
   then open the chat panel and ask a question about the PDF.
5. For `agent-tools-memory.json`, activate the workflow and POST to
   `/webhook/agent-chat`. The response is `{"answer": "..."}`.

Node versions in the files match the node definitions in current n8n. If your
instance is older, n8n may show a node as an unknown version after import and
you re-add it from the node panel; the connections and parameters are the same.

## What this does not do

Saying this plainly, because a repo like this is easy to overstate:

- **The vector store is in memory.** It is empty after an n8n restart and it is
  not shared between workers. Production would swap the two vector store nodes
  for PGVector, Qdrant or Supabase and keep the rest.
- **No OCR.** A scanned PDF with no text layer extracts to nothing, and the
  workflow stores nothing for it. Run OCR first.
- **No page-level metadata in the n8n flow.** The default loader keeps the text,
  so the file name is prepended to each chunk instead. Citations in the n8n
  workflow point at the file name, not a page number. The Python CLI does keep
  page numbers, because it reads the PDF page by page.
- **No reranking and no evaluation.** There is no scoring of answer quality, no
  benchmark, and no claim about retrieval accuracy. The `--dry-run` mode is a
  lexical scorer, not an embedding model.
- **Costs are yours.** Both the workflows and the CLI call OpenAI models on your
  own key. Embedding a large folder costs money.
- **The agent can be wrong.** Tool calls and webhook responses are not verified
  beyond what the tools return. The system prompts ask for restraint; they do not
  enforce it.

## Repo layout

```text
ai-agent-workflows/
├── README.md
├── LICENSE
├── workflows/
│   ├── rag-pdf-qa.json
│   └── agent-tools-memory.json
├── python/
│   ├── rag_cli.py
│   └── requirements.txt
└── examples/
    └── sample_docs/
        ├── rag-pipeline-notes.md
        └── n8n-workflow-notes.md
```

## License

MIT. See `LICENSE`.

## Author

Alaa Tarek, AI automation developer. I work with n8n, Python, LangChain and RAG,
and I build agents that connect models to real systems through APIs.

- GitHub: [@latarq527-gif](https://github.com/latarq527-gif)
- Another tool of mine: [pdf-to-visuals](https://github.com/latarq527-gif/pdf-to-visuals),
  an open-source browser tool that turns a PDF, Word or PowerPoint file into
  summaries, mind maps and infographics.
