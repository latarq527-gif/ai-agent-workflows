# Notes on the n8n workflows

Both workflow files in `workflows/` are exported n8n workflows. Import them
through the n8n editor with Workflow menu, then Import from File.

## rag-pdf-qa.json

This workflow has two entry points.

Ingestion: a Google Drive trigger watches one folder. When a new PDF appears,
the workflow downloads it, extracts the text, adds a source line to the top of
the text, splits it into chunks, embeds the chunks, and writes them into an
in-memory vector store.

Answering: a chat trigger receives a question and passes it to an AI agent. The
agent has one tool, the same in-memory vector store in retrieve-as-tool mode.
The system message tells the agent to answer from the retrieved chunks only and
to name the source line it used. If the store is empty, the agent says so
instead of inventing an answer.

## agent-tools-memory.json

This workflow is a small tool-using agent behind a webhook. A POST request with
a message and a session id reaches the AI agent, which can call three tools:
a calculator, a Wikipedia search, and an HTTP request to a public API. A simple
memory node keeps the last few turns of the conversation, keyed by the session
id from the request, so a follow-up question can refer to the previous one.
The answer goes back to the caller as JSON. An optional Telegram node is
disabled until a Telegram credential is added.

## Limits

The in-memory vector store lives inside the n8n instance. It is empty after a
restart, and it is not shared between workers. A real deployment would swap it
for a persistent store such as PGVector or Qdrant by replacing two nodes.
