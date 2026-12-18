# Notes on the RAG pipeline

This folder holds two short documents so the CLI has something to read.
They describe how the script and the n8n workflows in this repository work.

## Loading

Every file is read once. Markdown and plain text files are read as UTF-8 text.
PDF files are read page by page with pypdf, and the page number is kept with
the text so an answer can point at the page it came from.

## Chunking

Text is cut into chunks of about 900 characters with an overlap of 120
characters. The splitter tries a paragraph break first, then a line break,
then a sentence break, then a space. The overlap means a sentence that falls on
a chunk border still appears whole in one of the two chunks.

## Retrieval

The default mode embeds every chunk with an OpenAI embedding model, stores the
vectors in an in-memory vector store, and retrieves the chunks closest to the
question.

The `--dry-run` mode does something simpler: it scores every chunk with TF-IDF
cosine similarity over words. A chunk gets a higher score when it shares rare
words with the question. It is a lexical scorer, so it matches wording rather
than meaning. It exists so the tool can be tried with no key, no network and no
extra packages.

## Answering

The retrieved chunks are numbered [1], [2], [3] and handed to the chat model
together with the question. The system prompt tells the model to answer only
from those passages, to cite the number it used, and to say plainly when the
answer is not in the context.

In `--dry-run` there is no model call. The answer is an extractive preview: the
two sentences from the best chunk that share the most words with the question.
It shows what retrieval found, not what a model would write.

## What the tool does not do

It does not run OCR, so a scanned PDF without a text layer comes out empty. It
does not rerank results, and it does not evaluate answer quality. It keeps the
vector store in memory, so every run rebuilds the index from the files.
