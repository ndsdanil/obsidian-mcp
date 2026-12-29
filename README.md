# Obsidian Hybrid Graph-RAG MCP Server

A lightweight, local-first **Model Context Protocol (MCP)** server written in Python that connects an Obsidian knowledge base to local LLMs (tested with **OpenCode** and **llama.cpp**).

Designed specifically around the constraints of local inference (limited context windows and GPU VRAM budgets), it combines semantic vector search with Obsidian's internal `[[wikilink]]` graph, supports structured Markdown authoring/refactoring, and offloads embedding generation to the CPU.

---

## Key Architectural Features

* **Progressive Disclosure Pattern (Two-Step Retrieval):** Instead of dumping thousands of tokens of raw notes into the LLM context on every query, `search_notes` returns compact metadata, section headings, outgoing links, and short snippets. The model then selectively calls `read_note` only on the most relevant files.
* **Hybrid Graph-RAG Traversal:** Pure vector search often misses related documents that use different terminology or act as structural index hubs. `get_linked_notes` parses Obsidian `[[wikilinks]]` to traverse both outgoing links and incoming backlinks.
* **Rich Markdown Authoring & Write-Through Indexing:** `create_note` and `update_note` enable local models to turn raw thoughts into structured notes or refactor existing ones using rich Obsidian syntax (headings with visual anchors, `==highlights==`, `[[wikilinks]]`, and styled Callout boxes like `> [!abstract]`), automatically triggering incremental LanceDB synchronization on every write.
* **Zero-VRAM CPU Embeddings:** Uses `intfloat/multilingual-e5-small` (~450 MB) running strictly on CPU via `sentence-transformers`. This leaves **100% of GPU VRAM** available for the main LLM running on `llama-server`.
* **Structure-Aware Chunking:** Splits Markdown documents hierarchically by headers (`#`, `##`, `###`) before applying character-limit fallbacks, preserving document context in every chunk.
* **Lazy Incremental Synchronization:** Automatically compares file modification timestamps (`mtime`) on server startup and only re-embeds new, modified, or deleted notes.

---

## Architecture Overview

```text
[Obsidian Vault (.md)]
        │  ▲
        │  │ (create_note / update_note + path safety check)
        ▼  │ (Lazy mtime sync & header-based chunking)
[CPU Embedder: multilingual-e5-small] ──► [LanceDB (Local Vector Store)]
                                                    ▲
                                                    │ (1. search_notes -> snippets)
                                                    │ (2. read_note -> full markdown)
                                                    │ (3. get_linked_notes -> graph neighbors)
[User] ──► [OpenCode + Local LLM (llama.cpp)] ◄─────┘
```

---

## Project Structure

```text
obsidian-mcp/
├── config.py          # Vault paths, embedding model, and chunking thresholds
├── indexer.py         # Markdown parser, [[wikilink]] extractor, and LanceDB incremental sync
├── server.py          # FastMCP server exposing read/write & graph tools over stdio
├── eval.py            # Retrieval evaluation benchmark (Hit Rate@K, MRR, Latency)
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

---

## Setup & Installation

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com
cd obsidian-mcp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure the Vault Path

Open `config.py` and set `VAULT_PATH` to your local Obsidian directory:

```python
VAULT_PATH = Path(r"C:\Path\To\Your\Obsidian\Vault")
```

### 3. Connect to OpenCode (`opencode.jsonc`)

Add the server to your OpenCode configuration file using the Python executable inside your `.venv`:

```jsonc
{
  "\$schema": "https://opencode.ai",
  "mcp": {
    "timeout": {
      "startup": 30000,
      "execution": 15000
    },
    "servers": {
      "obsidian-rag": {
        "type": "local",
        "protocol": "2026-07-28",
        "pool": true,
        "command": [
          "C:\\AI\\obsidian-mcp\\.venv\\Scripts\\python.exe",
          "C:\\AI\\obsidian-mcp\\server.py"
        ],
        "cwd": "C:\\AI\\obsidian-mcp",
        "environment": {
          "PYTHONUTF8": "1"
        },
        "disabled": false
      }
    }
  }
}
```

### 4. Add the discription to AGENTS.md in the OpenCode directory

To ensure local models follow the **Progressive Disclosure** workflow and use MCP write tools instead of built-in file editors, add the following section to your OpenCode `AGENTS.md` file (e.g., `~/.config/opencode/AGENTS.md` or your project root):

````
## Obsidian Knowledge Base (obsidian-rag MCP)

You have access to the user's personal Obsidian vault containing project notes, technical documentation, and ideas via the `obsidian-rag` MCP tools.

### When to use Obsidian tools

* **Retrieval:** Always search the Obsidian vault first when the user asks about their personal projects, past notes, hardware/server setups, architecture decisions, or ideas. Do not guess details if they might be documented in Obsidian.
* **Authoring & Editing:** Whenever the user asks to save thoughts, create a note, edit, structure, or format anything in Obsidian, **NEVER use built-in file tools (`write`, `edit`, `bash`)** for `.md` files in the vault. **ALWAYS use the `obsidian-rag` MCP tools (`create_note` / `update_note`)** so that LanceDB automatically re-indexes the changes and Obsidian formatting standards are enforced.

### Mandatory Retrieval Workflow (Progressive Disclosure)

To preserve context window tokens and maintain high accuracy, follow this exact sequence:
1. **Discover (`search_notes`)**: Start with `search_notes(query=...)` to locate relevant notes and inspect their titles, headings, and short snippets.
2. **Deep Read (`read_note`)**: Select only the 1–3 most relevant notes from the search results and call `read_note(note_path=...)` to read their full content before answering.
3. **Traverse Graph (`get_linked_notes`)**: If a relevant note contains important `[[wikilinks]]` to related concepts or configurations, call `get_linked_notes(note_path=...)` to pull connected context that vector search may have missed.
4. **Live Sync (`reindex_vault`)**: If the user mentions they just created, edited, or deleted a note manually in Obsidian during the current session, call `reindex_vault()` before searching.

### Authoring & Rich Formatting Workflow (`create_note` / `update_note`)

1. **Creating Notes (`create_note`)**: When turning raw user thoughts into a new note, structure the text logically and save it via `create_note(note_path=..., content=...)`.
2. **Updating Notes (`update_note`)**: Before restructuring or reformatting an existing note with `update_note(..., mode="replace")`, **always call `read_note` first** so no original facts, links, or code are lost. Use `mode="append"` only when adding a new section to the bottom.
3. **Rich Obsidian Styling Standard**: Every note created or refactored must be visually scannable and pleasant to read:
   * **Headings + Emojis:** Use a clear hierarchy (`#`, `##`, `###`) with tasteful, thematic emojis as visual anchors (e.g., `# 🧠 Core Architecture`, `## ⚙️ Configuration`).
   * **Text Emphasis:** Highlight key terms with **bold**, *italics*, and `==colored background highlights==`.
   * **Callout Boxes:** Wrap key takeaways, theses, tips, and warnings in Obsidian Callouts with matching emojis:
     > [!abstract] 💡 Key Takeaway
     > Summary or thesis on a styled background...
     *(Also use `[!tip]`, `[!info]`, `[!warning]`, `[!example]`, `[!quote]` where appropriate).*
   * **Lists & Code:** Use relevant emojis sparingly on key bullet points for scannability (without cluttering body paragraphs), always specify the language in fenced code blocks (` ```python `), and link related concepts via `[[Note Title]]`.

### Citation Rules

* When answering based on Obsidian notes, explicitly mention the note title(s) (e.g., `[[Note Title]]`) where the information was found.
````
---

## Available MCP Tools

| Tool | Description |
| :--- | :--- |
| `search_notes(query, limit)` | Performs cosine similarity search in LanceDB and returns lightweight snippets, similarity scores, and outgoing links. |
| `read_note(note_path)` | Fetches the full Markdown content of a specific note along with its outgoing `[[wikilinks]]`. |
| `get_linked_notes(note_path, max_neighbors)` | Traverses 1-hop graph neighbors (outgoing links and incoming backlinks) to gather connected context. |
| `create_note(note_path, content, overwrite)` | Creates a new richly formatted Obsidian note (with path validation) and immediately updates the LanceDB index. |
| `update_note(note_path, content, mode)` | Replaces or appends formatted content to an existing note and triggers incremental re-indexing. |
| `reindex_vault(force_full)` | Synchronizes changed files on disk with LanceDB (or rebuilds the entire index if `force_full=True`). |

---

## Retrieval Evaluation (`eval.py`)

The repository includes an automated Information Retrieval benchmark (`eval.py`) measuring **Hit Rate@1**, **Hit Rate@3**, **MRR@3**, and end-to-end **CPU query latency**.

### Running the Benchmark

```powershell
python eval.py --generate-sample   # Generate starter eval_dataset.json from indexed notes
python eval.py                     # Run evaluation and print benchmark metrics
```

### Benchmark Results (Multilingual Russian/English Vault)

Evaluated on CPU (`intfloat/multilingual-e5-small`) with LanceDB local vector storage:

* **Hit Rate@3 (Recall@3):** `75.0%` (`100%` on content-rich notes; the only misses occurred on sparse root/index notes containing bare `[[wikilinks]]` without descriptive text, adding a brief summary paragraph to hub pages avoids this)
* **MRR@3:** `0.500`
* **Average Query Latency:** `20.9 ms` (end-to-end CPU embedding + LanceDB cosine search, `0 MB` GPU VRAM used)
