"""
Obsidian Hybrid Graph-RAG MCP Server (MCP Python SDK v2).
Exposes structured, token-efficient read/write tools to local LLMs via Model Context Protocol (stdio).

Design Patterns Implemented:
1. Progressive Disclosure: `search_notes` returns lightweight snippets/metadata first,
   allowing the LLM to selectively call `read_note` on relevant files without blowing up context.
2. Graph-RAG Traversal: `get_linked_notes` resolves Obsidian [[wikilinks]] to uncover
   explicitly connected notes that pure vector similarity might miss.
3. Structured Knowledge Authoring & Formatting: `create_note` and `update_note` enable local LLMs
   to structure raw thoughts or refactor existing notes using rich Obsidian Markdown (callouts,
   highlights, headings, code blocks, and [[wikilinks]]) with path-safety validation.
4. Lazy Sync + Write-Through Reindexing: Automatically syncs changed files on server startup,
   exposes `reindex_vault` for manual refreshes, and triggers incremental LanceDB updates
   immediately after any note is created or modified.
"""

from pathlib import Path
from typing import List, Set

from mcp.server.mcpserver import MCPServer

import config
import indexer

# Initialize the MCPServer instance (MCP SDK v2)
mcp = MCPServer(
    "Obsidian-Graph-RAG",
    instructions=(
        "Tool for searching, reading, and richly formatting notes in Obsidian.\n"
        "When creating (`create_note`) or improving (`update_note`) notes, always use rich Obsidian Markdown syntax:\n"
        "1. Clear heading hierarchy (`#`, `##`, `###`) enhanced with tasteful, thematic emojis (e.g., `## 🚀 Architecture`, `### ⚙️ Setup`) for visual scannability.\n"
        "2. Emphasize key ideas using **bold text**, *italics*, and ==highlighted text with a colored background==.\n"
        "3. Use colored background blocks (Obsidian Callouts) with thematic emojis for key takeaways, summaries, and notes:\n"
        "   > [!abstract] 💡 Key Takeaway\n"
        "   > Thesis text on a styled background...\n"
        "   (Also available: `[!tip]`, `[!info]`, `[!warning]`, `[!example]`, `[!quote]`).\n"
        "4. Use relevant emojis sparingly as visual anchors in bullet lists or status labels, without cluttering body paragraphs.\n"
        "5. Always specify the programming language for code blocks (```python ... ```).\n"
        "6. Link related concepts to other notes using `[[Note Title]]`.\n"
        "7. Before completely overwriting an existing note (`mode='replace'`), always read it first using `read_note`."
    ),
    version="1.0.0",
)

def _resolve_note_path(identifier: str) -> Path | None:
    """
    Helper to locate a Markdown file in the vault either by relative path
    (e.g., 'projects/ml.md') or by note title (e.g., 'ml' or '[[ml]]').
    """
    clean_id = identifier.strip().strip("[]").replace("\\", "/")
    if not clean_id.endswith(".md"):
        clean_id_md = f"{clean_id}.md"
    else:
        clean_id_md = clean_id

    # 1. Direct relative path match
    direct_path = config.VAULT_PATH / clean_id_md
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    # 2. Fallback: search by filename across subdirectories (Obsidian-style resolution)
    target_filename = Path(clean_id_md).name.lower()
    for path in config.VAULT_PATH.rglob("*.md"):
        if path.name.lower() == target_filename:
            return path

    return None

@mcp.tool()
def search_notes(query: str, limit: int = 8) -> str:
    """
    Step 1 of Progressive Disclosure: Semantic vector search across the Obsidian vault.
    Returns a compact list of matching notes, headings, outgoing [[links]], and short snippets.
    Use `read_note` afterwards to inspect the full content of the most promising notes.

    Args:
        query: Natural language search query describing the topic or question.
        limit: Number of top matching chunks to return (default: 8, max: 15).
    """
    limit = max(1, min(limit, 15))
    table = indexer.get_db_table()

    if table.count_rows() == 0:
        return "The Obsidian index is currently empty. Try running `reindex_vault` first."

    # E5 models require the 'query: ' prefix for search queries
    embedder = indexer.get_embedder()
    query_vector = embedder.encode(f"query: {query}", normalize_embeddings=True).tolist()

    # Perform cosine similarity search in LanceDB
    results = table.search(query_vector).limit(limit).to_pandas()

    if results.empty:
        return f"No relevant notes found for query: '{query}'."

    formatted_hits: List[str] = []
    for idx, row in results.iterrows():
        # Create a short preview snippet to save LLM context tokens
        raw_text = row["text"].split("\n", 1)[-1]  # Strip the synthetic 'Note: ...' header
        snippet = (raw_text[:220] + "...") if len(raw_text) > 220 else raw_text
        snippet = snippet.replace("\n", " ")

        links_str = ", ".join(f"[[{l}]]" for l in row["links"]) if len(row["links"]) > 0 else "None"
        score = round(1.0 - float(row["_distance"]), 3)

        formatted_hits.append(
            f"{idx + 1}. **{row['note_title']}** (`{row['rel_path']}`)\n"
            f"   - Section: {row['heading']} (Similarity: {score})\n"
            f"   - Outgoing Links: {links_str}\n"
            f"   - Snippet: {snippet}"
        )

    return (
        f"Found {len(formatted_hits)} matching sections. "
        f"Call `read_note(note_path)` to read full notes, or `get_linked_notes` to explore connections:\n\n"
        + "\n\n".join(formatted_hits)
    )

@mcp.tool()
def read_note(note_path: str) -> str:
    """
    Step 2 of Progressive Disclosure: Reads the full Markdown content of a specific Obsidian note.
    Also lists its outgoing [[wikilinks]] so you can traverse the knowledge graph.

    Args:
        note_path: Relative path (e.g., 'folder/note.md') or note title (e.g., 'note').
    """
    resolved = _resolve_note_path(note_path)
    if not resolved:
        return f"Error: Note '{note_path}' was not found in the vault."

    try:
        content = resolved.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading note '{note_path}': {str(e)}"

    rel_path = str(resolved.relative_to(config.VAULT_PATH)).replace("\\", "/")
    links = indexer.extract_wikilinks(content)
    links_info = ", ".join(f"[[{l}]]" for l in links) if links else "None"

    return (
        f"=== NOTE: {resolved.stem} ({rel_path}) ===\n"
        f"Outgoing Graph Links: {links_info}\n"
        f"----------------------------------------\n"
        f"{content}"
    )

@mcp.tool()
def get_linked_notes(note_path: str, max_neighbors: int = 5) -> str:
    """
    Graph-RAG Traversal Tool: Finds all notes connected to the given note via [[wikilinks]]
    (both outgoing links from this note and incoming backlinks from other notes)
    and returns summaries of their contents.

    Args:
        note_path: Relative path or title of the central note.
        max_neighbors: Maximum number of connected notes to read (default: 5).
    """
    resolved = _resolve_note_path(note_path)
    if not resolved:
        return f"Error: Central note '{note_path}' not found."

    center_title = resolved.stem
    center_content = resolved.read_text(encoding="utf-8")
    outgoing = set(indexer.extract_wikilinks(center_content))

    # Find incoming backlinks by scanning indexed metadata in LanceDB
    incoming: Set[str] = set()
    table = indexer.get_db_table()
    if table.count_rows() > 0:
        df = table.to_pandas()[["note_title", "links"]].drop_duplicates(subset=["note_title"])
        for _, row in df.iterrows():
            if any(link.lower() == center_title.lower() for link in row["links"]):
                if row["note_title"].lower() != center_title.lower():
                    incoming.add(row["note_title"])

    all_neighbors = list(outgoing.union(incoming))[:max_neighbors]
    if not all_neighbors:
        return f"Note '{center_title}' has no outgoing or incoming [[wikilinks]]."

    summaries: List[str] = []
    for neighbor in all_neighbors:
        neighbor_path = _resolve_note_path(neighbor)
        relation = []
        if neighbor in outgoing:
            relation.append("outgoing ->")
        if neighbor in incoming:
            relation.append("<- backlink")
        rel_label = " & ".join(relation)

        if neighbor_path and neighbor_path.exists():
            text = neighbor_path.read_text(encoding="utf-8")
            # Return first 600 chars of each neighbor to keep context compact
            preview = (text[:600] + "\n...[truncated]") if len(text) > 600 else text
            summaries.append(f"### [[{neighbor}]] ({rel_label})\n{preview}")
        else:
            summaries.append(f"### [[{neighbor}]] ({rel_label})\n*(Uncreated / Dangling note)*")

    return (
        f"Graph neighborhood for **{center_title}** "
        f"(Outgoing: {len(outgoing)}, Backlinks: {len(incoming)}):\n\n"
        + "\n\n---\n\n".join(summaries)
    )

@mcp.tool()
def reindex_vault(force_full: bool = False) -> str:
    """
    Synchronizes the LanceDB vector index with the Obsidian vault on disk.
    Call this tool if the user mentions they just created or edited notes in Obsidian.

    Args:
        force_full: If True, wipes the existing index and re-embeds every note from scratch.
    """
    return indexer.sync_vault(force=force_full)

def _is_safe_path(target_path: Path) -> bool:
    """Ensures the path is strictly inside the vault and does not touch ignored/hidden directories."""
    try:
        rel = target_path.resolve().relative_to(config.VAULT_PATH.resolve())
        return not any(part in config.IGNORED_DIRS or part.startswith(".") for part in rel.parts)
    except ValueError:
        return False


@mcp.tool()
def create_note(note_path: str, content: str, overwrite: bool = False) -> str:
    """
    Creates a new note in Obsidian with rich Markdown formatting.
    Automatically creates missing subdirectories and updates the LanceDB index.

    Args:
        note_path: Relative path to the note (e.g., 'ML/New_Architecture.md' or 'New_Architecture').
        content: Full note text formatted in Obsidian Markdown (headings, callouts, [[wikilinks]]).
        overwrite: If True, overwrites the file if it already exists (default: False for safety).
    """
    clean_path = note_path.strip().replace("\\", "/")
    if not clean_path.endswith(".md"):
        clean_path += ".md"

    target = config.VAULT_PATH / clean_path
    if not _is_safe_path(target):
        return f"Error: Invalid or restricted system path '{note_path}'."

    if target.exists() and not overwrite:
        return (
            f"Error: Note '{clean_path}' already exists. "
            f"Use `read_note` to inspect it or `update_note` to modify it."
        )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        sync_status = indexer.sync_vault(force=False)
        return f"Note created successfully: `{clean_path}`.\n{sync_status}"
    except Exception as e:
        return f"Error creating note: {str(e)}"


@mcp.tool()
def update_note(note_path: str, content: str, mode: str = "replace") -> str:
    """
    Updates an existing Obsidian note (replaces the entire content or appends text to the end).
    When using mode='replace', always call `read_note` first to avoid losing existing information.

    Args:
        note_path: Relative path or title of the existing note (e.g., 'folder/note.md' or 'note').
        content: Formatted text in Obsidian Markdown.
        mode: 'replace' (overwrite the entire note) or 'append' (add content to the end of the note).
    """
    resolved = _resolve_note_path(note_path)
    if not resolved:
        return f"Error: Note '{note_path}' not found. Use `create_note` to create a new one."

    if not _is_safe_path(resolved):
        return f"Error: Invalid or restricted path '{note_path}'."

    if mode not in ("replace", "append"):
        return "Error: `mode` parameter must be either 'replace' or 'append'."

    try:
        if mode == "append":
            existing = resolved.read_text(encoding="utf-8")
            separator = "\n\n" if existing and not existing.endswith("\n\n") else ""
            new_content = f"{existing}{separator}{content}"
        else:
            new_content = content

        resolved.write_text(new_content, encoding="utf-8")
        rel_path = str(resolved.relative_to(config.VAULT_PATH)).replace("\\", "/")
        sync_status = indexer.sync_vault(force=False)
        return f"Note `{rel_path}` updated successfully (mode: {mode}).\n{sync_status}"
    except Exception as e:
        return f"Error updating note: {str(e)}"

if __name__ == "__main__":
    # Perform lazy incremental sync automatically when OpenCode starts the MCP server.
    # Important: Do NOT print anything to stdout here because MCP uses stdout for JSON-RPC!
    # If logging is needed, write to stderr or a log file.
    import sys

    try:
        status = indexer.sync_vault(force=False)
        print(f"[Obsidian-MCP] {status}", file=sys.stderr)
    except Exception as e:
        print(f"[Obsidian-MCP] Startup sync warning: {e}", file=sys.stderr)

    # Start the MCP server listening over standard input/output (stdio)
    mcp.run(transport="stdio")

