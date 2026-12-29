"""
Indexer module for Obsidian Markdown files.
Handles:
1. Lazy incremental synchronization (only re-indexes modified or deleted files).
2. Structure-aware Markdown chunking (splits by headers first, then by size).
3. Extraction of Obsidian [[wikilinks]] to support Graph-RAG traversal.
4. Vector generation using E5 prefix conventions ('passage: ' vs 'query: ').
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import lancedb
import pyarrow as pa
from sentence_transformers import SentenceTransformer

import config

# Global singleton for the embedding model so it is loaded into RAM only once
_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-loads the SentenceTransformer model on CPU to preserve GPU VRAM."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device="cpu")
    return _embedder


def extract_wikilinks(text: str) -> List[str]:
    """
    Extracts Obsidian internal links like [[Note Name]] or [[Note Name|Alias]].
    Strips aliases and section anchors (#) to get clean target note names.
    """
    raw_links = re.findall(r"\[\[(.*?)\]\]", text)
    clean_links: Set[str] = set()
    for link in raw_links:
        # Handle [[Target Note|Display Text]] and [[Target Note#Heading]]
        target = link.split("|")[0].split("#")[0].strip()
        if target:
            clean_links.add(target)
    return sorted(list(clean_links))


def chunk_markdown(content: str, note_title: str) -> List[Tuple[str, str]]:
    """
    Splits a Markdown document into semantic chunks based on headers (#, ##, ###).
    Returns a list of tuples: (section_heading, chunk_text).
    """
    # Split text whenever a Markdown header starts on a new line
    sections = re.split(r"(?m)^(#{1,3}\s+.+)$", content)
    chunks: List[Tuple[str, str]] = []

    current_heading = "Introduction"
    buffer = ""

    for part in sections:
        part = part.strip()
        if not part:
            continue

        # Check if this part is a header line
        if re.match(r"^#{1,3}\s+", part):
            # Flush previous section buffer before starting a new heading
            if buffer:
                chunks.extend(_split_large_block(buffer, current_heading, note_title))
                buffer = ""
            current_heading = part.lstrip("#").strip()
        else:
            buffer += ("\n" + part) if buffer else part

    # Flush remaining text
    if buffer:
        chunks.extend(_split_large_block(buffer, current_heading, note_title))

    return chunks


def _split_large_block(text: str, heading: str, note_title: str) -> List[Tuple[str, str]]:
    """
    Fallback splitter if a single Markdown section exceeds MAX_CHUNK_CHARS.
    Prepends note title and heading to each chunk for better semantic context.
    """
    result: List[Tuple[str, str]] = []
    start = 0
    while start < len(text):
        end = start + config.MAX_CHUNK_CHARS
        slice_text = text[start:end].strip()
        if slice_text:
            # Enrich chunk with structural context so embeddings capture where it belongs
            enriched_text = f"Note: {note_title} | Section: {heading}\n{slice_text}"
            result.append((heading, enriched_text))
        start += config.MAX_CHUNK_CHARS - config.CHUNK_OVERLAP_CHARS
    return result


def get_db_table():
    """Connects to LanceDB and creates the table schema if it does not exist yet."""
    config.DB_PATH.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(config.DB_PATH))

    # 384 is the output vector dimension of 'intfloat/multilingual-e5-small'
    schema = pa.schema(
        [
            pa.field("chunk_id", pa.string()),
            pa.field("rel_path", pa.string()),
            pa.field("note_title", pa.string()),
            pa.field("heading", pa.string()),
            pa.field("text", pa.string()),
            pa.field("links", pa.list_(pa.string())),
            pa.field("mtime", pa.float64()),
            pa.field("vector", pa.list_(pa.float32(), 384)),
        ]
    )

    if config.TABLE_NAME not in db.table_names():
        return db.create_table(config.TABLE_NAME, schema=schema)
    return db.open_table(config.TABLE_NAME)


def scan_vault_files() -> Dict[str, Tuple[Path, float]]:
    """
    Walks through the Obsidian vault and returns a dictionary mapping:
    relative_path -> (full_Path_object, last_modified_timestamp).
    """
    files: Dict[str, Tuple[Path, float]] = {}
    if not config.VAULT_PATH.exists():
        return files

    for root, dirs, filenames in os.walk(config.VAULT_PATH):
        # Skip hidden/system folders in-place
        dirs[:] = [d for d in dirs if d not in config.IGNORED_DIRS and not d.startswith(".")]
        for fname in filenames:
            if fname.endswith(".md"):
                full_path = Path(root) / fname
                rel_path = str(full_path.relative_to(config.VAULT_PATH)).replace("\\", "/")
                files[rel_path] = (full_path, full_path.stat().st_mtime)
    return files


def sync_vault(force: bool = False) -> str:
    """
    Incremental synchronization between the Obsidian vault and LanceDB.
    - Compares file modification times (mtime) against stored records.
    - Deletes chunks for removed/modified notes.
    - Re-embeds only new or changed notes.
    """
    table = get_db_table()
    disk_files = scan_vault_files()

    # Fetch currently indexed files and their last known mtime from LanceDB
    indexed_mtimes: Dict[str, float] = {}
    if not force and table.count_rows() > 0:
        df = table.to_pandas()[["rel_path", "mtime"]].drop_duplicates()
        indexed_mtimes = dict(zip(df["rel_path"], df["mtime"]))

    # 1. Identify deleted files (present in DB, missing on disk)
    deleted_paths = set(indexed_mtimes.keys()) - set(disk_files.keys())

    # 2. Identify new or modified files
    to_update: List[Tuple[str, Path, float]] = []
    for rel_path, (full_path, mtime) in disk_files.items():
        if force or rel_path not in indexed_mtimes or abs(mtime - indexed_mtimes[rel_path]) > 1e-4:
            to_update.append((rel_path, full_path, mtime))

    # Fast exit if vault is completely up-to-date
    if not deleted_paths and not to_update and not force:
        return f"Vault is up-to-date ({len(disk_files)} notes indexed)."

    # Remove stale records from LanceDB
    if force and table.count_rows() > 0:
        table.delete("chunk_id IS NOT NULL")
    else:
        paths_to_remove = deleted_paths.union({item[0] for item in to_update})
        for p in paths_to_remove:
            # Escape single quotes for SQL-like filter expression
            safe_p = p.replace("'", "''")
            table.delete(f"rel_path = '{safe_p}'")

    # Process and embed updated notes
    new_records = []
    texts_to_embed = []

    for rel_path, full_path, mtime in to_update:
        try:
            content = full_path.read_text(encoding="utf-8")
        except Exception:
            continue

        note_title = full_path.stem
        links = extract_wikilinks(content)
        chunks = chunk_markdown(content, note_title)

        for idx, (heading, chunk_text) in enumerate(chunks):
            new_records.append(
                {
                    "chunk_id": f"{rel_path}::{idx}",
                    "rel_path": rel_path,
                    "note_title": note_title,
                    "heading": heading,
                    "text": chunk_text,
                    "links": links,
                    "mtime": mtime,
                }
            )
            # E5 models require the 'passage: ' prefix for indexed documents
            texts_to_embed.append(f"passage: {chunk_text}")

    if new_records:
        embedder = get_embedder()
        vectors = embedder.encode(texts_to_embed, normalize_embeddings=True).tolist()
        for record, vec in zip(new_records, vectors):
            record["vector"] = vec
        table.add(new_records)

    return (
        f"Sync complete: {len(to_update)} notes updated/added, "
        f"{len(deleted_paths)} removed. Total notes: {len(disk_files)}."
    )
