"""
Configuration module for the Obsidian Hybrid Graph-RAG MCP Server.
Centralizes paths, embedding model settings, and chunking parameters.
"""

from pathlib import Path

# Path to the local Obsidian vault (ensure OneDrive files are set to "Always keep on this device")
VAULT_PATH = Path(r"C:\Users\MyPC\OneDrive\Документы\projects_obsidian")

# Directory where LanceDB will store vector embeddings and metadata locally
PROJECT_DIR = Path(__file__).parent.resolve()
DB_PATH = PROJECT_DIR / ".lancedb"
TABLE_NAME = "obsidian_chunks"

# Lightweight multilingual embedding model (~450 MB).
# Runs smoothly on CPU so it does not consume GPU VRAM needed by llama-server.
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

# Chunking configuration: balance between semantic completeness and context window limits
MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP_CHARS = 150

# Folders inside the vault to ignore during indexing
IGNORED_DIRS = {".obsidian", ".trash", ".git", "templates"}
