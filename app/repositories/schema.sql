CREATE TABLE IF NOT EXISTS document_texts (
    processing_key TEXT PRIMARY KEY,
    content_sha256 TEXT NOT NULL,
    extracted_text TEXT NOT NULL,
    chunks_json TEXT NOT NULL,
    pages_json TEXT,
    report_json TEXT,
    embeddings_blob BLOB
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    storage_name TEXT NOT NULL UNIQUE,
    byte_size INTEGER NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    processing_key TEXT NOT NULL REFERENCES document_texts(processing_key),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    read_documents_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS message_attachments (
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    filename TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    PRIMARY KEY (message_id, position)
);

CREATE TABLE IF NOT EXISTS memory_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('document', 'note')),
    source TEXT NOT NULL,
    conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    processing_key TEXT REFERENCES document_texts(processing_key),
    review_reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS memory_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL REFERENCES memory_items(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    page INTEGER,
    context TEXT NOT NULL,
    chunk_position INTEGER,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS memory_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision INTEGER NOT NULL
);
INSERT OR IGNORE INTO memory_state VALUES (1, 0);

CREATE TABLE IF NOT EXISTS grounded_cache (
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    cache_key TEXT NOT NULL,
    response_json TEXT NOT NULL,
    PRIMARY KEY (conversation_id, cache_key)
);

CREATE TABLE IF NOT EXISTS memory_import_queue (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS documents_by_processing_key ON documents(processing_key);
CREATE INDEX IF NOT EXISTS chunks_by_memory ON memory_chunks(memory_id);
CREATE INDEX IF NOT EXISTS memory_by_processing_key ON memory_items(processing_key);
