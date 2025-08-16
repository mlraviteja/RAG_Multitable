# preprocessing.py
def tables_to_text(tables) -> str:
    """
    Convert a list of tables into a readable, LLM-friendly text block.
    Tabs between columns, newline between rows, blank line between tables.
    """
    chunks = []
    for i, table in enumerate(tables):
        chunks.append(f"Table {i+1}:")
        for row in table:
            row_str = "\t".join("" if c is None else str(c) for c in row)
            chunks.append(row_str)
        chunks.append("")  # blank line between tables
    return "\n".join(chunks)

def chunk_text(text: str, max_len: int = 800):
    """Simple word-based chunking."""
    words = text.split()
    chunks, cur, cur_len = [], [], 0
    for w in words:
        wl = len(w) + 1
        if cur_len + wl > max_len:
            chunks.append(" ".join(cur))
            cur, cur_len = [w], wl
        else:
            cur.append(w)
            cur_len += wl
    if cur:
        chunks.append(" ".join(cur))
    return chunks
