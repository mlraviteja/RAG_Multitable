def tables_to_text(tables):
    text = ""
    for i, table in enumerate(tables):
        text += f"Table {i+1}:\n"
        for row in table:
            row_str = "\t".join(str(cell) if cell else "" for cell in row)
            text += row_str + "\n"
        text += "\n"
    return text

def chunk_text(text, max_len=500):
    words = text.split()
    chunks, current = [], []
    length = 0
    for w in words:
        length += len(w) + 1
        if length > max_len:
            chunks.append(" ".join(current))
            current = [w]
            length = len(w) + 1
        else:
            current.append(w)
    if current:
        chunks.append(" ".join(current))
    return chunks

