# pdf_extractor.py
import pdfplumber

def extract_tables_from_pdf(pdf_path: str):
    """
    Return a list of tables (each table is a list of rows; each row is a list of cell strings)
    across all pages.
    """
    all_tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            if tables:
                all_tables.extend(tables)
    return all_tables
