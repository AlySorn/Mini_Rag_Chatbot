#!/usr/bin/env python3
"""
data_preparation.py
Load data from PostgreSQL, convert rows into embeddings, and save FAISS index.
"""

import os
from dotenv import load_dotenv
import pandas as pd
from sqlalchemy import create_engine, text

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from langchain_core.documents import Document
except Exception:
    from langchain import Document

# -----------------------------
# CONFIG
# -----------------------------
load_dotenv()

# Load from .env or use fallback
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:aly2003@localhost:5432/Chatbot"
)
TABLE_NAME = "student_data_cleaned"

# ✅ Update these to match your actual table columns
COLUMN_MAPPING = {
    "primary_key": "student_id",    # Must match your table’s unique key
    "text_columns": [
        "first_name",
        "last_name",
        "date_of_birth",
        "gender",
        "grade_level",
        "address",
        "province_id",
        "district_id",
        "area",
        "contact_information",
        "email",
        "guardian_name",
        "guardian_contact",
        "guardian_occupation",
        "socioeconomic_status",
        "ethnicity",
        "religion",
        "enrollment_date",
        "status",
        "special_education_needs",
        "disability_type"
    ]
}

HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_DIR = "./faiss_index"

# -----------------------------
# FIX A: Summary Document Text
# -----------------------------
# Embed the concise summary as a separate document for aggregate queries.
SUMMARY_DOCUMENT_TEXT = """
SUMMARY OF STUDENT DATA FOR AGGREGATE QUERIES:
The cleaned dataset contains unique records for a total of 2,900 students.
ENROLLMENT STATUS: 1,407 active students; 1,493 inactive students.
GENDER SPLIT: 1,454 Male students; 1,446 Female students.
GRADE LEVELS (Top 3):
Grade 7 (528)
Grade 12 (502)
Grade 9 (496)
SPECIAL EDUCATION NEEDS (SPED): 1,454 students NO SPED; 1,446 students YES SPED.
SOCIOECONOMIC STATUS (SES): Middle (978); High (962); Low (960).
GEOGRAPHIC DISTRIBUTION (Top 3): Mountainous Areas (788); Coastal Areas (733); Highlands (692).
"""
# -----------------------------


# -----------------------------
# FUNCTIONS
# -----------------------------
def connect_and_load_table(database_url: str, table_name: str) -> pd.DataFrame:
    """Load data from PostgreSQL table into a DataFrame."""
    print(f"Connecting to database: {database_url}")
    engine = create_engine(database_url)
    with engine.connect() as conn:
        # Retained original PostgreSQL loading logic
        df = pd.read_sql(text(f"SELECT * FROM {table_name};"), conn)
    print(f"✅ Loaded {len(df)} rows from '{table_name}' table.")
    return df


def row_to_text(row: pd.Series, text_cols: list) -> str:
    """Convert a single row into a combined text string for embedding."""
    parts = []
    for col in text_cols:
        val = row.get(col, "")
        if pd.isna(val):
            val = ""
        parts.append(f"{col}: {val}")
    return " | ".join([p for p in parts if p.strip() != ""])


# This function is updated to include the SUMMARY_DOCUMENT_TEXT
def build_vectorstore(df: pd.DataFrame,
                      text_columns: list,
                      embedding_model_name: str,
                      index_dir: str):
    """Create and save FAISS index, including the Summary Document."""
    print("Converting rows into text documents...")
    texts, metadatas = [], []

    for _, row in df.iterrows():
        text = row_to_text(row, text_columns)
        if not text.strip():
            continue

        # Prepare metadata
        meta = {col: str(row.get(col, "")) for col in text_columns}
        pk = COLUMN_MAPPING.get("primary_key")
        if pk and pk in row:
            meta["id"] = f"student_{str(row[pk])}" # Give unique student ID
            meta["type"] = "student_record"

        texts.append(text)
        metadatas.append(meta)

    # 1. Create a Document for each student record
    print(f"Creating {len(texts)} LangChain Document objects (1 per row)...")
    docs = [Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)]

    # 2. Add the static Summary Document to the list (Fix A)
    summary_doc = Document(
        page_content=SUMMARY_DOCUMENT_TEXT,
        metadata={"id": "summary_aggregate", "type": "summary", "source": "static"}
    )
    docs.insert(0, summary_doc) # Insert at the start
    print(f"Added 1 static summary document. Total documents: {len(docs)}")

    # Load embedding model
    print(f"Loading embeddings model: {embedding_model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    print("Building FAISS vectorstore...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    os.makedirs(index_dir, exist_ok=True)
    vectorstore.save_local(index_dir)
    print(f"✅ FAISS index successfully saved to: {index_dir}")


# -----------------------------
# MAIN
# -----------------------------
def main():
    print("=== Data Preparation: Building FAISS Index ===")
    df = connect_and_load_table(DATABASE_URL, TABLE_NAME)
    build_vectorstore(df, COLUMN_MAPPING["text_columns"], HF_EMBEDDING_MODEL, FAISS_INDEX_DIR)
    print("🎉 Done! Your FAISS index is ready for use with run_chatbot.py.")


if __name__ == "__main__":
    main()