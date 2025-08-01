# In the below file ,all the file handling functions are written

import streamlit as st
import PyPDF2
import hashlib
from pathlib import Path
from typing import List, Dict, Any
from config import DOCUMENTS_PATH, DOCUMENT_MAPPING, DEPARTMENTS, BANDS
from config import REQUIRED_COLUMNS


def read_pdf_document(file_path: str) -> str:
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ''
            for page in pdf_reader.pages:
                text += page.extract_text() + '\n'  
        return text
    except Exception as e:
        st.error(f"Error reading PDF {file_path}: {e}")
        return ''


def check_required_documents() -> List[str]:
    missing_docs = []
    for doc in DOCUMENT_MAPPING.keys():
        if not (DOCUMENTS_PATH / doc).exists():
            missing_docs.append(doc)
    return missing_docs

#checks for the supporting documents that are required for offer letter generation
def parse_hr_documents() -> List[Dict]:
    chunks = []
    missing_docs = check_required_documents()
    if missing_docs:
        st.error(f"Missing required documents: {', '.join(missing_docs)}")
        return chunks
    for filename, policy_type in DOCUMENT_MAPPING.items():
        file_path = DOCUMENTS_PATH / filename
        if file_path.exists():
            content = read_pdf_document(str(file_path))
            paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
            for i, paragraph in enumerate(paragraphs):
                if len(paragraph) < 20:
                    continue
                metadata = {
                    "policy_type": policy_type,
                    "source": filename.replace('.pdf', ''),
                    "section": "general"
                }
                for band in BANDS:
                    if f"Band {band}" in paragraph:
                        metadata["band"] = band
                        metadata["section"] = "band_entitlements"
                        break
                for dept in DEPARTMENTS:
                    if dept in paragraph:
                        metadata["department"] = dept
                        metadata["section"] = "team_specific"
                        break
                
                chunk = {
                    "content": paragraph,
                    "metadata": metadata
                }
                chunks.append(chunk)
    
    if not chunks:
        st.warning("No content found in HR documents. Please check the documents folder.")
    return chunks

def create_chunk_id(content: str, index: int) -> str:
    content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
    return f"chunk_{index}_{content_hash}"

def validate_employee_data(df) -> bool:
    missing_columns = []
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            missing_columns.append(col)
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        return False
    return True