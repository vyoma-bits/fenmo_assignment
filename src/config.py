# config.py
# Configuration settings for the Offer Letter Generation Agent

import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv() 
# API Keys
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Pinecone Configuration
PINECONE_ENVIRONMENT = "us-east-1"
INDEX_NAME = "offer-letter-policies"
EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2 embedding dimension

# File Paths
DOCUMENTS_PATH = Path(__file__).resolve().parent.parent / 'documents'
# Document Mapping
DOCUMENT_MAPPING = {
    'HR Leave Policy (1).pdf': 'leave_policy',
    'HR Offer Letter.pdf': 'template',
    'HR Travel Policy.pdf': 'travel_policy'
}

# Vector Database Settings
BATCH_SIZE = 100
TOP_K_RESULTS = 5

# PDF Generation Settings
PDF_SETTINGS = {
    'pagesize': 'A4',
    'margins': {
        'right': 60,
        'left': 60,
        'top': 60,
        'bottom': 60
    }
}

# Employee Data Settings
REQUIRED_COLUMNS = [
    'Employee Name',
    'Department', 
    'Band',
    'Base Salary (INR)',
    'Performance Bonus (INR)',
    'Retention Bonus (INR)',
    'Total CTC (INR)',
    'Location',
    'Joining Date'
]

# Departments and Bands
DEPARTMENTS = ['Engineering', 'Sales', 'HR', 'Finance', 'Operations']
BANDS = ['L1', 'L2', 'L3', 'L4', 'L5']

# Gemini Model Settings
GEMINI_MODEL = 'gemini-2.5-flash'

# Search Queries for Policy Retrieval
POLICY_SEARCH_QUERIES = [
    "leave policy band {band}",
    "work from home policy {department} department", 
    "travel policy band {band}",
    "offer letter template structure"
]