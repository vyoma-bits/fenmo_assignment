# utils.py
# Utility functions for vector operations, employee search, and PDF generation

import streamlit as st
import pandas as pd
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import numpy as np
import re
import time
from typing import List, Dict, Any, Optional, Tuple
from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.units import inch

from config import (
    PINECONE_API_KEY, PINECONE_ENVIRONMENT, INDEX_NAME, EMBEDDING_DIMENSION,
    BATCH_SIZE, TOP_K_RESULTS, GEMINI_MODEL, POLICY_SEARCH_QUERIES
)
from file_handler import parse_hr_documents, create_chunk_id

_model = None
_pc = None
_index = None
def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def get_pinecone_client():
    global _pc
    if _pc is None:
        try:
            _pc = Pinecone(api_key=PINECONE_API_KEY)
        except Exception as e:
            st.error(f"Pinecone initialization failed: {e}")
            return None
    return _pc


def get_pinecone_index():
    global _index
    if _index is None:
        pc = get_pinecone_client()
        if pc:
            _index = pc.Index(INDEX_NAME)
    return _index


def setup_pinecone_index() -> bool:
    try:
        pc = get_pinecone_client()
        if not pc:
            return False
        
        existing_indexes = [index.name for index in pc.list_indexes()]
        
        if INDEX_NAME not in existing_indexes:
            pc.create_index(
                name=INDEX_NAME,
                dimension=EMBEDDING_DIMENSION,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region=PINECONE_ENVIRONMENT
                )
            )
            time.sleep(10) 
        
        return True
    except Exception as e:
        st.error(f"Error setting up Pinecone index: {e}")
        return False

#Storing the hr documents in the pinecone
def store_documents_in_pinecone() -> bool:
    pc = get_pinecone_client()
    if not pc:
        st.error("Pinecone not initialized!")
        return False
    if not setup_pinecone_index():
        return False
    
    index = get_pinecone_index()
    if not index:
        return False
    
    chunks = parse_hr_documents()
    if not chunks:
        return False
    
    model = get_embedding_model()
    vectors_to_upsert = []
    
    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk["content"]).tolist()
        chunk_id = create_chunk_id(chunk["content"], i)
  
        vector = {
            "id": chunk_id,
            "values": embedding,
            "metadata": {
                **chunk["metadata"],
                "content": chunk["content"]
            }
        }
        vectors_to_upsert.append(vector)
        if len(vectors_to_upsert) >= BATCH_SIZE:
            try:
                index.upsert(vectors=vectors_to_upsert)
                vectors_to_upsert = []
            except Exception as e:
                st.error(f"Error upserting to Pinecone: {e}")
                return False
    if vectors_to_upsert:
        try:
            index.upsert(vectors=vectors_to_upsert)
        except Exception as e:
            st.error(f"Error upserting final batch to Pinecone: {e}")
            return False
    
    return True


def search_relevant_policies(query: str, employee_data: Dict, top_k: int = TOP_K_RESULTS) -> List[Dict]:
    index = get_pinecone_index()
    if not index:
        return []
    
    model = get_embedding_model()

    enhanced_query = f"{query} band {employee_data['Band']} {employee_data['Department']} department"
    query_embedding = model.encode(enhanced_query).tolist()
    
    try:
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        relevant_docs = []
        for match in results['matches']:
            doc = {
                "content": match['metadata']['content'],
                "metadata": {k: v for k, v in match['metadata'].items() if k != 'content'},
                "similarity_score": match['score']
            }
            relevant_docs.append(doc)
        
        return relevant_docs
        
    except Exception as e:
        st.error(f"Error searching Pinecone: {e}")
        return []


def find_employee(employee_data: pd.DataFrame, name: str) -> Optional[Dict]:
    if employee_data is None:
        return None
    exact_match = employee_data[employee_data['Employee Name'].str.lower() == name.lower()]
    if not exact_match.empty:
        return exact_match.iloc[0].to_dict()
    partial_match = employee_data[employee_data['Employee Name'].str.contains(name, case=False, na=False)]
    if not partial_match.empty:
        return partial_match.iloc[0].to_dict()
    
    return None


def generate_offer_letter(employee: Dict, gemini_api_key: str) -> Tuple[str, List[str], List[Dict]]:
    # Configure Gemini
    genai.configure(api_key=gemini_api_key)
    model = genai.GenerativeModel(GEMINI_MODEL)
    queries = [
        query.format(band=employee['Band'], department=employee['Department'])
        for query in POLICY_SEARCH_QUERIES
    ]
    
    all_relevant_docs = []
    for query in queries:
        docs = search_relevant_policies(query, employee, top_k=3)
        all_relevant_docs.extend(docs)
    unique_docs = {doc['metadata']['source'] + doc['metadata'].get('section', ''): doc for doc in all_relevant_docs}
    relevant_policies = sorted(unique_docs.values(), key=lambda x: x['similarity_score'], reverse=True)
    
    policy_context = "\n".join([f"- {doc['content']}" for doc in relevant_policies[:10]])
    
    employee_info = f"""
Employee Details:
- Name: {employee['Employee Name']}
- Department: {employee['Department']}
- Band: {employee['Band']}
- Base Salary: ₹{employee['Base Salary (INR)']:,}
- Performance Bonus: ₹{employee['Performance Bonus (INR)']:,}
- Retention Bonus: ₹{employee['Retention Bonus (INR)']:,}
- Total CTC: ₹{employee['Total CTC (INR)']:,}
- Location: {employee['Location']}
- Joining Date: {employee['Joining Date']}
    """
    
    #Gemini prompt for pdf generation
    prompt = f"""
You are an expert HR assistant generating a personalized offer letter for Company ABC. Use the EXACT format and structure from this template but customize all details for the specific employee.

{employee_info}

Relevant HR Policies Retrieved:
{policy_context}

Generate a complete, professional offer letter following this EXACT structure with proper formatting:

```
📄 Offer Letter – Company ABC

Date: [Current Date]
Candidate Name: [Employee Name]
Position: [Job Title based on Department]
Band Level: [Employee Band]
Location: [Employee Location]
Joining Date: [Employee Joining Date]

1. 🎯 Appointment Details
We are delighted to offer you the position of [Position Title] in the [Department] team at Company ABC. This is a full-time role based out of our [Location] office. Your employment will be governed by the terms outlined in this letter and the Employee Handbook.

2. 💰 Compensation Structure
Component                Annual (INR)
Fixed Salary            [Base Salary amount]
Performance Bonus       [Performance Bonus amount]
Retention Bonus         [Retention Bonus amount]
Total CTC              [Total CTC amount]

Performance bonuses are disbursed quarterly, subject to performance evaluation.

3. 🏖 Leave Entitlements (Band [Band])
You are entitled to [X] days of paid leave annually, structured as follows:
● Earned Leave: [X] days
● Sick Leave: [X] days  
● Casual Leave: [X] days

Leave resets each January. Carry-forward is allowed up to 10 days. All leaves must be applied via HRMS with manager approval.

4. 🏢 Work From Office Policy ([Department] Team)
[Department-specific WFO policy details including minimum office days, internet reimbursement, and setup support]

5. ✈ Travel Policy (Band [Band])
You will be eligible for official travel as per Band [Band] norms:
● Domestic Travel: [Travel mode and class]
● International Travel: [Eligibility and approval requirements]
● Hotel Cap: Rs. [Amount]/night
● Per Diem: Rs. [Amount]/day (domestic), USD [Amount]/day (international)

All travel must be approved by your reporting manager and booked via the designated platform.

6. 🔒 Confidentiality & IP Clause
You are expected to maintain strict confidentiality of all proprietary data, financials, codebases, and client information. All work products created during employment shall remain the intellectual property of Company ABC.

A separate NDA and IP Agreement will be shared along with this letter.

7. 🚨 Termination & Exit
● Either party may terminate the employment with 60 days' notice
● During probation (first 3 months), a 15-day notice period applies
● All company property and access must be returned on final working day

8. ✅ Next Steps
Please confirm your acceptance of this offer by signing and returning this letter via DocuSign within 5 working days.

Upon acceptance, your onboarding buddy and People Ops partner will reach out with pre-joining formalities.

Warm regards,

Aarti Nair
HR Business Partner
Company ABC
📧 peopleops@companyabc.com
🌐 www.companyabc.com
```

Instructions:
- Use the employee's EXACT salary figures from the data provided
- Apply the correct leave days based on their band from the HR policies
- Include department-specific WFH policy details
- Use band-appropriate travel allowances and approval requirements
- Determine appropriate job title based on department (e.g., Software Engineer for Engineering, Sales Executive for Sales, etc.)
- Keep all emojis, formatting, and professional structure
- Use current date 

Generate the complete offer letter now:
    """
    
    try:
        response = model.generate_content(prompt)
        offer_letter = response.text
        sources_used = [doc['metadata']['source'] for doc in relevant_policies[:5]]
        
        return offer_letter, sources_used, relevant_policies
        
    except Exception as e:
        return f"Error generating offer letter: {str(e)}", [], []


def create_pdf_styles():
    styles = getSampleStyleSheet()
    
    header_style = ParagraphStyle(
        'CompanyHeader',
        parent=styles['Heading1'],
        fontSize=22,
        alignment=1,  
        spaceAfter=24,
        textColor=colors.HexColor('#1a237e'),
        fontName='Helvetica-Bold',
    )
    
    section_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontSize=14,
        spaceBefore=18,
        spaceAfter=10,
        textColor=colors.HexColor('#1a237e'),
        fontName='Helvetica-Bold',
    )
    normal_style = ParagraphStyle(
        'NormalText',
        parent=styles['Normal'],
        fontSize=11,
        leading=15,
        spaceBefore=6,
        spaceAfter=6,
    )

    signature_intro_style = ParagraphStyle(
        'SignatureIntro',
        parent=styles['Normal'],
        fontSize=11,
        leading=16,
        spaceBefore=30,
        spaceAfter=8,
        fontName='Helvetica',
    )
    
    signature_name_style = ParagraphStyle(
        'SignatureName',
        parent=styles['Normal'],
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=2,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor('#1a237e'),
    )
    
    signature_title_style = ParagraphStyle(
        'SignatureTitle',
        parent=styles['Normal'],
        fontSize=11,
        leading=14,
        spaceBefore=0,
        spaceAfter=2,
        fontName='Helvetica',
        textColor=colors.HexColor('#333333'),
    )
    
    signature_company_style = ParagraphStyle(
        'SignatureCompany',
        parent=styles['Normal'],
        fontSize=11,
        leading=14,
        spaceBefore=0,
        spaceAfter=8,
        fontName='Helvetica-Bold',
        textColor=colors.HexColor('#1a237e'),
    )
    
    contact_style = ParagraphStyle(
        'Contact',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#1a237e'),
        spaceBefore=4,
        spaceAfter=2,
        alignment=0,
    )
    
    return {
        'header': header_style,
        'section': section_style,
        'normal': normal_style,
        'signature_intro': signature_intro_style,
        'signature_name': signature_name_style,
        'signature_title': signature_title_style,
        'signature_company': signature_company_style,
        'contact': contact_style
    }

#Formatting for the pdf generation
def create_pdf(offer_letter_text: str, filename: str) -> BytesIO:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=60,
        leftMargin=60,
        topMargin=60,
        bottomMargin=60
    )
    
    styles = create_pdf_styles()
    story = []
    current_section = None
    in_comp_table = False
    comp_table_rows = []
    in_signature_block = False
    
    lines = offer_letter_text.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        if not line:
            if comp_table_rows:
                table = Table(comp_table_rows, colWidths=[180, 120])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eaf6')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1a237e')),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                    ('FONTSIZE', (0, 0), (-1, -1), 11),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                    ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('GRID', (0, 0), (-1, -1), 0.25, colors.grey),
                ]))
                story.append(table)
                comp_table_rows = []
                in_comp_table = False
                story.append(Spacer(1, 10))
            elif not in_signature_block:
                story.append(Spacer(1, 12))
            i += 1
            continue
        
        if line.startswith('📄 Offer Letter'):
            story.append(Paragraph(line, styles['header']))
            story.append(HRFlowable(width="100%", color=colors.HexColor('#1a237e'), thickness=1, spaceBefore=6, spaceAfter=12))
            i += 1
            continue
        if any(emoji in line for emoji in ['🎯', '💰', '🏖', '🏢', '✈', '🔒', '🚨', '✅']):
            current_section = line
            story.append(Spacer(1, 8))
            story.append(Paragraph(line, styles['section']))
            story.append(HRFlowable(width="30%", color=colors.HexColor('#1a237e'), thickness=0.7, spaceBefore=2, spaceAfter=6, hAlign='LEFT'))
            i += 1
            continue
        if current_section and '💰' in current_section:
            if (line.startswith('Component') and 'Annual' in line) or (line.startswith('Fixed Salary')):
                in_comp_table = True
            if in_comp_table:
                parts = [p for p in re.split(r'\s{2,}|\t|  +', line) if p]
                if len(parts) == 2:
                    comp_table_rows.append(parts)
                elif len(parts) > 2:
                    comp_table_rows.append([' '.join(parts[:-1]), parts[-1]])
                i += 1
                continue
        if "Warm regards" in line:
            in_signature_block = True
            story.append(Spacer(1, 30))
            story.append(Paragraph(line, styles['signature_intro']))
            story.append(Spacer(1, 20))
            i += 1
            continue
        
        if in_signature_block:
            if "Aarti Nair" in line:
                story.append(Paragraph(line, styles['signature_name']))
            elif "HR Business Partner" in line:
                story.append(Paragraph(line, styles['signature_title']))
            elif "Company ABC" in line and not any(contact in line for contact in ['📧', '🌐']):
                story.append(Paragraph(line, styles['signature_company']))
                story.append(Spacer(1, 8))
            elif '📧' in line:
                clean_line = line.replace('📧', '📧 ').strip()
                story.append(Paragraph(clean_line, styles['contact']))
            elif '🌐' in line:
                clean_line = line.replace('🌐', '🌐 ').strip()
                story.append(Paragraph(clean_line, styles['contact']))
            else:
                story.append(Paragraph(line, styles['signature_title']))
            i += 1
            continue
        if line.startswith('●') or line.startswith('•'):
            bullet = '• ' + line.lstrip('●•').strip()
            story.append(Paragraph(bullet, styles['normal']))
            i += 1
            continue
        story.append(Paragraph(line, styles['normal']))
        i += 1
    
    doc.build(story)
    buffer.seek(0)
    return buffer