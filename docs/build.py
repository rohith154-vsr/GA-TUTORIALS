"""
Master PDF Compiler and Publisher for GA-TUTORIALS Practical Laboratory Record
"""

import os
import sys
import subprocess
import time
import re
import fitz # PyMuPDF

# Add parent directory to sys.path
sys.path.insert(0, os.path.dirname(__file__))

from styles import CSS_STYLES
from cover import get_cover_html, get_toc_html, get_intro_and_setup_html
from tut01_to_05 import get_tut01_to_05_html
from tut06_to_10 import get_tut06_to_10_html
from conclusion import get_conclusion_html

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
HTML_PATH = r"C:\Users\Lenovo\.gemini\antigravity\scratch\practical_record.html"
TEMP_PDF_PATH = r"C:\Users\Lenovo\.gemini\antigravity\scratch\temp_record.pdf"
FINAL_PDF_REPO = r"C:\Users\Lenovo\.gemini\antigravity\scratch\repos\GA-TUTORIALS\docs\GA_TUTORIALS_COMPLETE_PRACTICAL_RECORD.pdf"
FINAL_PDF_SCRATCH = r"C:\Users\Lenovo\.gemini\antigravity\scratch\GA_TUTORIALS_COMPLETE_PRACTICAL_RECORD.pdf"
FINAL_PDF_BRAIN = r"C:\Users\Lenovo\.gemini\antigravity\brain\0990097f-f8ac-4a21-b973-be911804c4fd\GA_TUTORIALS_COMPLETE_PRACTICAL_RECORD.pdf"

def assemble_html(page_map=None):
    cover = get_cover_html()
    toc = get_toc_html(page_map)
    intro_setup = get_intro_and_setup_html()
    tut01_05 = get_tut01_to_05_html()
    tut06_10 = get_tut06_to_10_html()
    conclusion = get_conclusion_html()

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>GA-TUTORIALS Practical Laboratory Record - V S Rohith</title>
    <style>
{CSS_STYLES}
    </style>
</head>
<body>
{cover}
{toc}
{intro_setup}
{tut01_05}
{tut06_10}
{conclusion}
</body>
</html>
"""
    return full_html

def render_html_to_pdf(html_path, pdf_path):
    url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        url
    ]
    print(f"Executing Headless Chromium Print: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    time.sleep(2)
    assert os.path.exists(pdf_path), f"Failed to generate PDF at {pdf_path}"
    print(f"Generated raw PDF at: {pdf_path} (Size: {os.path.getsize(pdf_path)} bytes)")

def discover_page_numbers(pdf_path):
    """Scans the PDF to find the exact page number of each major section, skipping TOC."""
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"Total pages in raw PDF: {total_pages}")
    
    # 1. Dynamically locate the start of Section 1 (after TOC)
    intro_page_idx = 0
    for idx in range(len(doc)):
        txt = doc[idx].get_text()
        if '1. INTRODUCTION TO GENERATIVE AND AGENTIC AI' in txt and 'TABLE OF CONTENTS' not in txt:
            intro_page_idx = idx
            break
            
    print(f"Body content begins on Page: {intro_page_idx + 1}")
    page_map = {}
    
    targets = [
        ("sec_intro", "1. INTRODUCTION TO GENERATIVE AND AGENTIC AI"),
        ("sec_reqs", "2. SOFTWARE AND HARDWARE REQUIREMENTS"),
        ("sec_setup", "3. INSTALLATION AND ENVIRONMENT SETUP"),
        ("tut01", "TUTORIAL 01: OPEN-SOURCE LLMs"),
        ("tut01_p1", "Program 1.1: Scaled Dot-Product"),
        ("tut01_p2", "Program 1.2: Multi-Head Attention"),
        ("tut01_p3", "Program 1.3: Autoregressive Text"),
        ("tut02", "TUTORIAL 02: TOKENIZATION"),
        ("tut02_p1", "Program 2.1: Byte-Pair Encoding"),
        ("tut02_p2", "Program 2.2: BERT WordPiece"),
        ("tut02_p3", "Program 2.3: Dense Sentence Embeddings"),
        ("tut03", "TUTORIAL 03: PROMPT ENGINEERING"),
        ("tut03_p1", "Program 3.1: Parameterized Prompt"),
        ("tut03_p2", "Program 3.2: Multi-Stage Sequential"),
        ("tut03_p3", "Program 3.3: Quantitative Empirical"),
        ("tut04", "TUTORIAL 04: INTERACTIVE LLM CHATBOT"),
        ("tut04_p1", "Program 4.1: Stateful Chat Engine"),
        ("tut04_p2", "Program 4.2: Multi-Turn Conversation"),
        ("tut04_p3", "Program 4.3: Streamlit Interactive"),
        ("tut05", "TUTORIAL 05: SEMANTIC SEARCH"),
        ("tut05_p1", "Program 5.1: Lexical TF-IDF"),
        ("tut05_p2", "Program 5.2: Dense Vector Indexing"),
        ("tut05_p3", "Program 5.3: ChromaDB Persistent"),
        ("tut06", "TUTORIAL 06: PRODUCTION PDF-BASED RAG"),
        ("tut06_p1", "Program 6.1: Multi-Page PDF Extraction"),
        ("tut06_p2", "Program 6.2: Vector Embedding & FAISS"),
        ("tut06_p3", "Program 6.3: Grounded Answer Synthesis"),
        ("tut07", "TUTORIAL 07: RAG EVALUATION"),
        ("tut07_p1", "Program 7.1: SentenceTransformer Retrieval"),
        ("tut07_p2", "Program 7.2: Standard In-Domain MRR"),
        ("tut07_p3", "Program 7.3: Sentence-Level Semantic"),
        ("tut08", "TUTORIAL 08: AUTONOMOUS AI AGENT"),
        ("tut08_p1", "Program 8.1: Tool Definitions"),
        ("tut08_p2", "Program 8.2: Modern LangChain Tool"),
        ("tut08_p3", "Program 8.3: Transparent Deterministic"),
        ("tut09", "TUTORIAL 09: MULTI-AGENT WORKFLOW"),
        ("tut09_p1", "Program 9.1: Specialized Micro-Agents"),
        ("tut09_p2", "Program 9.2: Coordinator Agent"),
        ("tut09_p3", "Program 9.3: FastAPI Production REST"),
        ("tut10", "TUTORIAL 10: INTEGRATED GENERATIVE AI"),
        ("tut10_p1", "Program 10.1: Sliding-Window Document"),
        ("tut10_p2", "Program 10.2: Master Coordinator"),
        ("tut10_p3", "Program 10.3: Fact-Checking Grounding"),
        ("sec_commands", "16. IMPORTANT COMMANDS AND EXECUTION GUIDE"),
        ("sec_outcomes", "17. OVERALL LEARNING OUTCOMES"),
        ("sec_conclusion", "18. FINAL ACADEMIC CONCLUSION")
    ]
    
    for page_idx in range(intro_page_idx, len(doc)):
        page_num = page_idx + 1
        text = doc[page_idx].get_text()
        for key, marker in targets:
            if key not in page_map and marker.lower() in text.lower():
                page_map[key] = page_num
                
    doc.close()
    print("Discovered exact page mappings for Table of Contents:")
    for k, v in sorted(page_map.items()):
        print(f"  {k:<16} -> Page {v}")
    return page_map

def stamp_headers_and_footers(input_pdf, output_pdf):
    """
    Stamps professional academic running headers and footers on pages 2..N
    using PyMuPDF vector text drawing, leaving page 1 (cover) pristine.
    """
    doc = fitz.open(input_pdf)
    total_pages = len(doc)
    print(f"Stamping headers & footers across {total_pages} pages...")

    header_text = "Generative & Agentic AI (GA & AA) — Laboratory Practical Record"
    footer_left = "Student: V S Rohith | USN: 4NI23AI001 | B.Tech CSE (AI & ML) | National Institute of Engineering, Mysuru"
    
    for page_idx in range(1, total_pages): # Skip page 0 (Cover)
        page = doc[page_idx]
        page_num = page_idx + 1
        rect = page.rect # 595.32 x 841.92 pt (A4)
        
        # Header (Top margin: ~35 pt)
        page.insert_text(
            fitz.Point(42, 32),
            header_text,
            fontsize=7.5,
            fontname="helv",
            color=(0.35, 0.40, 0.48)
        )
        # Header subtle divider rule
        page.draw_line(
            fitz.Point(42, 38),
            fitz.Point(rect.width - 42, 38),
            color=(0.82, 0.85, 0.90),
            width=0.75
        )
        
        # Footer subtle divider rule
        page.draw_line(
            fitz.Point(42, rect.height - 38),
            fitz.Point(rect.width - 42, rect.height - 38),
            color=(0.82, 0.85, 0.90),
            width=0.75
        )
        
        # Footer Left (Student metadata)
        page.insert_text(
            fitz.Point(42, rect.height - 26),
            footer_left,
            fontsize=7.2,
            fontname="helv",
            color=(0.40, 0.45, 0.52)
        )
        
        # Footer Right (Page X of Y)
        footer_right = f"Page {page_num} of {total_pages}"
        text_width = fitz.get_text_length(footer_right, fontname="helv", fontsize=7.5)
        page.insert_text(
            fitz.Point(rect.width - 42 - text_width, rect.height - 26),
            footer_right,
            fontsize=7.5,
            fontname="helv",
            color=(0.15, 0.38, 0.92) # Bold Academic Blue
        )

    # Save to destination paths
    os.makedirs(os.path.dirname(FINAL_PDF_REPO), exist_ok=True)
    os.makedirs(os.path.dirname(FINAL_PDF_BRAIN), exist_ok=True)
    
    doc.save(FINAL_PDF_REPO)
    doc.save(FINAL_PDF_SCRATCH)
    doc.save(FINAL_PDF_BRAIN)
    doc.close()
    
    print(f"\n==================================================================")
    print(f"SUCCESSFULLY PUBLISHED FINAL ACADEMIC PRACTICAL RECORD PDF!")
    print(f"==================================================================")
    print(f"1. Repository Path: {FINAL_PDF_REPO} ({os.path.getsize(FINAL_PDF_REPO)} bytes)")
    print(f"2. Scratch Path   : {FINAL_PDF_SCRATCH}")
    print(f"3. Brain Path     : {FINAL_PDF_BRAIN}")
    print(f"4. Total Pages    : {total_pages}")
    print(f"==================================================================")
    return total_pages

def build_complete_pdf():
    print("=== PASS 1: GENERATING PRELIMINARY DOCUMENT FOR PAGE DISCOVERY ===")
    html_pass1 = assemble_html(page_map=None)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_pass1)
    render_html_to_pdf(HTML_PATH, TEMP_PDF_PATH)
    
    print("\n=== PASS 2: EXTRACTING EXACT PAGE NUMBERS & UPDATING TOC ===")
    page_map = discover_page_numbers(TEMP_PDF_PATH)
    
    html_pass2 = assemble_html(page_map=page_map)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html_pass2)
    render_html_to_pdf(HTML_PATH, TEMP_PDF_PATH)
    
    print("\n=== PASS 3: STAMPING RUNNING HEADERS, FOOTERS & FINALIZING PDF ===")
    total_pages = stamp_headers_and_footers(TEMP_PDF_PATH, FINAL_PDF_REPO)
    return total_pages

if __name__ == "__main__":
    build_complete_pdf()
