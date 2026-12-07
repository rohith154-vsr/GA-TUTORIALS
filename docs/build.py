"""
Master PDF Compiler and Publisher for GA-TUTORIALS Practical Laboratory Record
Generates docs/GA_TUTORIALS_COMPLETE_PRACTICAL_RECORD.pdf using Microsoft Edge headless print.
"""

import os
import sys
import subprocess
import tempfile
import time
import pymupdf

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
if DOCS_DIR not in sys.path:
    sys.path.insert(0, DOCS_DIR)

from styles import CSS_STYLES
from cover import get_cover_html, get_toc_html, get_intro_and_setup_html
from tut01_to_05 import get_tut01_to_05_html
from tut06_to_10 import get_tut06_to_10_html
from conclusion import get_conclusion_html

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FINAL_PDF_REPO = os.path.join(DOCS_DIR, "GA_TUTORIALS_COMPLETE_PRACTICAL_RECORD.pdf")


def assemble_html(page_map=None):
    cover = get_cover_html()
    toc = get_toc_html(page_map)
    intro_setup = get_intro_and_setup_html()
    tut01_05 = get_tut01_to_05_html()
    tut06_10 = get_tut06_to_10_html()
    conclusion = get_conclusion_html()

    return f"""<!DOCTYPE html>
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


def render_html_to_pdf(html_path, pdf_path):
    url = "file:///" + html_path.replace("\\", "/")
    with tempfile.TemporaryDirectory() as profile_dir:
        cmd = [
            EDGE_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path}",
            url,
        ]
        subprocess.run(cmd, check=True)
    time.sleep(1.5)
    assert os.path.exists(pdf_path), f"Failed to generate PDF at {pdf_path}"


def discover_page_numbers(pdf_path):
    """Scans the generated PDF to map exact page numbers for the Table of Contents."""
    doc = pymupdf.open(pdf_path)
    intro_page_idx = 0
    for idx in range(len(doc)):
        txt = doc[idx].get_text()
        if "1. INTRODUCTION TO GENERATIVE AND AGENTIC AI" in txt and "TABLE OF CONTENTS" not in txt:
            intro_page_idx = idx
            break

    page_map = {}
    targets = [
        ("sec_intro", "1. INTRODUCTION TO GENERATIVE AND AGENTIC AI"),
        ("sec_reqs", "2. SOFTWARE AND HARDWARE REQUIREMENTS"),
        ("sec_setup", "3. INSTALLATION AND ENVIRONMENT SETUP"),
        ("tut01", "TUTORIAL 01: OPEN-SOURCE LLMs"),
        ("tut01_p1", "Program 1.1:"),
        ("tut01_p2", "Program 1.2:"),
        ("tut01_p3", "Program 1.3:"),
        ("tut02", "TUTORIAL 02: TOKENIZATION"),
        ("tut02_p1", "Program 2.1:"),
        ("tut02_p2", "Program 2.2:"),
        ("tut02_p3", "Program 2.3:"),
        ("tut03", "TUTORIAL 03: PROMPT ENGINEERING"),
        ("tut03_p1", "Program 3.1:"),
        ("tut03_p2", "Program 3.2:"),
        ("tut03_p3", "Program 3.3:"),
        ("tut04", "TUTORIAL 04: INTERACTIVE LLM CHATBOT"),
        ("tut04_p1", "Program 4.1:"),
        ("tut04_p2", "Program 4.2:"),
        ("tut04_p3", "Program 4.3:"),
        ("tut05", "TUTORIAL 05: SEMANTIC SEARCH"),
        ("tut05_p1", "Program 5.1:"),
        ("tut05_p2", "Program 5.2:"),
        ("tut05_p3", "Program 5.3:"),
        ("tut06", "TUTORIAL 06: PRODUCTION PDF-BASED RAG"),
        ("tut06_p1", "Program 6.1:"),
        ("tut06_p2", "Program 6.2:"),
        ("tut06_p3", "Program 6.3:"),
        ("tut07", "TUTORIAL 07: RAG EVALUATION"),
        ("tut07_p1", "Program 7.1:"),
        ("tut07_p2", "Program 7.2:"),
        ("tut07_p3", "Program 7.3:"),
        ("tut08", "TUTORIAL 08: AUTONOMOUS AI AGENT"),
        ("tut08_p1", "Program 8.1:"),
        ("tut08_p2", "Program 8.2:"),
        ("tut08_p3", "Program 8.3:"),
        ("tut09", "TUTORIAL 09: MULTI-AGENT WORKFLOW"),
        ("tut09_p1", "Program 9.1:"),
        ("tut09_p2", "Program 9.2:"),
        ("tut09_p3", "Program 9.3:"),
        ("tut10", "TUTORIAL 10: INTEGRATED GENERATIVE AI"),
        ("tut10_p1", "Program 10.1:"),
        ("tut10_p2", "Program 10.2:"),
        ("tut10_p3", "Program 10.3:"),
        ("sec_commands", "16. IMPORTANT COMMANDS AND EXECUTION GUIDE"),
        ("sec_outcomes", "17. OVERALL LEARNING OUTCOMES"),
        ("sec_conclusion", "18. FINAL ACADEMIC CONCLUSION"),
    ]

    for page_idx in range(intro_page_idx, len(doc)):
        page_num = page_idx + 1
        text = doc[page_idx].get_text()
        for key, marker in targets:
            if key not in page_map and marker.lower() in text.lower():
                page_map[key] = page_num

    doc.close()
    return page_map


def stamp_headers_and_footers(input_pdf, output_pdf):
    """Stamps running academic headers and footers on pages 2..N leaving cover page clean."""
    doc = pymupdf.open(input_pdf)
    total_pages = len(doc)
    header_text = "Generative & Agentic AI (GA & AA) — Laboratory Practical Record"
    footer_left = "V S ROHITH | USN: 4NI23CI117 | 7TH SEM, AIML 'B' SEC | BE CSE AIML | NIE MYSURU"

    for page_idx in range(1, total_pages):
        page = doc[page_idx]
        page_num = page_idx + 1
        rect = page.rect

        page.insert_text(
            pymupdf.Point(42, 32),
            header_text,
            fontsize=7.5,
            fontname="helv",
            color=(0.35, 0.40, 0.48),
        )
        page.draw_line(
            pymupdf.Point(42, 38),
            pymupdf.Point(rect.width - 42, 38),
            color=(0.82, 0.85, 0.90),
            width=0.75,
        )
        page.draw_line(
            pymupdf.Point(42, rect.height - 38),
            pymupdf.Point(rect.width - 42, rect.height - 38),
            color=(0.82, 0.85, 0.90),
            width=0.75,
        )
        page.insert_text(
            pymupdf.Point(42, rect.height - 26),
            footer_left,
            fontsize=7.2,
            fontname="helv",
            color=(0.40, 0.45, 0.52),
        )
        footer_right = f"Page {page_num} of {total_pages}"
        text_width = pymupdf.get_text_length(footer_right, fontname="helv", fontsize=7.5)
        page.insert_text(
            pymupdf.Point(rect.width - 42 - text_width, rect.height - 26),
            footer_right,
            fontsize=7.5,
            fontname="helv",
            color=(0.15, 0.38, 0.92),
        )

    doc.save(output_pdf)
    doc.close()
    print(f"Published: {output_pdf} ({total_pages} pages, {os.path.getsize(output_pdf)} bytes)")
    return total_pages


def build_complete_pdf():
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = os.path.join(tmpdir, "practical_record.html")
        temp_pdf = os.path.join(tmpdir, "temp_record.pdf")

        with open(html_path, "w", encoding="utf-8") as f:
            f.write(assemble_html(page_map=None))
        render_html_to_pdf(html_path, temp_pdf)

        page_map = discover_page_numbers(temp_pdf)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(assemble_html(page_map=page_map))
        render_html_to_pdf(html_path, temp_pdf)

        return stamp_headers_and_footers(temp_pdf, FINAL_PDF_REPO)


if __name__ == "__main__":
    build_complete_pdf()
