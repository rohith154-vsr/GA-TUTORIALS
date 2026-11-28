"""
Academic CSS Stylesheet for GA-TUTORIALS Practical Laboratory Record PDF
"""

CSS_STYLES = """
@page {
    size: A4 portrait;
    margin: 18mm 15mm 18mm 15mm;
}

@page :first {
    margin: 0;
}

* {
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
}

body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    color: #1a202c;
    background-color: #ffffff;
    line-height: 1.5;
    font-size: 9.5pt;
    margin: 0;
    padding: 0;
}

/* Page Break Controls */
.page-break {
    page-break-before: always;
}

.avoid-break {
    page-break-inside: avoid;
}

/* Cover Page */
.cover-container {
    box-sizing: border-box;
    height: 250mm;
    padding: 22mm 20mm 18mm 20mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
    border: 3px double #1a365d;
    margin: 12mm auto;
    background: #ffffff;
    page-break-after: always;
}

.cover-header .inst-name {
    font-size: 16pt;
    font-weight: 800;
    color: #1a365d;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 4px;
}

.cover-header .dept-name {
    font-size: 11pt;
    font-weight: 600;
    color: #4a5568;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 15px;
}

.cover-header .divider {
    width: 60%;
    height: 2px;
    background: #2b6cb0;
    margin: 10px auto;
}

.cover-title-box {
    margin: 30px 0;
}

.cover-title-box .course-code {
    font-size: 12pt;
    font-weight: 700;
    color: #2b6cb0;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.cover-title-box .main-title {
    font-size: 24pt;
    font-weight: 900;
    color: #0f172a;
    line-height: 1.25;
    margin: 10px 0;
    letter-spacing: -0.5px;
}

.cover-title-box .subtitle {
    font-size: 13pt;
    font-weight: 600;
    color: #334155;
    margin-top: 10px;
    letter-spacing: 0.5px;
}

.cover-title-box .repo-badge {
    display: inline-block;
    margin-top: 15px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    color: #0f172a;
    font-family: "Consolas", monospace;
    font-size: 9pt;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 600;
}

.cover-meta {
    margin-top: 25px;
    display: flex;
    justify-content: space-around;
    text-align: left;
    font-size: 10pt;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 16px 20px;
}

.cover-meta .meta-col {
    flex: 1;
}

.cover-meta .meta-label {
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 4px;
}

.cover-meta .meta-val {
    color: #475569;
    margin-bottom: 8px;
}

.cover-footer {
    font-size: 9pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 12px;
}

/* Headings */
h1.section-h1 {
    font-size: 16pt;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #1e3a8a;
    padding-bottom: 6px;
    margin-top: 24px;
    margin-bottom: 12px;
    letter-spacing: -0.3px;
}

h2.tutorial-h2 {
    font-size: 14pt;
    font-weight: 800;
    color: #1e3a8a;
    border-bottom: 1.5px solid #3b82f6;
    padding-bottom: 4px;
    margin-top: 20px;
    margin-bottom: 10px;
}

h3.program-h3 {
    font-size: 11pt;
    font-weight: 700;
    color: #0f172a;
    background: #f1f5f9;
    border-left: 4px solid #2563eb;
    padding: 6px 12px;
    margin-top: 14px;
    margin-bottom: 8px;
    border-radius: 2px;
}

h4.sub-h4 {
    font-size: 9.5pt;
    font-weight: 700;
    color: #334155;
    margin-top: 10px;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}

p {
    margin-top: 0;
    margin-bottom: 8px;
}

/* Meta Callout Box */
.meta-callout {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #3b82f6;
    border-radius: 4px;
    padding: 8px 12px;
    margin-bottom: 12px;
    font-size: 9pt;
}

.meta-callout strong {
    color: #1e293b;
}

/* Code & Output Blocks */
.file-tag {
    display: inline-block;
    background: #e2e8f0;
    color: #334155;
    font-family: "Consolas", monospace;
    font-size: 7.5pt;
    padding: 2px 6px;
    border-radius: 3px;
    margin-bottom: 3px;
    font-weight: bold;
}

.code-container {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 8px 12px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.8pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 4px 0 8px 0;
    color: #0f172a;
}

.input-container {
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 3.5px solid #3b82f6;
    border-radius: 3px;
    padding: 5px 10px;
    font-family: "Consolas", monospace;
    font-size: 8pt;
    margin: 4px 0 6px 0;
    color: #1d4ed8;
    font-weight: 600;
}

.output-container {
    background-color: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 3.5px solid #16a34a;
    border-radius: 3px;
    padding: 8px 12px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.8pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 4px 0 8px 0;
    color: #14532d;
}

.output-container.terminal {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-left: 3.5px solid #38bdf8;
    color: #f8fafc;
}

/* Concepts & Explanations */
.concept-box {
    background: #fffbeb;
    border: 1px solid #fef3c7;
    border-left: 3.5px solid #d97706;
    border-radius: 3px;
    padding: 6px 10px;
    margin: 6px 0 10px 0;
    font-size: 8.8pt;
}

.explanation-text {
    font-size: 9pt;
    color: #334155;
    line-height: 1.45;
    margin-bottom: 6px;
}

/* Tables */
table.academic-table {
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 14px 0;
    font-size: 8.5pt;
}

table.academic-table th {
    background-color: #1e293b;
    color: #ffffff;
    font-weight: 700;
    padding: 6px 8px;
    border: 1px solid #1e293b;
    text-align: left;
}

table.academic-table td {
    padding: 5px 8px;
    border: 1px solid #e2e8f0;
    vertical-align: top;
}

table.academic-table tr:nth-child(even) {
    background-color: #f8fafc;
}

/* Diagrams */
.diagram-box {
    text-align: center;
    margin: 12px 0 16px 0;
    page-break-inside: avoid;
}

.diagram-box img, .diagram-box svg {
    max-width: 96%;
    height: auto;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 5px;
    background: #ffffff;
}

.diagram-caption {
    font-size: 8.2pt;
    font-style: italic;
    color: #475569;
    margin-top: 4px;
    text-align: center;
}

/* TOC */
.toc-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 15px;
    font-size: 9.5pt;
}

.toc-table td {
    padding: 5px 4px;
    border-bottom: 1px dotted #cbd5e1;
}

.toc-table tr.main-entry td {
    font-weight: 700;
    color: #0f172a;
    padding-top: 8px;
    border-bottom: 1px solid #94a3b8;
}

.toc-table tr.sub-entry td.title {
    padding-left: 20px;
    color: #334155;
    font-size: 9pt;
}

.toc-table td.page {
    text-align: right;
    font-weight: 600;
    color: #2563eb;
    width: 45px;
}

/* Badges */
.badge-tag {
    display: inline-block;
    padding: 1px 6px;
    font-size: 7.5pt;
    font-weight: 600;
    border-radius: 3px;
    margin-right: 4px;
}
.badge-blue { background: #dbeafe; color: #1e40af; }
.badge-green { background: #dcfce7; color: #166534; }
.badge-amber { background: #fef3c7; color: #92400e; }
"""
