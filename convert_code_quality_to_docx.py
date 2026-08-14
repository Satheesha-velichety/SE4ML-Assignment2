#!/usr/bin/env python3
"""
Convert CODE_QUALITY_REPORT.md to Word (.docx) format
"""

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import re

def parse_markdown_to_docx(md_file, docx_file):
    """Convert Markdown file to Word document."""

    # Create document
    doc = Document()

    # Set up styles
    styles = doc.styles

    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        content = f.read()

    lines = content.split('\n')

    i = 0
    in_code_block = False
    code_block_lines = []
    in_table = False
    table_lines = []

    while i < len(lines):
        line = lines[i]

        # Handle code blocks
        if line.strip().startswith('```'):
            if not in_code_block:
                in_code_block = True
                code_block_lines = []
            else:
                # End of code block
                in_code_block = False
                if code_block_lines:
                    p = doc.add_paragraph('\n'.join(code_block_lines))
                    p.style = 'Normal'
                    # Format as code
                    for run in p.runs:
                        run.font.name = 'Courier New'
                        run.font.size = Pt(9)
                code_block_lines = []
            i += 1
            continue

        if in_code_block:
            code_block_lines.append(line)
            i += 1
            continue

        # Handle tables
        if line.strip().startswith('|') and not in_table:
            in_table = True
            table_lines = [line]
            i += 1
            continue

        if in_table:
            if line.strip().startswith('|'):
                table_lines.append(line)
                i += 1
                continue
            else:
                # End of table
                in_table = False
                if len(table_lines) > 2:  # Header + separator + at least one row
                    add_table_to_doc(doc, table_lines)
                table_lines = []
                continue

        # Handle headings
        if line.startswith('# '):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith('## '):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith('### '):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith('#### '):
            doc.add_heading(line[5:].strip(), level=4)

        # Handle horizontal rules
        elif line.strip() == '---':
            doc.add_paragraph('_' * 50)

        # Handle bullet lists
        elif line.strip().startswith('- ') or line.strip().startswith('* '):
            text = line.strip()[2:]
            # Handle bold and inline code
            text = process_inline_formatting(text)
            p = doc.add_paragraph(style='List Bullet')
            add_formatted_text(p, text)

        # Handle numbered lists
        elif re.match(r'^\d+\.\s', line.strip()):
            text = re.sub(r'^\d+\.\s', '', line.strip())
            text = process_inline_formatting(text)
            p = doc.add_paragraph(style='List Number')
            add_formatted_text(p, text)

        # Handle blockquotes
        elif line.strip().startswith('>'):
            text = line.strip()[1:].strip()
            p = doc.add_paragraph(text)
            p.paragraph_format.left_indent = Inches(0.5)

        # Handle regular paragraphs
        elif line.strip():
            text = process_inline_formatting(line.strip())
            p = doc.add_paragraph()
            add_formatted_text(p, text)

        # Handle empty lines
        else:
            if i > 0 and lines[i-1].strip():  # Add space only if previous line had content
                doc.add_paragraph()

        i += 1

    # Save document
    doc.save(docx_file)
    print(f"✓ Successfully converted {md_file} to {docx_file}")

def process_inline_formatting(text):
    """Process inline markdown formatting."""
    return text

def add_formatted_text(paragraph, text):
    """Add text to paragraph with formatting."""
    # Handle bold text (**text** or __text__)
    parts = re.split(r'(\*\*.*?\*\*|__.*?__|`.*?`|\[.*?\]\(.*?\)|✅)', text)

    for part in parts:
        if not part:
            continue

        if part.startswith('**') and part.endswith('**'):
            # Bold text
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('__') and part.endswith('__'):
            # Bold text
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('`') and part.endswith('`'):
            # Inline code
            run = paragraph.add_run(part[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(10)
        elif part.startswith('[') and '](' in part:
            # Links [text](url)
            match = re.match(r'\[(.*?)\]\((.*?)\)', part)
            if match:
                link_text = match.group(1)
                run = paragraph.add_run(link_text)
                run.font.color.rgb = RGBColor(0, 0, 255)
                run.underline = True
        elif part == '✅':
            run = paragraph.add_run(part)
        else:
            paragraph.add_run(part)

def add_table_to_doc(doc, table_lines):
    """Add a markdown table to the document."""
    # Parse table
    rows = []
    for line in table_lines:
        if line.strip().startswith('|--') or line.strip().startswith('|-'):
            continue  # Skip separator line
        cells = [cell.strip() for cell in line.split('|')[1:-1]]
        rows.append(cells)

    if not rows:
        return

    # Create table
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = 'Light Grid Accent 1'

    # Fill table
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            table_cell = table.rows[i].cells[j]
            # Process inline formatting
            p = table_cell.paragraphs[0]
            add_formatted_text(p, cell)
            if i == 0:  # Header row
                for run in p.runs:
                    run.bold = True

if __name__ == '__main__':
    md_file = 'CODE_QUALITY_REPORT.md'
    docx_file = 'Code_Quality_Report.docx'

    print(f"Converting {md_file} to Word format...")
    parse_markdown_to_docx(md_file, docx_file)
    print(f"\n✓ Conversion complete!")
    print(f"Output file: {docx_file}")
