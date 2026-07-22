import fitz  # PyMuPDF
import os
import re

# Keywords that indicate a section is "fluff" and should be skipped.
EXCLUDE_KEYWORDS = [
    "cover", "title page", "copyright", "editorial", "acknowledgment", "acknowledgement",
    "dedication", "preface", "about the book", "index", "appendix", "references", "bibliography"
]

def is_fluff(title):
    title_lower = title.lower()
    for keyword in EXCLUDE_KEYWORDS:
        if keyword in title_lower:
            return True
    return False

def clean_filename(title):
    # Remove invalid characters for filenames
    clean = re.sub(r'[^a-zA-Z0-9\s-]', '', title)
    return clean.strip().replace(' ', '_')

def split_pdf_by_toc(pdf_path, output_dir):
    print(f"\nProcessing: {pdf_path}")
    doc = fitz.open(pdf_path)
    toc = doc.get_toc()
    
    if not toc:
        print(f"Warning: No Table of Contents found in {pdf_path}. Cannot split automatically.")
        return

    # Extract only Level 1 entries for splitting (major chapters/sections)
    level_1_entries = [entry for entry in toc if entry[0] == 1]
    
    if not level_1_entries:
        print("No Level 1 entries found. Falling back to all entries.")
        level_1_entries = toc

    total_pages = len(doc)
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    
    for i, entry in enumerate(level_1_entries):
        lvl, title, start_page = entry
        
        # Determine the end page of this section
        if i < len(level_1_entries) - 1:
            # The section ends where the next Level 1 section begins
            end_page = level_1_entries[i+1][2] - 1
        else:
            # The last section goes to the end of the document
            end_page = total_pages
            
        # PyMuPDF page numbers are 0-indexed internally, but TOC is usually 1-indexed
        start_idx = start_page - 1
        end_idx = end_page - 1
        
        if is_fluff(title):
            print(f"Skipping fluff: '{title}' (Pages {start_page}-{end_page})")
            continue
            
        print(f"Extracting chapter: '{title}' (Pages {start_page}-{end_page})")
        
        # Create a new PDF for this section
        chapter_doc = fitz.open()
        chapter_doc.insert_pdf(doc, from_page=start_idx, to_page=end_idx)
        
        safe_title = clean_filename(title)
        output_filename = f"{base_name}_{i+1:02d}_{safe_title}.pdf"
        output_filepath = os.path.join(output_dir, output_filename)
        
        chapter_doc.save(output_filepath)
        chapter_doc.close()

if __name__ == "__main__":
    input_dir = "pdf_data"
    output_dir = "split_pdfs"
    
    # Process all PDFs in the pdf_data directory
    for filename in os.listdir(input_dir):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(input_dir, filename)
            split_pdf_by_toc(pdf_path, output_dir)
            
    print("\nPDF splitting complete!")
