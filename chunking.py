import os
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

def get_markdown_files(directory_path="markdown_output"):
    """Get all markdown files in the specified directory."""
    md_files = []
    if os.path.exists(directory_path):
        for f in os.listdir(directory_path):
            if f.endswith(".md"):
                md_files.append(os.path.join(directory_path, f))
    return sorted(md_files)

def chunk_markdown_files(filepaths):
    """
    Chunks a list of markdown files using Langchain's semantic markdown header splitter,
    followed by a recursive character text splitter for long sections.
    """
    # Define the headers we want to split on. 
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
        ("#####", "Header 5"),
    ]

    # 1. Semantic Splitting
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False # Keep headers in the text for context
    )
    
    # 2. Sub-chunking for sections that are too long
    # We use RecursiveCharacterTextSplitter to break down massive sections.
    # Chunk size is in characters.
    chunk_size = 1200 
    chunk_overlap = 200
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    all_splits = []
    
    for filepath in filepaths:
        print(f"Processing {filepath}...")
        with open(filepath, "r", encoding="utf-8") as f:
            markdown_text = f.read()

        # Split semantically by headers
        md_header_splits = markdown_splitter.split_text(markdown_text)
        
        # Add a source metadata field so we know which file the chunk came from
        for split in md_header_splits:
            split.metadata["source"] = filepath
            
        # Sub-chunk the header splits to ensure no chunk exceeds max token/char limits
        final_splits = text_splitter.split_documents(md_header_splits)
        all_splits.extend(final_splits)
        
        print(f"  -> Created {len(final_splits)} chunks.")

    print(f"\nTotal chunks across all files: {len(all_splits)}")
    return all_splits

if __name__ == "__main__":
    # Test the chunking strategy
    files = get_markdown_files()
    if not files:
        print("No markdown files found in 'markdown_output/'")
    else:
        chunks = chunk_markdown_files(files)
        
        print("\n--- Example Chunk ---")
        if chunks:
            example = chunks[5] if len(chunks) > 5 else chunks[0]
            print(f"Metadata: {example.metadata}")
            print(f"Content Length: {len(example.page_content)} characters")
            print("Content Preview:")
            print("-" * 40)
            print(example.page_content[:300] + "..." if len(example.page_content) > 300 else example.page_content)
            print("-" * 40)
