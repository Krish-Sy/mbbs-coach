import os
import glob
import pymupdf4llm

def convert_all_pdfs_to_markdown():
    input_dir = "split_pdfs"
    output_dir = "markdown_output"
    images_dir = os.path.join(output_dir, "images")
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    
    pdf_files = sorted(glob.glob(os.path.join(input_dir, "*.pdf")))
    total = len(pdf_files)
    
    print(f"Found {total} PDF chapters to convert.")
    
    for idx, pdf_path in enumerate(pdf_files, 1):
        filename = os.path.basename(pdf_path)
        base_name = os.path.splitext(filename)[0]
        md_filepath = os.path.join(output_dir, f"{base_name}.md")
        
        if os.path.exists(md_filepath):
            print(f"[{idx}/{total}] Skipping {filename} - Markdown already exists.")
            continue
            
        print(f"[{idx}/{total}] Converting {filename} to Markdown...")
        
        try:
            # write_images=True extracts the images.
            # image_path="markdown_output/images" tells it where to save them.
            md_text = pymupdf4llm.to_markdown(
                doc=pdf_path,
                write_images=True,
                image_path=images_dir,
                image_format="png"
            )
            
            # The markdown will contain links like ![image](markdown_output/images/img.png)
            # We want them to be relative to the markdown file itself: ![image](images/img.png)
            md_text = md_text.replace("markdown_output/images/", "images/")
            md_text = md_text.replace("markdown_output\\images\\", "images/") # Windows safety
            
            with open(md_filepath, "w", encoding="utf-8") as f:
                f.write(md_text)
                
            print(f"  -> Saved {md_filepath}")
            
        except Exception as e:
            print(f"  -> Error converting {filename}: {e}")

if __name__ == "__main__":
    convert_all_pdfs_to_markdown()
    print("Conversion process completed!")
