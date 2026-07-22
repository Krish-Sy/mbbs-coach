import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

# Initialize the Gemini client
client = genai.Client(api_key=API_KEY)

def process_markdown_files():
    md_dir = "markdown_output"
    images_dir = os.path.join(md_dir, "images")
    
    if not os.path.exists(md_dir):
        print(f"Directory {md_dir} does not exist.")
        return
        
    md_files = sorted([f for f in os.listdir(md_dir) if f.endswith(".md")])
    
    # Regex to find standard markdown images pointing to the images folder
    img_regex = re.compile(r"!\[.*?\]\((images/.*?\.png)\)")
    
    total_processed = 0
    
    print("Starting VLM diagram processing... (Rate limited for Free Tier)")
    
    for md_file in md_files:
        filepath = os.path.join(md_dir, md_file)
        
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        new_lines = []
        changed = False
        i = 0
        
        while i < len(lines):
            line = lines[i]
            new_lines.append(line)
            
            match = img_regex.search(line)
            if match:
                img_rel_path = match.group(1)
                img_abs_path = os.path.join(md_dir, img_rel_path)
                
                # Look ahead to see if we already processed this image
                already_processed = False
                if i + 1 < len(lines) and "> **VLM Description:**" in lines[i+1]:
                    already_processed = True
                elif i + 2 < len(lines) and "> **VLM Description:**" in lines[i+2]:
                    already_processed = True
                    
                if not already_processed and os.path.exists(img_abs_path):
                    print(f"Processing {img_rel_path} in {md_file}...")
                    
                    retries = 3
                    while retries > 0:
                        try:
                            # Upload file using the new Files API
                            gemini_file = client.files.upload(file=img_abs_path)
                            
                            prompt = (
                                "You are an expert medical professor. Describe this medical diagram, chart, or table in extreme detail. "
                                "Include all anatomical labels, structures, and their relationships. "
                                "If there is tabular data, strictly format it as a markdown table."
                            )
                            
                            response = client.models.generate_content(
                                model="gemini-3.5-flash",
                                contents=[gemini_file, prompt]
                            )
                            
                            # Format the response as a markdown blockquote
                            desc = response.text.strip().replace("\n", "\n> ")
                            
                            new_lines.append(f"\n> **VLM Description:**\n> {desc}\n\n")
                            changed = True
                            total_processed += 1
                            
                            # Save incrementally so we don't lose progress if script is stopped prematurely
                            with open(filepath, "w", encoding="utf-8") as f_out:
                                f_out.writelines(new_lines + lines[i+1:])
                            
                            
                            # Wait to respect the 15 RPM free tier limit (60s / 15 = 4s, we use 4.2 to be safe)
                            print("Waiting 4.2 seconds for rate limit...")
                            time.sleep(4.2)
                            break # Success, break out of retry loop
                            
                        except APIError as e:
                            if "429" in str(e): # Rate limit hit
                                print(f"Rate limit hit! Error: {e}")
                                print("Sleeping for 60 seconds before retrying...")
                                time.sleep(60)
                                retries -= 1
                                if retries == 0:
                                    print("Max retries hit for this image, skipping.")
                            else:
                                print(f"API Error processing {img_rel_path}: {e}")
                                break # Don't retry on other API errors
                        except Exception as e:
                            print(f"Error processing {img_rel_path}: {e}")
                            break # Don't retry on non-API errors
            i += 1
            
        # Save incrementally so we don't lose progress if script is stopped
        if changed:
            with open(filepath, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(f"Saved updates to {md_file}")

    print(f"\nProcessing complete! Successfully described {total_processed} new images.")

if __name__ == "__main__":
    process_markdown_files()
