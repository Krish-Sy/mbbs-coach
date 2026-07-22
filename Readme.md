# MBBS Coach - Medical RAG System

MBBS Coach is a Retrieval-Augmented Generation (RAG) application designed to act as an AI medical tutor. It is built over comprehensive, textbook-level medical data (Anatomy, Biochemistry, and Physiology).

This project focuses on extremely high-quality data ingestion, ensuring complex medical tables and anatomical diagrams are semantically understood by the AI pipeline. The final RAG retrieval engine is designed to run locally using PyTorch, optimized for Apple Silicon (MPS) but fully production-ready for standard cloud deployments (CUDA).

---

## Architecture & Engineering Decisions



### 1. Document Chunking & Fluff Removal

**Decision:** Instead of converting 1000+ page PDFs blindly, we parsed the PDF metadata (Table of Contents) to intelligently chunk the textbooks into individual chapters.

- **Why?** This allowed us to programmatically filter out low-value "fluff" pages (Prefaces, Indexes, Acknowledgments, Copyright pages) that poison the vector database in standard RAG pipelines.
- **Tool:** PyMuPDF (`fitz`).
- **Script:** `split_pdfs.py` & `cleanup_pdfs.py`



### 2. PDF to Markdown Conversion

**Decision:** We converted the chapter-level PDFs into structured Markdown files rather than plain text.

- **Why?** Markdown inherently preserves structural semantics (Headers, lists) and is vastly superior at maintaining the formatting of dense medical tables. It also allows for clean embedding of image references.
- **Tool:** `PyMuPDF4LLM`.
- **Script:** `convert_to_md.py`



### 3. Vision-Language Model (VLM) for Medical Diagrams

**Decision:** Standard text-extraction ignores images, which are critical in medical education. We extracted all diagrams during the Markdown conversion and passed them through a frontier Vision Model to generate highly detailed textual descriptions.

- **Why a Frontier API (Gemini 3.5 Flash)?** While local 7B VLMs can run on any machine with decent gpus, medical diagrams require extreme precision. A small local model risks hallucinating anatomical structures. Additionally, processing 6,400+ images locally would take ~9 hours and thermal-throttle my laptop. Using an async API completes the task rapidly with high clinical accuracy.
- **Cost/Rate-Limit strategy:** We opted for the free tier, explicitly implementing rate-limiting (4.2 seconds between requests) in our Python script to stay under 15 Requests Per Minute (RPM). 
- **Result:** The generated text is injected back into the Markdown right beneath the image link as a blockquote (`> **VLM Description:** ...`), ensuring the RAG model can "search" the images via text.
- **Script:** `process_diagrams.py`



### 4. The Local Inference Engine

**Decision:** The runtime RAG application (vector DB, embedding, and text generation) is built locally using **PyTorch** and Hugging Face `transformers` rather than Apple-specific libraries like MLX.

- **Why?** While MLX is highly optimized for Mac, PyTorch is the undisputed industry standard. Writing the pipeline in PyTorch allows it to run hardware-accelerated on the Mac via `mps` (Metal Performance Shaders), while remaining 100% compatible with Nvidia GPUs (`cuda`) for future cloud deployment. This significantly enhances the project's value on a software engineering resume.



### 5. System Evaluation (Upcoming)

**Decision:** We plan to implement standard RAG evaluation frameworks to quantitatively measure the accuracy and helpfulness of the medical tutor.

- **Why?** In the medical domain, hallucination or failure to retrieve the right context is unacceptable. We intend to use standard frameworks like **Ragas** or **TruLens** or **LLM Judges** to evaluate:
  - **Context Precision & Recall:** Is the retriever finding the exact paragraphs needed to answer the medical query without pulling in irrelevant noise?
  - **Answer Relevance:** Does the final generated answer directly address the student's question?
  - **Faithfulness:** Is the LLM's answer strictly derived from the retrieved textbook context, ensuring zero medical hallucinations?
  - There are other metrics like **MRR (Mean Reciprocral Rank)** and **Recall @K** to evaluate the retrievals

---



## 📁 Project Structure

- `pdf_data/`: The original, raw, massive medical PDF textbooks.
- `split_pdfs/`: The intermediate outputs; textbooks broken down into clean, chapter-wise PDFs with "fluff" removed.
- `markdown_output/`: The final structured Markdown files ready for embedding.
- `markdown_output/images/`: Extracted charts, tables, and diagrams.
- `split_pdfs.py`: Script to analyze PDF TOC and chunk by chapter.
- `cleanup_pdfs.py`: Script to patch broken publisher metadata (e.g., merged Anatomy chapters) and delete redundant metadata PDFs.
- `convert_to_md.py`: Script utilizing `pymupdf4llm` to convert PDFs to Markdown and extract images.
- `process_diagrams.py`: Script that iterates over the `.md` files, calls the Gemini VLM API to describe extracted images, and injects the descriptions back into the text.
- `vectorize_chunks.py`: Generates chunks using Langchain text splitters and creates a local Chroma vector database using HuggingFace `BAAI/bge-large-en-v1.5` embeddings.
- `rag_tutor.py`: The main inference engine built with PyTorch, Transformers, and Langchain that loads the local vector DB and runs the `Qwen/Qwen2.5-3B-Instruct` model to answer student questions.

---



## Getting Started



### Prerequisites

- Python >= 3.12
- Recommended: Mac with Apple Silicon for MPS hardware acceleration, or a machine with an NVIDIA GPU (CUDA).
- An llm api key for processing medical diagrams.



### Installation

1. **Clone the repository:**
  ```bash
   git clone https://github.com/your-username/mbbs-coach.git
   cd mbbs-coach
  ```
2. **Set up a virtual environment:**
  This project uses `uv` for dependency management (indicated by `uv.lock`), but standard `pip` works as well.
3. **Configure Environment Variables:**
  Create a `.env` file in the root directory and add your Gemini API Key:

---



## Running the Pipeline

To build the RAG system from scratch, follow these steps in order:

### 1. Data Ingestion

Place your medical textbooks (PDFs) into the `pdf_data/` directory.

### 2. PDF Chunking and Cleanup

Analyze the PDF Table of Contents and split them into chapter-level PDFs, removing fluff (prefaces, indexes).

```bash
python split_pdfs.py
```



### 3. Markdown Conversion

Convert the chapter PDFs into structural Markdown and extract all diagrams.

```bash
python convert_to_md.py
```



### 4. Vision Model Processing

Pass the extracted diagrams to Gemini 3.5 Flash to generate highly detailed textual descriptions and inject them back into the Markdown files.

```bash
python process_diagrams.py
```



### 5. Vector Database Creation

Chunk the markdown files semantically and embed them into a local Chroma vector database.

```bash
python vectorize_chunks.py
```



### 6. Start the RAG Tutor

Run the main local inference engine to start asking medical questions!

```bash
python rag_tutor.py
```

---

