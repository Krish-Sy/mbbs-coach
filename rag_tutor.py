import torch
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    print("="*50)
    print("INITIALIZING MBBS COACH RAG SYSTEM")
    print("="*50)

    # 1. Load the database
    print("\n1. Connecting to local vector database...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    
    # We retrieve the top 3 most relevant chunks
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # 2. Load the LLM
    print("\n2. Loading Qwen 2.5 3B Instruct model...")
    print("   (The 7B model exceeded your Mac's memory limits, so we are using the highly-capable 3B!)")
    
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    
    # Automatically use Apple Silicon GPU (mps) if available, otherwise CPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"   Using device: {device.upper()}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # We load in float16 to significantly reduce RAM usage (halves the memory footprint)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        device_map=device
    )
    
    # Create the text-generation pipeline
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=512,       # Max length of the coach's response
        temperature=0.1,          # Very low temperature for highly accurate, factual responses
        repetition_penalty=1.1,
        return_full_text=False    # Prevents it from repeating the prompt
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    # 3. Create the Prompt
    print("\n3. Constructing Medical Tutor Prompt...")
    prompt_template = """<|im_start|>system
You are an expert MBBS Coach and Medical Tutor. 
You are helping a medical student understand anatomy and physiology.
Use ONLY the provided context from the textbook to answer the question. 
If the answer is not contained in the context, politely say that you don't have that information in your textbook.
Do not make up medical facts. Be clear, educational, and professional.
<|im_end|>
<|im_start|>user
Context:
{context}

Question: {input}
<|im_end|>
<|im_start|>assistant
"""
    prompt = PromptTemplate.from_template(prompt_template)

    # 4. Create the Chain using LCEL
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 5. Execute a query
    print("\n" + "="*50)
    print("MBBS COACH IS READY!")
    print("="*50)
    
    # You can change this question to test different medical concepts!
    question = "Describe the components and function of the pulmonary circulation."
    
    print(f"\nStudent Question: {question}\n")
    print("Retrieving context from textbook and thinking...\n")
    
    # In pure LCEL, we pass the string directly when using RunnablePassthrough
    response = rag_chain.invoke(question)
    
    print("MBBS Coach:\n")
    print(response)

if __name__ == "__main__":
    main()
