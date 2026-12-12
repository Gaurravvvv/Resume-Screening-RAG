Project Explanation: Easy Language with Technical Concepts

**What it is**
This project is an AI-powered chatbot designed to act as an assistant for hiring managers. It is a Proof of Concept (POC) that uses a Large Language Model (LLM) to read and understand resumes. Instead of just looking for exact keyword matches like older Applicant Tracking Systems (ATS), it actually understands the natural language in job descriptions and resumes to find the best candidates.

**How it works**
Think of it as a highly organized librarian with a super-fast search system, built using a framework called Retrieval-Augmented Generation (RAG):

1. **Data Ingestion (Filing the Resumes):** First, the system takes the resumes, chops them into smaller pieces called "chunks", and converts them into mathematical representations called "vectors" or "embeddings" (using `Sentence-Transformers`). It stores these vectors in a digital filing cabinet called a Vector Database (`FAISS`).
2. **Adaptive Query Routing (Understanding You):** When you type a message to the chatbot, a classifier (using `OpenAI` tools) figures out your intent. 
   - If you paste a job description, it triggers a `RAG Fusion` search. Behind the scenes, the AI generates a few smart sub-queries to dig through the FAISS database thoroughly.
   - If you just type a candidate's ID number, it bypasses the vector search and goes straight to that person's file in a `pandas` database.
3. **Small-to-Big Retrieval (Fetching Matches):** The system quickly scans the FAISS database for the best-matching text chunks based on semantic similarity. To make sure the AI doesn't miss the big picture, it maps those small chunks back to the original candidates and pulls the complete, full text for the top 5 resumes.
4. **Generation (Giving the Answer):** The chatbot's brain (the LLM generator) reads those top 5 full resumes as its "context" and generates a human-like response. It can summarize why a candidate is good or cross-compare two candidates for you.
5. **Conversational Memory:** The system remembers the last 10 chat messages. So, you can ask follow-up questions without having to repeat the whole story.

**Why it's useful**
- **Why use this instead of old software?** Old ATS software uses keyword-based methods. If a candidate wrote "Brand Promotion" instead of "Marketing", they might get skipped. LLMs understand semantic meaning (the actual context of words), so they don't miss great candidates just because of phrasing.
- **Why RAG and RAG Fusion?** LLMs can sometimes hallucinate (make things up). RAG fixes this by forcing the LLM to only read your specific retrieved resumes before it answers, keeping it strictly accurate. `RAG Fusion` is an advanced trick that breaks down a complex job description into multiple smaller searches, making the retrieval much more robust.

**Technologies Used**
- **OpenAI & LangChain:** The "brain" (LLM) of the chatbot and the underlying framework that connects all the reasoning steps.
- **FAISS:** The local Vector Database that stores the resumes so they can be searched incredibly fast.
- **Streamlit:** The tool used to build the interactive web interface (the chat window you see on your screen).
- **Pandas:** A tool for looking up structured data (like searching by an Applicant ID).
- **Sentence-Transformers:** The embedding model used to turn text into vectors.
- **PyPDF:** A tool used to extract raw text from PDF files.
