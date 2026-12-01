# 🧾 AI-Powered Invoice Analyzer Using RAG

An intelligent invoice processing application built using Python, Streamlit, Retrieval-Augmented Generation (RAG), FAISS, Hugging Face embeddings and Groq LLM.

<img width="1536" height="1024" alt="AI-Powered Invoice Analyzer Showcase" src="https://github.com/user-attachments/assets/35bda011-5c77-4d7c-b1c5-701e0317f678" />


##  Features

- Upload and process PDF invoices.
- Extract invoice text using PyMuPDF.
- Generate text chunks for document processing.
- Create semantic embeddings using Hugging Face.
- Store and retrieve document vectors using FAISS.
- Ask natural-language questions about invoices using RAG.
- Extract structured invoice information using Groq.
- Display invoice details and financial breakdown.
- Validate invoice calculations and identify inconsistencies.

##  Technology Stack

- Python
- Streamlit
- LangChain
- Groq API
- FAISS
- Hugging Face Sentence Transformers
- PyMuPDF

##  Installation

1. Clone the repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Navigate to the project directory:

   ```bash
   cd AI-Powered-Invoice-Analyzer
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the environment:

   ```bash
   venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Create a `.env` file in the project root:

   ```env
   GROQ_API_KEY=your_groq_api_key
   ```

7. Run the application:

   ```bash
   streamlit run app.py
   ```

##  How It Works

1. Upload an invoice PDF.
2. Extract text from the document.
3. Split text into manageable chunks.
4. Generate embeddings and store them in FAISS.
5. Retrieve relevant information using semantic search.
6. Generate answers using Groq.
7. Extract structured invoice data.
8. Validate invoice calculations and display results.

##  Security

Store API credentials in `.env`. Never commit API keys or sensitive credentials to GitHub.


