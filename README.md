# RAG-Based College Dataset Chatbot

A Retrieval-Augmented Generation chatbot that answers questions using only a supplied college FAQ dataset. If the retrieved dataset context does not contain enough information, it returns:

> I could not find this information in the provided dataset.

## Technology stack

- Python
- Pandas
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS (vector similarity search)
- Groq API (LLM generation)
- Streamlit

## Project structure

```text
rag_dataset_chatbot/
├── app.py
├── rag_engine.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── college_faq.csv
└── test_report.md
```

## Setup (Windows)

Use Python 3.11.

1. Open Command Prompt or the VS Code terminal in this project folder.
2. Create and activate a virtual environment:

   ```bash
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Create a Groq API key from the Groq developer console.
5. Copy `.env.example` to `.env` and replace the placeholder with your key:

   ```text
   GROQ_API_KEY=your_real_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```

   Never upload `.env` or expose your API key on GitHub.

6. Run the chatbot:

   ```bash
   streamlit run app.py
   ```

The first run downloads the Sentence Transformers embedding model. An internet connection is required for this initial download and for Groq API calls.

## How it works

1. Pandas loads the CSV and removes rows with missing required fields and duplicate question-answer pairs.
2. Each FAQ row is converted into a searchable text document.
3. Sentence Transformers converts the documents into normalized numerical embeddings.
4. FAISS stores the embeddings and searches for the most similar records for a user query.
5. The retrieved records and user question are sent to the Groq chat-completion API.
6. The prompt instructs the LLM to use only retrieved context and return the required refusal sentence when the context is insufficient.
7. Streamlit displays the answer and retrieved source records.

## System architecture

The chatbot follows a Retrieval-Augmented Generation (RAG) pipeline:

1. **Data ingestion:** Load and preprocess the college FAQ dataset using Pandas.
2. **Embedding generation:** Convert FAQ documents into vector embeddings using Sentence Transformers.
3. **Vector storage:** Store embeddings in a FAISS index for efficient similarity search.
4. **Information retrieval:** Retrieve the top 3 most relevant records for each user query.
5. **Answer generation:** Use the Groq API to generate an answer based only on the retrieved context.
6. **Grounded response:** Display the answer, retrieved source records and similarity scores, or return the predefined refusal message when sufficient information is unavailable.

## Important implementation note

The similarity threshold is a configurable safeguard, not a mathematical guarantee against hallucinations. Test it with in-dataset, paraphrased, ambiguous, and out-of-dataset questions. Review the retrieved records and actual model answers before submission.

## Customizing the dataset

Replace `data/college_faq.csv` with your own CSV while retaining at least the `question` and `answer` columns. Optional columns are `category` and `keywords`.

After changing the dataset, restart the Streamlit app so the embeddings and FAISS index are rebuilt.

## Screenshots for submission

Capture:
1. The chatbot landing page.
2. A question answered using dataset information, with retrieved sources expanded.
3. An out-of-dataset question showing the refusal response.

## Deliverables checklist

- [x] Source dataset
- [x] Python source code
- [x] requirements.txt
- [x] README setup/run instructions
- [ ] Screenshots of the running chatbot
- [x] Test report with 10 executed test cases
