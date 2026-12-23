# NotesGPT – Hybrid RAG-Based Question Answering System

NotesGPT is a Retrieval-Augmented Generation (RAG) application that allows users to ask questions from their academic notes and receive context-based answers with source page references.

## Features

- **PDF Ingestion:** Extracts text from PDF, TXT and Markdown files.
- **Text Chunking:** Splits documents into overlapping chunks for better retrieval.
- **Semantic Search:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to retrieve relevant content.
- **Hybrid Retrieval:** Combines semantic similarity and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **LLM-Based Answers:** Uses Llama 3.2 through Ollama to generate answers from retrieved context.
- **Source References:** Displays document names and page numbers.
- **Numerical Calculation:** Supports percentage-based maintenance cost calculations.
- **Interactive UI:** Built using Streamlit.
- **Automated Evaluation:** Tests retrieval and answer quality against a question dataset.

## Architecture

1. User submits a question.
2. Relevant document chunks are retrieved using hybrid search.
3. Retrieved context is passed to the Llama 3.2 model.
4. The model generates a context-based answer.
5. Source document and page references are displayed.

## Tech Stack

- Python
- Sentence Transformers
- BM25 (`rank-bm25`)
- Reciprocal Rank Fusion
- Ollama – Llama 3.2
- Streamlit
- PyPDF
- Pytest

## Installation and Setup

```bash
git clone https://github.com/ruchibairwa/notesgpt.git
cd notesgpt

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

ollama pull llama3.2
```

Add your PDF, TXT or Markdown files to the `notes/` directory.

## Run the Application

```bash
streamlit run app.py
```

For command-line question answering:

```bash
python rag.py ask "What is preventive maintenance?"
```

## Evaluation Results

### Harder Evaluation Dataset

| Metric | Result |
|---|---:|
| Total questions | 40 |
| Retrieval keyword checks | 39/40 |
| Answer keyword checks | 39/40 |

**Answer score: 97.5%**

The evaluation uses keyword matching against expected answers. It is a lightweight evaluation metric, not a measure of semantic model accuracy.

### Automated Tests

```bash
python -m pytest -v
```

- 4 automated tests passed.
- Tests cover chunk generation, content preservation, empty input and chunk overlap.

## Limitations

- Answer quality depends on the relevance of retrieved context.
- Keyword-based evaluation does not fully measure semantic correctness.
- The language model may occasionally misinterpret relevant passages.
- Numerical calculation support currently covers percentage-based maintenance cost questions.

## Future Improvements

- Add semantic evaluation metrics such as Recall@K and MRR.
- Improve retrieval through reranking.
- Expand automated test coverage.
- Support more document formats.
## Testing and Performance

### Automated Testing
- 10 automated tests using Pytest.
- Tests cover text chunking, overlap, document loading, hybrid search, numerical calculations, empty-folder handling, and citation generation.

Run tests:
```bash
python -m pytest -v
```

### Evaluation Results

| Metric | Result |
|---|---:|
| Keyword-based search evaluation | 39/40 |
| Keyword-based answer evaluation | 39/40 |
| Automated tests | 10/10 passed |
| Average retrieval time | 0.0105 seconds |

### Performance Benchmark
- Average retrieval time measured across five queries: approximately 10.5 ms.
- Initial full response time: 40.81 seconds for one query.
- Full response time includes retrieval and LLM generation.

### Evaluation Limitations
- Search and answer scores use keyword-based checks, not semantic evaluation.
- Response-time measurements are preliminary.
- Citation testing verifies citation generation, not whether every cited page is factually correct.
