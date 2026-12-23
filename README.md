# NotesGPT
Ask questions about course notes and get answers with page sources.
![NotesGPT demo](demo.png)

Built with sentence-transformers, Ollama (llama3.2) and Streamlit.

## Run
Install Ollama, run `ollama pull llama3.2`, add PDFs to `notes/`, then:

    pip install -r requirements.txt
    streamlit run app.py

## Results (30 questions, keyword check)
| Setup | Search | Answers |
|---|---|---|
| Baseline, 3 chunks | 29/30 | 27/30 |
| Temperature 0, one test keyword corrected | 29/30 | 28/30 |
| 5 chunks | 29/30 | 27/30 |
| Hybrid search (BM25 + embeddings), 3 chunks | 30/30 | 29/30 |

Limits: questions are close to the notes' wording, and keyword matching is a rough check.

Harder test (40 questions, including 3 not covered by the notes), with hybrid search: search 39/40, answers 39/40.
