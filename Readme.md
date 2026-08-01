# 📚 AI Agent for Automated Literature Review

## 🔍 Overview  
This project implements an **AI-powered literature review system** that automates:  
1. **Planning** research questions.  
2. **Retrieving** relevant research papers from arXiv (and potentially other sources).  
3. **Summarizing** papers into structured, concise summaries.  
4. **Linking** papers to research questions with evidence.  
5. **Synthesizing** a draft research paper in **Markdown** format with Introduction, Related Work, Literature Review, Problem Statement, and References.  

The pipeline helps researchers quickly gather, filter, and organize scientific literature into a structured report or even a near-ready research paper draft.

---

## ⚙️ Pipeline Architecture  

### 1. Planner Agent  
- Takes a research topic as input.  
- Expands it into **search queries and research questions**.  

### 2. Retriever Agent  
- Uses **arXiv API** (via `arxiv` library).  
- Applies filters:  
  - Temporal (year-based),  
  - Keywords relevance,  
  - Study type (experimental, survey, etc.).  

### 3. Summarizer Agent  
- Parses full papers using **GROBID parser**.  
- Produces **structured summaries** (Motivation, Methods, Datasets, Findings, Limitations).  
- Extracts and preserves **full references**.  
- Saves results in a local SQLite database.  

### 4. Linker Agent  
- Connects **research questions** with specific papers.  
- Identifies **relevance (high/medium/low)** and extracts supporting evidence.  

### 5. Synthesizer Agent  
- Generates a **draft research paper** in Markdown.  
- Sections:  
  - Introduction  
  - Related Work & Gaps  
  - Literature Review (paragraphs + summary table)  
  - Problem Statement & Research Questions (answered with evidence)  
  - References (only cited works)  
- Can export the draft as **Markdown** or **PDF**.  

---

## 🛠️ Tech Stack  
- **Python 3.10+**  
- [Streamlit](https://streamlit.io/)
- [LangChain](https://www.langchain.com/)  
- [arxiv](https://pypi.org/project/arxiv/)  
- [GROBID](https://github.com/kermitt2/grobid)  
- [SQLite3](https://www.sqlite.org/)  
- [Pydantic](https://docs.pydantic.dev/)  

---

## 📂 Project Structure  

```

AI-Agent-LitReview/
│── Planner.py              # Planner agent: defines research questions
│── Retriever.py            # Retriever agent: fetches papers
│── Summarizer.py           # Summarizer agent: structured summaries
│── Linker.py               # Linker agent: connects RQs to papers
│── Synthesizer.py          # Synthesizer agent: final draft generation
│── DB_UTILS.py             # SQLite helper functions
│── InitialiseDB.py         # Create Database Tables
│── app.py                  # Streamlit Web UI (Main Entry Point)
│── llm.py                  # LLM wrapper (Gemini)
│── Downloads/              # Downloaded Research Papers PDFs
│── Draft.md                # Example generated draft
│── requirements.txt        # Dependencies
│── README.md               # Project documentation

````

---

## 🚀 Setup  

### 1. Clone the repository  
```bash
git clone https://github.com/pola-k/Automated-AI-Agent-Literature-Review
cd AI-Agent-Literature-Review
````

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file:

```ini
DOWNLOAD_PATH=./Downloads
DB_PATH=./summaries.db
```
> **🔒 Security Note:** You do not need to hardcode your Gemini API key in the environment file. The application features a secure **Bring Your Own Key (BYOK)** modal that prompts for your API key dynamically at runtime, ensuring zero-persistence credentials.

### 5. Initialize SQLite database

```bash
python InitialiseDB.py
```

---

## 📖 Usage

### 1. Run GROBID
The pipeline relies on GROBID to parse scientific PDFs. You must have a GROBID server running locally on port `8070`. The easiest way is via Docker:
```bash
docker run -t --rm -p 8070:8070 lfoppiano/grobid:0.8.0
```

### 2. Start the Web UI
Launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```
> **⏱️ Note:** The pipeline performs deep, fully autonomous analysis. A complete end-to-end run takes **10–15 minutes**. Just enter your topic, provide your key, and let it work!

### Convert Markdown to PDF

```bash
pandoc Draft.md -o Draft.pdf
```

---

## 📌 Example Output

* **Draft.md** → A complete research paper draft in Markdown.
* **Draft.pdf** → Nicely formatted PDF.
* **SQLite database** → Stores all summaries and references for reuse.

---

## ✅ Features

✔️ **Interactive Web UI** built with Streamlit featuring a secure Bring Your Own Key (BYOK) modal.
✔️ **High-concurrency asyncio architecture** for robust, deadlock-free pipeline execution.
✔️ **Automated retrieval** of papers from arXiv based on dynamically generated research questions.
✔️ **Structured summarization** with references preserved using GROBID.
✔️ **Research question–paper linking** with extracted evidence.
✔️ **Literature survey generation** (paragraphs + table).
✔️ **Full draft research paper synthesis** exported in Markdown/PDF.

---

## 🔮 Future Work

* Support **IEEE/ACM/Elsevier** retrieval
* Multi-language support
* Improved Parsing of Research Papers
* Improved study-type classification
