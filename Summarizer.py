import os
import asyncio
import dotenv
from langchain_community.document_loaders.parsers import GrobidParser
from langchain_core.document_loaders import Blob
from langchain_core.prompts import PromptTemplate
from llm import get_llm
import streamlit as st

def check_cancel():
    if not st.session_state.get("pipeline_running", True):
        raise InterruptedError("Pipeline was cancelled by the user.")

from DB_UTILS import RetrievePaperSummary, AddPaperSummary

dotenv.load_dotenv()
DOWNLOAD_PATH = os.getenv("DOWNLOAD_PATH")

parser = GrobidParser(segment_sentences=False)

# Semaphore to cap concurrent Gemini API calls, dynamically mapped to event loop
_llm_semaphores = {}
def _get_semaphore():
    loop = asyncio.get_running_loop()
    if loop not in _llm_semaphores:
        _llm_semaphores[loop] = asyncio.Semaphore(5)
    return _llm_semaphores[loop]

section_prompt_template = PromptTemplate(
    input_variables=["paper_title", "section_title", "section_text"],
    template="""You are an expert researcher and summarizer. Your task is to summarize a **specific section** of a research paper accurately. Follow these rules:
            1. Summarize **only the given text**; do not add external information.
            2. Keep **references as-is**, including their numbering.
            3. If the section is "Acknowledgements" or "References", return the content unchanged.
            4. Write in **clear, concise, plain text**. Avoid markdown or special formatting.

            Paper title: {paper_title}
            Section title: {section_title}
            Section text: {section_text}""")


full_summary_prompt_template = PromptTemplate(
    input_variables=["section_summaries", "paper_title"],
    template="""You are an expert researcher tasked with generating a **comprehensive, structured summary** of a research paper. You are given summaries of all sections of the paper. 
    Your goal is to produce a clear, concise, and informative summary that captures all key aspects. Follow these instructions carefully:
    1. Extract and summarize the following elements, if present:
    - **Background & Motivation**: Why the research was conducted.
    - **Methods & Architectures**: Techniques, models, algorithms, or frameworks used.
    - **Datasets & Preprocessing**: Data sources, sample sizes, preprocessing steps.
    - **Findings & Results**: Key results, metrics, performance comparisons.
    - **Limitations & Future Directions**: Any limitations, challenges, and potential future work.
    - **References**: Preserve all references and their numbering exactly as given.(Preserve the author names, work cited and year of publication of the work as well)

    2. Combine the section summaries into a **coherent and logically organized overall summary**. Do not add any information not present in the sections.

    3. Use **plain text only**, avoid markdown or special formatting.

    Paper title: {paper_title}

    Section summaries (from all sections of the paper): {section_summaries}""")


def _sync_parse_pdf(file_path: str, paper_title: str) -> dict:
    """Synchronous GROBID parsing — called via run_in_executor."""
    blob = Blob(path=file_path)
    parsed_paper = parser.parse(blob)

    structured = {}
    for docs in parsed_paper:
        section = docs.metadata.get("section_title", "Unknown Section")
        page_content = docs.page_content.strip()
        if not page_content:
            continue
        structured.setdefault(section, "")
        structured[section] += page_content + "\n"
    
    return structured


async def _summarize_section(paper_title: str, section_title: str, section_text: str) -> tuple:
    """Summarize a single section with rate-limited LLM call."""
    async with _get_semaphore():
        llm = get_llm()
        check_cancel()
        prompt = section_prompt_template.format(
            paper_title=paper_title,
            section_title=section_title,
            section_text=section_text
        )
        response = await llm.ainvoke(prompt)
        response_text = response.content if hasattr(response, "content") else response
        return (section_title, response_text)


async def _summarize_one_paper(paper: dict) -> tuple:
    """Process a single paper: parse PDF → summarize sections concurrently → generate full summary."""
    check_cancel()
    entry_id = paper["entry_id"]
    paper_title = paper["title"]

    # Check cache first
    retrieved_summary = await RetrievePaperSummary(entry_id)
    if retrieved_summary is not None:
        return (paper_title, {"full_summary": retrieved_summary})

    # Guard: ensure downloaded_path exists and file is present
    file_path = paper.get("downloaded_path")
    if not file_path or not os.path.exists(file_path):
        print(f"⚠ Skipping {paper_title}: PDF file not found at {file_path}")
        # Fallback: use the abstract as a minimal summary
        fallback = paper.get("abstract", "No summary available — PDF was not accessible.")
        return (paper_title, {"full_summary": fallback})

    # Parse PDF synchronously in thread pool (GROBID is sync)
    try:
        loop = asyncio.get_running_loop()
        structured_sections = await loop.run_in_executor(None, _sync_parse_pdf, file_path, paper_title)
    except Exception as e:
        print(f"⚠ GROBID parsing failed for {paper_title}: {e}")
        fallback = paper.get("abstract", "No summary available — PDF parsing failed.")
        return (paper_title, {"full_summary": fallback})

    # Guard: if GROBID returned nothing (corrupted/empty PDF)
    if not structured_sections:
        print(f"⚠ No sections extracted from {paper_title}, using abstract as fallback")
        fallback = paper.get("abstract", "No summary available — no sections extracted.")
        return (paper_title, {"full_summary": fallback})

    # Summarize ALL sections concurrently
    section_tasks = [
        _summarize_section(paper_title, sec_title, sec_text)
        for sec_title, sec_text in structured_sections.items()
    ]
    section_results = await asyncio.gather(*section_tasks, return_exceptions=True)
    
    # Filter out failed section summaries
    section_summaries = {}
    for result in section_results:
        if isinstance(result, Exception):
            print(f"⚠ Section summarization failed for {paper_title}: {result}")
            continue
        section_summaries[result[0]] = result[1]
    
    if not section_summaries:
        print(f"⚠ All section summaries failed for {paper_title}, using abstract")
        fallback = paper.get("abstract", "No summary available — summarization failed.")
        return (paper_title, {"full_summary": fallback})

    # Generate full summary from section summaries
    merged_summaries_text = "\n\n".join([f"{sec}: {summ}" for sec, summ in section_summaries.items()])
    async with _get_semaphore():
        llm = get_llm()
        check_cancel()
        full_summary_prompt = full_summary_prompt_template.format(
            paper_title=paper_title,
            section_summaries=merged_summaries_text
        )
        response = await llm.ainvoke(full_summary_prompt)

    full_summary_text = response.content if hasattr(response, "content") else response

    # Cache to DB
    await AddPaperSummary(entry_id, full_summary_text)

    return (paper_title, {"full_summary": full_summary_text})


async def SummarizePapers(retrieved_papers: list):
    """Summarize all papers concurrently with two-level parallelism."""
    tasks = [_summarize_one_paper(paper) for paper in retrieved_papers]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    successful_summaries = {}
    for result in results:
        if isinstance(result, Exception):
            print(f"⚠ Top-level summarization failure: {result}")
            continue
        successful_summaries[result[0]] = result[1]
        
    return successful_summaries