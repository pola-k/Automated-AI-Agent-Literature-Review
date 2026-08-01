import os
import dotenv
from langchain_community.document_loaders.parsers import GrobidParser
from langchain_core.document_loaders import Blob
from langchain_core.prompts import PromptTemplate
from llm import llm
import streamlit as st

def check_cancel():
    if not st.session_state.get("pipeline_running", True):
        raise InterruptedError("Pipeline was cancelled by the user.")
import time
from DB_UTILS import RetrievePaperSummary, AddPaperSummary

dotenv.load_dotenv()
DOWNLOAD_PATH = os.getenv("DOWNLOAD_PATH")

parser = GrobidParser(segment_sentences=False)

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

def SummarizePapers(retrieved_papers: list):
    structured_pdf = {}
    final_summaries = {}

    for paper in retrieved_papers:
        check_cancel()
        entry_id = paper["entry_id"]
        paper_title = paper["title"]

        retrieved_summary = RetrievePaperSummary(entry_id)
        if retrieved_summary is not None:
            final_summaries[paper_title] = {"full_summary": retrieved_summary}
            continue

        file_path = paper["downloaded_path"]
        blob = Blob(path=file_path)
        parsed_paper = parser.parse(blob)

        structured_pdf.setdefault(paper_title, {})
        for docs in parsed_paper:
            section = docs.metadata.get("section_title", "Unknown Section")
            page_content = docs.page_content.strip()
            if not page_content:
                continue

            structured_pdf[paper_title].setdefault(section, "")
            structured_pdf[paper_title][section] += page_content + "\n"

        section_summaries = {}

        for section_title, section_text in structured_pdf[paper_title].items():
            check_cancel()
            prompt = section_prompt_template.format(paper_title=paper_title, section_title=section_title, section_text=section_text)
            response = llm.invoke(prompt)
            response_text = response.content if hasattr(response, "content") else response
            section_summaries[section_title] = response_text

        summaries = {k: v for k, v in section_summaries.items()}
        merged_summaries_text = "\n\n".join([f"{sec}: {summ}" for sec, summ in summaries.items()])

        full_summary_prompt = full_summary_prompt_template.format(paper_title=paper_title, section_summaries=merged_summaries_text)
        response = llm.invoke(full_summary_prompt)

        full_summary_text = response.content if hasattr(response, "content") else response

        final_summaries[paper_title] = {"full_summary": full_summary_text}

        AddPaperSummary(entry_id, final_summaries[paper_title]["full_summary"])

    return final_summaries