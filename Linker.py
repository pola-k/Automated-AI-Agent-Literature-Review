from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from llm import get_llm
import asyncio
import json
from pydantic import BaseModel, Field
import streamlit as st

def check_cancel():
    if not st.session_state.get("pipeline_running", True):
        raise InterruptedError("Pipeline was cancelled by the user.")

# Semaphore to cap concurrent Gemini API calls, dynamically mapped to event loop
_llm_semaphores = {}
def _get_semaphore():
    loop = asyncio.get_running_loop()
    if loop not in _llm_semaphores:
        _llm_semaphores[loop] = asyncio.Semaphore(5)
    return _llm_semaphores[loop]

class LinkedQuestion(BaseModel):
    question: str = Field(..., description="The research question being linked")
    relevance: str = Field(..., description="Relevance: high, medium, or low")
    evidence: str = Field(..., description="Supporting evidence extracted from the paper summary")

class LinkerOutput(BaseModel):
    paper_title: str
    linked_questions: list[LinkedQuestion]

linker_parser = JsonOutputParser(pydantic_object=LinkerOutput)
linking_prompt_template = PromptTemplate(input_variables=["research_questions", "paper_title", "paper_summary"],
                                        partial_variables={"format_instructions": linker_parser.get_format_instructions()},
                                        template="""You are an expert researcher. Given research questions and a paper summary, identify which questions the paper addresses. 
                                        Rules:
                                        1. Only link a research question if there is clear supporting evidence in the summary. 
                                        2. Relevance must be exactly one of: "high", "medium", or "low". 
                                        - "high": paper directly addresses the question with results or findings
                                        - "medium": paper touches on it but not as the main focus
                                        - "low": paper is only tangentially related
                                        3. Evidence must be a direct quote or paraphrased sentence from the summary (no invention).
                                        4. Return output in JSON matching the schema.

                                        Research Questions:
                                        {research_questions}

                                        Paper: {paper_title}
                                        Summary: {paper_summary}
                                        Format Instructions: {format_instructions}""")


async def _link_one_paper(paper_title: str, summary_data: dict, research_questions: list[str]) -> tuple:
    """Link a single paper to research questions with rate-limited LLM call."""
    async with _get_semaphore():
        llm = get_llm()
        check_cancel()
        summary = summary_data["full_summary"]
        linking_prompt = linking_prompt_template.format(
            research_questions="\n".join(research_questions),
            paper_title=paper_title,
            paper_summary=summary
        )
        response = await llm.ainvoke(linking_prompt)
        response_text = response.content if hasattr(response, "content") else response
        
        try:
            linked_data = linker_parser.parse(response_text)
        except:
            linked_data = {"paper_title": paper_title, "linked_questions": []}
        
        return (paper_title, linked_data)


async def LinkQuestions(final_summaries: dict, research_questions: list[str]):
    """Link all papers to research questions concurrently."""
    tasks = [
        _link_one_paper(title, data, research_questions)
        for title, data in final_summaries.items()
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    successful_links = {}
    for result in results:
        if isinstance(result, Exception):
            print(f"⚠ Linking failed for a paper: {result}")
            continue
        successful_links[result[0]] = result[1]
        
    return successful_links