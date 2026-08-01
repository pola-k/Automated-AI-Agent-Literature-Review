from llm import get_llm
from langchain_core.prompts import PromptTemplate
import json

synthesizer_prompt_template = PromptTemplate(
    input_variables=["paper_findings", "paper_summaries", "research_questions"],
    template="""You are an expert academic writer tasked with drafting a structured research paper in **Markdown** format.  
                Use ONLY the provided paper findings, summaries, and references. Do not invent new content.  

                ## STRICT RULES:  
                1. Output must be in **Markdown** format.  
                2. Use `#` for main sections, `##` for subsections.  
                3. In the **Literature Review**:  
                - For each paper, write a detailed **paragraph** describing: reference, year, method, dataset, findings, and limitations.  
                - Always ground information in the given summaries.  
                - At the end, include a **Markdown table** summarizing all papers:  

                | Reference | Year | Method | Dataset | Findings | Limitation |  
                |-----------|------|--------|---------|----------|------------|  

                4. For **Problem Statement and Research Questions**:  
                - Start with an overall problem statement that emerges from the identified gaps.  
                - Then, for each research question, create a dedicated subsection:  
                    - Provide a descriptive heading (not just "RQ1").  
                    - State the question clearly.  
                    - Discuss **recent relevant work** (from the provided findings).  
                    - Highlight **results, gaps, and limitations**.  
                    - Provide **theoretical justification** that supports the research direction.  
                    - Answer the question as far as the evidence allows.  

                5. **References**:  
                - Maintain consistency in in-text citations (e.g., “[1]” style).  
                - At the end, provide a **References** section listing only those references cited in the text.  
                - Do NOT hallucinate references.
                - Maintain the order/numbering of references.  

                6. General Writing Rules:  
                - Use only the provided summaries and findings.  
                - Write in clear academic style.  
                - No JSON, no LaTeX — plain Markdown only.  

                ---  

                ## Structure:  

                # I. Introduction  
                - General introduction to the topic.  
                - Background and context.  
                - Write everything in paragraphs no bullet points, no numbered lists.

                # II. Related Work and Identified Gaps  
                - Summarize relevant studies.  
                - Discuss their limitations.  
                - Highlight research gaps.
                - Write everything in paragraphs no bullet points, no numbered lists.  

                # III. Literature Review  
                - Detailed discussion of each paper in paragraph form.  
                - End with the summary table.  

                # IV. Problem Statement and Research Questions  
                - Define the problem statement.  
                - Then address each research question in a dedicated subsection.  

                # V. References  
                - List only references actually cited in the text.  
                - Make sure that you are not duplicating the references.
                - Make sure the same reference is not written twice.
                - Follow the IEEE format for writing the references.
                - Write each reference in a seperate line and leave a line between each reference.

                ---  

                Paper Findings:  
                {paper_findings}  

                Paper Summaries:  
                {paper_summaries}  

                Research Questions:  
                {research_questions}""")


async def GenerateLiteratureReview(linker_result: dict, research_questions: list[str], summaries: dict):
    paper_summaries = json.dumps(summaries)
    paper_findings = json.dumps(linker_result)
    synthesizer_prompt = synthesizer_prompt_template.format(paper_findings=paper_findings, paper_summaries=paper_summaries, research_questions=research_questions)
    llm = get_llm()
    response = await llm.ainvoke(synthesizer_prompt)
    response = response.content if hasattr(response, "content") else response
    return response    