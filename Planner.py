from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from llm import get_llm

class PlannerOutput(BaseModel):
    research_questions: list[str] = Field(description="A list of generated research questions from the user input")
    keywords: list[str] = Field(description="A list of extracted keywords and synonyms from the user input")
    categories: list[str] = Field(description="A list of categories for arXiv")
    search_queries: list[str] = Field(description="A list of search queries for arXiv")
    temporal_filters: list[int] = Field(description="A list of Temporal Filters for inclusion and exclusion of certain research papers")
    study_type_filters : list[str] = Field(description="A list of Study Type Filters for inclusion and exlcusion of certain research papers")
    rationale: str = Field(description="The structured plan for user approval before retrieval starts")

planner_output_parser = JsonOutputParser(pydantic_object=PlannerOutput)

planner_prompt_template = PromptTemplate(
    input_variables=["research_question"], 
    partial_variables={"format_instructions": planner_output_parser.get_format_instructions()},
    template="""You are an expert in academic research planning. Your role is to take a user-provided research topic and create a structured research plan 
                for an automated literature review system. You need to return the output by following the format instructions.
                Format Instructions: {format_instructions}

                ---

                You must carefully parse the topic and generate the following components:

                1. **Research Questions (RQs)**  
                - Reframe the topic into 3-5 precise and non-overlapping sub-questions.  
                - Ensure they cover: methods, applications, challenges, trends, and gaps.  

                2. **Keywords & Synonyms**  
                - Identify all key concepts from the topic.  
                - Expand each with synonyms, acronyms, and related terminology across different fields.  
                - Provide variations in spelling and phrasing.  

                3. **Relevant arXiv Categories**  
                - Identify the **most relevant arXiv subject categories** where papers on this topic are usually published.  
                - Use official arXiv category codes (e.g., `cs.CV`, `cs.LG`, `eess.IV`).  
                - Select at least 3-6 categories that ensure coverage but avoid irrelevant ones.  

                4. **Search Queries (arXiv only)**  
                - Generate **10-12 short, focused queries** for arXiv.  
                - Each query should:  
                1. Always include the **main research topic** (e.g., "nucleus segmentation" OR "cell segmentation").  
                2. Always include the **application domain** (e.g., "histopathology" OR "digital pathology").  
                3. Add one or two **methods/architectures** (e.g., CNN, GAN, Vision Transformer).  
                4. Be restricted to the categories identified above, e.g. `(cat:cs.CV OR cat:eess.IV OR cat:cs.LG)`.  

                - Use `all:"term"` syntax for keywords.  
                - Keep each query short and specific (don't combine too many OR terms in one).  
                - Example:  
                `(cat:cs.CV OR cat:eess.IV) AND all:"nucleus segmentation" AND all:"histopathology" AND all:"CNN"`

                5. **Temporal Filters**  
                - Suggest a starting year for filtering (e.g., last 8 years). Provide only the year.  
 
                7. **Study Type Filters**  
                - Suggest study-type filters (e.g., empirical studies, methodological papers, review articles).  

                8. **Rationale**  
                - Explain the reasoning behind:  
                - chosen RQs  
                - chosen keywords  
                - arXiv categories  
                - query design  
                - filters  

                ---

                **Important Instructions:**  
                - Be precise, specific, and avoid vague statements.  
                - Queries must be syntactically valid for arXiv.  
                - Categories must be valid arXiv categories.  
                - Generate 10-12 arXiv queries that are realistic and directly executable.  
                - Your response must strictly follow the JSON format.  

                The research topic is: {research_question}""")



async def Planning(research_question: str):
    planner_prompt = planner_prompt_template.format(research_question=research_question)
    llm = get_llm()
    planner_output = await llm.ainvoke(planner_prompt)
    planner_output = planner_output.content if hasattr(planner_output, "content") else planner_output
    parsed_planner_output = planner_output_parser.parse(planner_output)
    return parsed_planner_output