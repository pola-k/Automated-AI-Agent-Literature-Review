from Planner import Planning
from Retriever import PaperRetrieval
from Summarizer import SummarizePapers
from Linker import LinkQuestions
from Synthesizer import GenerateLiteratureReview
from DB_UTILS import createDatabase
import os
import dotenv

dotenv.load_dotenv()

DOWNLOAD_PATH = os.getenv("DOWNLOAD_PATH")
DB_PATH = os.getenv("DB_PATH")

os.makedirs(DOWNLOAD_PATH, exist_ok=True)
if not os.path.exists(DB_PATH):
    createDatabase()

research_topic = "Write me a literature review on Nucleus Segmentation on Histopathology Images"

planning_output = Planning(research_topic)
print("Planning Completed")
print(planning_output)
print("-"*200)
research_questions = planning_output["research_questions"]

paper_retrieved = PaperRetrieval(planning_output, 5)
print("Papers Retrieved")
print("-"*200)

summarizer_results = SummarizePapers(paper_retrieved)
print(summarizer_results)
print("Papers Summarized")
print("-"*200)

linker_results = LinkQuestions(summarizer_results, research_questions)
print(linker_results)
print("Link Questions")
print("-"*200)

literature_review = GenerateLiteratureReview(linker_results, research_questions, summarizer_results)
print("Literature Review Generated")

WRITEFILE = open("Draft2.txt", "w", encoding="utf-8")
WRITEFILE.write(literature_review)
WRITEFILE.close()

WRITEFILE = open("Draft2.md", "w", encoding="utf-8")
WRITEFILE.write(literature_review)
WRITEFILE.close()