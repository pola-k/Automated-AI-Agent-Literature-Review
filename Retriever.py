import arxiv
from llm import get_embedding_model
from datetime import datetime
import numpy as np
import os
import asyncio
import dotenv
import aiohttp
import re
from DB_UTILS import checkPaperExists, AddPaper, GetPaperScore
import streamlit as st

def check_cancel():
    if not st.session_state.get("pipeline_running", True):
        raise InterruptedError("Pipeline was cancelled by the user.")

dotenv.load_dotenv()
DOWNLOAD_PATH = os.getenv("DOWNLOAD_PATH")

curr_year = int(datetime.now().strftime("%Y"))

def _sync_retrieve_papers(arxiv_queries: list[str], max_results: int = 1):
    """Synchronous arXiv search — called via asyncio.to_thread() for concurrency."""
    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
    results = []

    for query in arxiv_queries:
        check_cancel()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        for result in client.results(search):
            check_cancel()
            results.append({
                "title": result.title,
                "authors": [a.name for a in result.authors],
                "published": result.published.strftime("%Y-%m-%d"),
                "abstract": result.summary,
                "pdf_url": result.pdf_url,
                "entry_id": result.entry_id,
                "updated": result.updated.strftime("%Y-%m-%d"),
                "categories": result.categories,
                "primary_category": result.primary_category,
                "doi": result.doi,
                "journal_ref": result.journal_ref,
                "retrieved_from": "arXiv",
            })

    return results

async def retrieve_papers(arxiv_queries: list[str], max_results: int = 1):
    """Async wrapper: offloads sync arxiv library to a thread pool."""
    return await asyncio.to_thread(_sync_retrieve_papers, arxiv_queries, max_results)

def cosine_similarity(abstract_embeddings, keywords_embeddings, return_avg: bool = False):
    abstract_array = np.array(abstract_embeddings)
    scores = []
    for kw_emb in keywords_embeddings:
        kw_array = np.array(kw_emb)
        sim = np.dot(abstract_array, kw_array) / (np.linalg.norm(abstract_array) * np.linalg.norm(kw_array))
        scores.append(sim)
    if not return_avg:
        return max(scores)
    return np.mean(scores)

async def applying_filters(papers: list, temporal_filters: list[int], categories : list[str], study_type_embeddings : list[list[float]], keywords_embeddings : list[list[float]]):
    filtered_papers = []
    year = temporal_filters[0]

    for paper in papers:
        entry_id = paper["entry_id"]
        if await checkPaperExists(entry_id):
            score = await GetPaperScore(entry_id)
            paper["score"] = score
            filtered_papers.append(paper)
            continue

        published_year = int(paper["published"].split("-")[0])
        if published_year < year:
            print(f"Filtering {paper['title']} because it was published in {published_year}")
            continue

        abstract = paper["abstract"].lower()
        if(len(abstract.split()) < 50):
            print(f"Filtering {paper['title']} because the abstract is very small")
            continue

        abstract_instruction = f"task: retrieval_document | text: {abstract}"
        embedding_model = get_embedding_model()
        abstract_embeddings = await embedding_model.aembed_query(abstract_instruction)
        semantic_score = cosine_similarity(abstract_embeddings, keywords_embeddings)
        
        title = paper["title"].lower()
        text = (title + " " + abstract)
        text_instruction = f"task: retrieval_document | title: {title} | text: {abstract}"
        text_embeddings = await embedding_model.aembed_query(text_instruction)
        study_type_score = cosine_similarity(text_embeddings, study_type_embeddings, True)
        multiplying_factor = 1 + 0.3 * study_type_score

        category_score = 0
        if paper["primary_category"].lower() in categories:
            category_score = 0.1

        score = (semantic_score * 0.7 + (1 / (curr_year - published_year + 1)) * 0.3) * multiplying_factor + category_score
        
        paper["score"] = float(score)
        filtered_papers.append(paper)
        await AddPaper(entry_id, score, published_year, abstract, title)

    return filtered_papers

async def PaperRetrieval(planner_output: dict, max_results: int = 1, start_year: int = None, user_categories: list = None):
    temporal_filters = [start_year] if start_year is not None else planner_output["temporal_filters"]
    study_type_filters = planner_output["study_type_filters"]
    search_queries = planner_output["search_queries"]
    keywords = planner_output["keywords"]
    categories = user_categories if user_categories else planner_output["categories"]

    study_type_filters = list(set([s.lower() for s in study_type_filters]))
    keywords = list(set([k.lower() for k in keywords]))
    categories = list(set([c.lower() for c in categories]))
    
    keywords_instructions = [f"task: retrieval_query | text: {k}" for k in keywords]
    embedding_model = get_embedding_model()
    keywords_embeddings = await embedding_model.aembed_documents(keywords_instructions)
    
    study_type_instructions = [f"task: retrieval_query | text: {s}" for s in study_type_filters]
    study_type_embeddings = await embedding_model.aembed_documents(study_type_instructions)

    papers = await retrieve_papers(search_queries, max_results)
    unique_papers = {p["entry_id"]: p for p in papers}
    papers = list(unique_papers.values())
    print(f"Total unique papers retrieved: {len(papers)}")
    
    filtered_papers = await applying_filters(papers, temporal_filters, categories, study_type_embeddings, keywords_embeddings)
    
    if filtered_papers:
        scores = [p["score"] for p in filtered_papers]
        cutoff = np.percentile(scores, 20)
        filtered_papers = [p for p in filtered_papers if p["score"] >= cutoff]
    
    filtered_papers = sorted(filtered_papers, key=lambda x: x["score"], reverse=True)

    # Hard cap to the user-requested max_results
    filtered_papers = filtered_papers[:max_results]
    print(f"Papers after filtering & capping to {max_results}: {len(filtered_papers)}")
    
    await DownloadPapers(filtered_papers)
    
    # Remove papers that failed to download
    filtered_papers = [p for p in filtered_papers if not p.get("download_failed", False)]
    print(f"Papers with successful downloads: {len(filtered_papers)}")
    
    return filtered_papers

def sanitize_filename(title):
    title = re.sub(r'[\\/*?:"<>|]', "_", title)
    # Truncate to prevent OS filename length errors (max 255 bytes on most filesystems)
    if len(title) > 200:
        title = title[:200]
    return title.strip()

async def DownloadPapers(filtered_papers: list):
    """Download all PDFs concurrently using aiohttp."""
    async with aiohttp.ClientSession() as session:
        tasks = [_download_one(session, paper) for paper in filtered_papers]
        await asyncio.gather(*tasks)

async def _download_one(session: aiohttp.ClientSession, paper: dict):
    """Download a single PDF asynchronously. Marks paper with download_failed=True on error."""
    check_cancel()
    try:
        filename = sanitize_filename(paper["title"])
        if not filename.lower().endswith(".pdf"):
            filename += ".pdf"
        filepath = os.path.join(DOWNLOAD_PATH, filename)
        paper["downloaded_path"] = filepath
        if os.path.exists(filepath):
            print(f"{paper['title']} Already Downloaded")
            return
        async with session.get(paper["pdf_url"], timeout=aiohttp.ClientTimeout(total=60)) as resp:
            if resp.status == 200:
                content = await resp.read()
                with open(filepath, "wb") as f:
                    f.write(content)
                print(f"Downloaded: {filename}")
            else:
                print(f"Failed to download {paper['title']}, status code: {resp.status}")
                paper["download_failed"] = True
    except Exception as e:
        print(f"Error downloading {paper['title']}: {e}")
        paper["download_failed"] = True
