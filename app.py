import streamlit as st
import os
import time
import asyncio
import dotenv
import nest_asyncio
from datetime import datetime

nest_asyncio.apply()
from Planner import Planning
from Retriever import PaperRetrieval
from Summarizer import SummarizePapers
from Linker import LinkQuestions
from Synthesizer import GenerateLiteratureReview
from DB_UTILS import createDatabase

# Toggle this to False to run the actual 30-min AI pipeline
MOCK_MODE = False

# ── Environment & DB Setup ───────────────────────────────────────────────────
dotenv.load_dotenv()
DOWNLOAD_PATH = os.getenv("DOWNLOAD_PATH", "downloads")
DB_PATH = os.getenv("DB_PATH", "database.db")

os.makedirs(DOWNLOAD_PATH, exist_ok=True)
if not os.path.exists(DB_PATH):
    createDatabase()

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LitAgent — Automated Literature Review",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
def inject_custom_css():
    st.markdown("""
        <style>
        /* Reset Streamlit Chrome */
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            max-width: 1440px !important;
        }

        /* Typography */
        @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Inter:wght@300;400;500;600;700&display=swap');
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Background */
        .stApp {
            background: linear-gradient(180deg, #EEF2FF 0%, #E8EDFF 320px, #ffffff 600px, #ffffff 100%) !important;
        }

        /* Make Streamlit containers transparent */
        .stMain,
        .stMainBlockContainer,
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        [data-testid="stVerticalBlock"],
        [data-testid="column"],
        .block-container,
        section[data-testid="stSidebar"] {
            background: transparent !important;
        }

        /* Hide instructions text */
        div[data-testid="InputInstructions"] {
            display: none !important;
        }

        /* Strip Streamlit's default wrapper styles */
        [data-testid="stTextArea"] > div > div {
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
        }

        /* ============================================================
           TEXTAREA — Nuclear approach: target the element itself
           ============================================================ */
        textarea {
            background-color: #EEF2FF !important;
            border: 2.5px solid #4F46E5 !important;
            border-radius: 14px !important;
            padding: 16px 20px !important;
            font-size: 1.05rem !important;
            color: #1E293B !important;
            resize: none !important;
            line-height: 1.6 !important;
            font-family: 'Inter', sans-serif !important;
            outline: 3px solid rgba(79,70,229,0.15) !important;
            outline-offset: 2px !important;
            box-shadow: 0 8px 24px rgba(79,70,229,0.1) !important;
        }
        textarea:focus {
            background-color: #E0E7FF !important;
            border-color: #4338CA !important;
            outline: 4px solid rgba(79,70,229,0.2) !important;
            outline-offset: 2px !important;
            box-shadow: 0 8px 28px rgba(79,70,229,0.18) !important;
        }
        textarea::placeholder {
            color: #475569 !important;
            opacity: 1 !important;
        }
        /* Hide label */
        .stTextArea label,
        [data-testid="stTextArea"] label {
            display: none !important;
        }
        /* Center the text area wrapper */
        .stTextArea,
        [data-testid="stTextArea"] {
            max-width: 620px !important;
            margin: 0 auto !important;
        }

        /* Buttons */
        [data-testid="stButton"] {
            display: flex;
            justify-content: center;
        }
        [data-testid="stDownloadButton"] {
            display: flex;
            justify-content: center;
        }
        [data-testid="stButton"] button[kind="primary"],
        [data-testid="stDownloadButton"] button {
            border-radius: 12px !important;
            padding: 14px 40px !important;
            font-weight: 600 !important;
            font-size: 1.15rem !important;
            background: #0F172A !important;
            color: white !important;
            border: none !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1), 0 1px 2px rgba(0,0,0,0.06) !important;
            transition: all 0.2s ease !important;
            letter-spacing: 0.01em !important;
        }
        [data-testid="stButton"] button[kind="primary"]:hover,
        [data-testid="stDownloadButton"] button:hover {
            background: #1E293B !important;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
            transform: translateY(-1px) !important;
            color: white !important;
        }
        [data-testid="stButton"] button[kind="secondary"] {
            border-radius: 8px !important;
            padding: 6px 16px !important;
            font-weight: 500 !important;
            font-size: 0.95rem !important;
            background: #F8FAFC !important;
            color: #475569 !important;
            border: 1px solid #E2E8F0 !important;
            transition: all 0.2s ease !important;
        }
        [data-testid="stButton"] button[kind="secondary"]:hover {
            background: #F1F5F9 !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }

        /* Divider */
        hr {
            border: none;
            border-top: 1px solid #F1F5F9;
            margin: 2rem 0;
        /* Center Modal Dialogs Vertically */
        div[data-testid="stModal"] {
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        div[data-testid="stModal"] > div,
        div[role="dialog"] {
            margin: auto !important;
            top: auto !important;
            transform: none !important;
        }
        </style>
    """, unsafe_allow_html=True)





# ── Main Application ─────────────────────────────────────────────────────────
def main():
    inject_custom_css()

    # State
    if "pipeline_running" not in st.session_state:
        st.session_state.pipeline_running = False
    if "artifacts" not in st.session_state:
        st.session_state.artifacts = {}
    
    if "rs_max_papers" not in st.session_state: st.session_state.rs_max_papers = 5
    if "rs_start_year" not in st.session_state: st.session_state.rs_start_year = 2020
    if "rs_categories" not in st.session_state: st.session_state.rs_categories = ["cs.AI", "cs.LG"]

    # Pill Navbar (floating centered capsule)
    st.markdown("""
        <div style="display:flex;justify-content:center;padding:1rem 1rem 0 1rem;box-sizing:border-box;">
            <div style="display:inline-flex;align-items:center;gap:12px;background:white;border:1px solid #E2E8F0;border-radius:9999px;padding:8px 10px;box-shadow:0 2px 12px rgba(0,0,0,0.06);max-width:100%;">
                <div style="display:flex;align-items:center;gap:12px;padding:0 12px 0 8px;flex-shrink:0;">
                    <div style="width:32px;height:32px;border-radius:8px;background:linear-gradient(135deg,#4F46E5,#7C3AED);display:flex;align-items:center;justify-content:center;color:white;font-size:0.85rem;flex-shrink:0;">📚</div>
                    <span style="font-weight:700;font-size:1.05rem;color:#0F172A;white-space:nowrap;">LitAgent</span>
                </div>
                <div style="width:1px;height:24px;background:#E2E8F0;flex-shrink:0;"></div>
                <div style="display:flex;align-items:center;padding-left:4px;">
                    <a href="https://github.com/pola-k/Automated-AI-Agent-Literature-Review" target="_blank" style="color:white;text-decoration:none;font-size:0.9rem;font-weight:600;padding:9px 24px;border-radius:9999px;background:#0F172A;white-space:nowrap;flex-shrink:0;">GitHub ↗</a>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # ── Hero (Always Visible) ──
    st.markdown("""
        <div style="text-align:center;padding:4.5rem 1rem 1.5rem 1rem;">
            <div style="display:inline-flex;align-items:center;gap:8px;background:rgba(255,255,255,0.7);border:1px solid rgba(199,210,254,0.5);border-radius:9999px;padding:7px 18px;font-size:0.82rem;font-weight:500;color:#4338CA;margin-bottom:2rem;">
                <span style="width:7px;height:7px;border-radius:50%;background:linear-gradient(135deg,#4F46E5,#3B82F6);display:inline-block;"></span>
                AI-Powered Research Agent
            </div>
            <h1 style="font-family:'Inter',sans-serif;font-size:3.4rem;font-weight:700;color:#0F172A;line-height:1.15;letter-spacing:-0.03em;margin:0 0 1.25rem 0;">
                Research. Summarize.<br><span style="font-family:'DM Serif Display',serif;font-style:italic;font-weight:400;background:linear-gradient(135deg,#4F46E5,#7C3AED);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Synthesize.</span>
            </h1>
            <p style="font-size:1.08rem;font-weight:400;color:#64748B;max-width:520px;margin:0 auto;line-height:1.7;">
                Enter any research topic and let our multi-agent pipeline retrieve
                papers from arXiv, extract key findings, and generate a
                publication-ready literature review.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ── Idle State (Input & Stepper) ──
    if not st.session_state.pipeline_running:
        idle_container = st.empty()
        with idle_container.container():
            # Spacer
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            
            c1, c2, c3 = st.columns([1, 2.5, 1])
            with c2:
                # Input
                research_topic = st.text_area(
                    "Research Topic",
                    placeholder="e.g., Write a literature review on Nucleus Segmentation in Histopathology using Deep Learning",
                    label_visibility="collapsed",
                    height=90
                )
                
                # Settings Expander
                with st.expander("⚙️ Advanced Research Settings", expanded=False):
                    sc1, sc2, sc3 = st.columns([1.2, 1, 1.5])
                    with sc1:
                        st.slider("Max Papers", min_value=1, max_value=20, key="rs_max_papers")
                    with sc2:
                        st.number_input("Start Year", min_value=2000, max_value=datetime.now().year, step=1, key="rs_start_year")
                    with sc3:
                        CATEGORY_NAMES = {
                            "cs.AI": "Artificial Intelligence",
                            "cs.LG": "Machine Learning",
                            "cs.CV": "Computer Vision",
                            "cs.CL": "Computation and Language",
                            "cs.NE": "Neural and Evolutionary Computing",
                            "cs.RO": "Robotics",
                            "cs.HC": "Human-Computer Interaction",
                            "cs.SE": "Software Engineering",
                            "cs.CR": "Cryptography and Security",
                            "cs.DC": "Distributed and Parallel Computing",
                            "cs.IR": "Information Retrieval",
                            "stat.ML": "Machine Learning - Statistics"
                        }
                        st.multiselect(
                            "Categories", 
                            options=list(CATEGORY_NAMES.keys()), 
                            key="rs_categories",
                            format_func=lambda x: CATEGORY_NAMES.get(x, x)
                        )
                
                # Button
                st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
                start_btn = st.button("Generate Review  →", use_container_width=True, type="primary")

            # Pipeline Trigger
            if start_btn:
                if not research_topic.strip():
                    st.error("Please enter a research topic to begin.")
                elif not st.session_state.get("gemini_api_key"):
                    st.session_state.show_api_modal = True
                    st.session_state.pending_research_topic = research_topic
                    st.rerun()
                else:
                    idle_container.empty()
                    st.session_state.pipeline_running = True
                    st.session_state.research_topic = research_topic
                    st.rerun()

            # Pipeline stepper (Rendered before modal to prevent DOM vanishing during blocking API calls)
            st.markdown("""
                <div style="background:linear-gradient(180deg,#F8FAFC,#F1F5F9);border-radius:24px;padding:3.5rem 2.5rem 2.5rem 2.5rem;margin-top:4rem;border:1px solid #E2E8F0;">
                    <div style="text-align:center;margin-bottom:3rem;">
                        <div style="font-size:0.75rem;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:#4F46E5;margin-bottom:0.5rem;">Pipeline</div>
                        <div style="font-family:'Inter',sans-serif;font-size:1.6rem;font-weight:700;color:#0F172A;margin-bottom:0.5rem;">Five agents, one seamless workflow</div>
                        <div style="font-size:0.92rem;color:#64748B;max-width:440px;margin:0 auto;line-height:1.6;">From topic to draft in minutes. Each stage builds on the last to produce a comprehensive review.</div>
                    </div>
                    <div style="display:flex;align-items:flex-start;gap:0;position:relative;">
                        <div style="flex:1;text-align:center;position:relative;">
                            <div style="display:flex;align-items:center;justify-content:center;margin-bottom:1.5rem;">
                                <div style="width:48px;height:48px;border-radius:50%;background:linear-gradient(135deg,#4F46E5,#3B82F6);color:white;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1rem;position:relative;z-index:2;box-shadow:0 4px 12px rgba(79,70,229,0.25);">1</div>
                            </div>
                            <div style="position:absolute;top:24px;left:50%;right:0;height:2px;background:linear-gradient(90deg,#818CF8,#C7D2FE);z-index:1;"></div>
                            <div style="font-weight:600;color:#1E293B;font-size:1rem;margin-bottom:0.4rem;">Plan &amp; Retrieve</div>
                            <div style="font-size:0.85rem;color:#64748B;line-height:1.6;padding:0 0.75rem;">Expands your topic into research questions, queries arXiv, and ranks the most relevant papers.</div>
                        </div>
                        <div style="flex:1;text-align:center;position:relative;">
                            <div style="display:flex;align-items:center;justify-content:center;margin-bottom:1.5rem;">
                                <div style="width:48px;height:48px;border-radius:50%;background:linear-gradient(135deg,#7C3AED,#8B5CF6);color:white;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1rem;position:relative;z-index:2;box-shadow:0 4px 12px rgba(124,58,237,0.25);">2</div>
                            </div>
                            <div style="position:absolute;top:24px;left:0;right:50%;height:2px;background:linear-gradient(90deg,#C7D2FE,#A78BFA);z-index:1;"></div>
                            <div style="position:absolute;top:24px;left:50%;right:0;height:2px;background:linear-gradient(90deg,#A78BFA,#C7D2FE);z-index:1;"></div>
                            <div style="font-weight:600;color:#1E293B;font-size:1rem;margin-bottom:0.4rem;">Summarize &amp; Link</div>
                            <div style="font-size:0.85rem;color:#64748B;line-height:1.6;padding:0 0.75rem;">Parses PDFs with GROBID, generates structured summaries, and links evidence to your questions.</div>
                        </div>
                        <div style="flex:1;text-align:center;position:relative;">
                            <div style="display:flex;align-items:center;justify-content:center;margin-bottom:1.5rem;">
                                <div style="width:48px;height:48px;border-radius:50%;background:linear-gradient(135deg,#059669,#10B981);color:white;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1rem;position:relative;z-index:2;box-shadow:0 4px 12px rgba(5,150,105,0.25);">3</div>
                            </div>
                            <div style="position:absolute;top:24px;left:0;right:50%;height:2px;background:linear-gradient(90deg,#C7D2FE,#6EE7B7);z-index:1;"></div>
                            <div style="font-weight:600;color:#1E293B;font-size:1rem;margin-bottom:0.4rem;">Synthesize Draft</div>
                            <div style="font-size:0.85rem;color:#64748B;line-height:1.6;padding:0 0.75rem;">Produces a comprehensive, fully cited Markdown literature review with references.</div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # API Key Modal Logic
            if st.session_state.get("show_api_modal", False):
                modal_placeholder = st.empty()
                with modal_placeholder.container():
                    st.markdown("""
                    <style>
                    .api-custom-overlay {
                        position: fixed;
                        top: 0; left: 0; width: 100vw; height: 100vh;
                        background: rgba(15,23,42,0.6);
                        z-index: 999998;
                        backdrop-filter: blur(4px);
                    }
                    div[data-testid="stVerticalBlock"]:has(> div.element-container .api-modal-btn-hook) {
                        position: fixed !important;
                        top: 50% !important;
                        left: 50% !important;
                        transform: translate(-50%, -50%) !important;
                        z-index: 1000000 !important;
                        width: 450px !important;
                        background: linear-gradient(145deg, #EBF4FF, #E0E7FF) !important;
                        padding: 2.5rem !important;
                        border-radius: 16px !important;
                        box-shadow: 0 20px 40px rgba(0,0,0,0.25) !important;
                        border: 1px solid #E2E8F0 !important;
                    }
                    </style>
                    <div class="api-custom-overlay"></div>
                    """, unsafe_allow_html=True)
                    
                    with st.container():
                        st.markdown("<div class='api-modal-btn-hook'></div>", unsafe_allow_html=True)
                        st.markdown("""
                        <div style="text-align: center; margin-bottom: 1.5rem;">
                            <div style="display: inline-flex; align-items: center; justify-content: center; width: 64px; height: 64px; border-radius: 50%; background: linear-gradient(135deg, #EEF2FF, #E0E7FF); border: 2px solid #C7D2FE; margin-bottom: 1.2rem; box-shadow: 0 4px 12px rgba(79,70,229,0.1);">
                                <span style="font-size: 1.7rem;">🔑</span>
                            </div>
                            <h3 style="margin-top:0; color:#0F172A; font-family:'Inter',sans-serif; font-size: 1.5rem;">Bring Your Own Key</h3>
                            <p style="color:#64748B; font-size:0.95rem; margin-top:0.5rem; margin-bottom:0; line-height:1.5;">To prevent quota abuse, please provide your Gemini API Key. It is used strictly for this session and never saved on our servers.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        api_key_input = st.text_input("Gemini API Key", type="password", key="api_key_modal_input", placeholder="AIza...", label_visibility="collapsed")
                        
                        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
                        
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            cancel_clicked = st.button("Cancel", use_container_width=True)
                        with col2:
                            submit_clicked = st.button("Test & Start", type="primary", use_container_width=True)
                        
                        # Full-width error rendering
                        if cancel_clicked:
                            st.session_state.show_api_modal = False
                            st.rerun()
                            
                        if submit_clicked:
                            if not api_key_input:
                                st.error("Please enter a key to continue.")
                            else:
                                with st.spinner("Verifying connection..."):
                                    from langchain_google_genai import ChatGoogleGenerativeAI
                                    try:
                                        test_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=api_key_input, max_retries=1)
                                        test_llm.invoke("Hi")
                                        
                                        st.session_state.gemini_api_key = api_key_input
                                        st.session_state.show_api_modal = False
                                        st.session_state.pipeline_running = True
                                        st.session_state.research_topic = st.session_state.pending_research_topic
                                        st.rerun()
                                    except Exception as e:
                                        st.error("Invalid API Key! Please verify and try again.")


    # ── Pipeline Execution (Phase 2 integration) ──
    else:
        st.markdown("---")
        
        # Header with Cancel Button (only if pipeline is running)
        if "literature_review" not in st.session_state:
            head_col1, head_col2 = st.columns([5, 1])
            with head_col1:
                st.markdown(f"### 🔬 Reviewing: *{st.session_state.research_topic}*")
            with head_col2:
                if st.button("✖ Cancel", use_container_width=True):
                    st.session_state.show_cancel_modal = True
                    st.rerun()
        else:
            # Full width title when complete
            st.markdown(f"### 🔬 Reviewing: *{st.session_state.research_topic}*")

        modal_placeholder = st.empty()
        
        if st.session_state.get("show_cancel_modal", False):
            with modal_placeholder.container():
                # Native CSS Modal Overlay
                st.markdown("""
                <style>
                .custom-overlay {
                    position: fixed;
                    top: 0; left: 0; width: 100vw; height: 100vh;
                    background: rgba(15,23,42,0.6);
                    z-index: 999998;
                    backdrop-filter: blur(4px);
                }
                /* Target ONLY the specific container holding the buttons, avoiding root app block */
                div[data-testid="stVerticalBlock"]:has(> div.element-container .modal-btn-hook) {
                    position: fixed !important;
                    top: 50% !important;
                    left: 50% !important;
                    transform: translate(-50%, -50%) !important;
                    z-index: 1000000 !important;
                    width: 450px !important;
                    background: white !important;
                    padding: 2.5rem !important;
                    border-radius: 16px !important;
                    box-shadow: 0 20px 40px rgba(0,0,0,0.25) !important;
                    border: 1px solid #E2E8F0 !important;
                }
                </style>
                <div class="custom-overlay"></div>
            """, unsafe_allow_html=True)
            
                modal_ui = st.container()
                with modal_ui:
                    st.markdown("<div class='modal-btn-hook'></div>", unsafe_allow_html=True)
                    st.markdown("<h3 style='margin-top:0;text-align:center;color:#0F172A;font-family:\"Inter\",sans-serif;font-size:1.4rem;'>⚠️ Cancel Pipeline?</h3>", unsafe_allow_html=True)
                    st.markdown("<p style='text-align:center;color:#475569;margin-bottom:1.5rem;font-size:0.95rem;line-height:1.5;'>Are you sure you want to stop the research pipeline? All intermediate progress will be lost.</p>", unsafe_allow_html=True)
                    
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        if st.button("No, Continue", use_container_width=True):
                            st.session_state.show_cancel_modal = False
                            st.rerun()
                    with col2:
                        if st.button("Yes, Cancel", use_container_width=True, type="primary"):
                            st.session_state.show_cancel_modal = False
                            st.session_state.pipeline_running = False
                            st.session_state.artifacts = {}
                            st.rerun()
        
        # State to store final result
        if "literature_review" not in st.session_state:
            st.info("⏱️ **Note:** The complete research process may take **30–45 minutes** to finish. Please leave this tab open.", icon="ℹ️")
            with st.status("Initializing AI Agents...", expanded=True) as status:
                try:
                    if MOCK_MODE:
                        # --- MOCK PIPELINE ---
                        if 'research_questions' not in st.session_state.artifacts:
                            st.write("🕵️‍♂️ **Agent 1:** Planning research strategy and formulating questions...")
                            time.sleep(1.5)
                            st.session_state.artifacts['research_questions'] = [
                                "What are the latest architectures for nucleus segmentation?",
                                "How do these models handle overlapping domains?",
                                "What is the impact of semi-supervised learning on annotation costs?",
                                "How do vision transformers compare to traditional CNNs in this space?",
                                "What are the most common loss functions used for multi-class segmentation?",
                                "How do researchers tackle extreme class imbalance in histology datasets?",
                                "What role does data augmentation play in preventing overfitting?",
                                "Can contrastive learning improve feature extraction for rare cell types?",
                                "How do deployment constraints affect the choice of segmentation architecture?",
                                "What are the ethical implications of automated diagnostic systems?"
                            ]
                        else:
                            st.write("🕵️‍♂️ **Agent 1:** Planning research strategy and formulating questions...")
                        
                        if 'retrieved_papers' not in st.session_state.artifacts:
                            st.write("🔍 **Agent 2:** Querying arXiv and retrieving top papers...")
                            time.sleep(2.0)
                            st.session_state.artifacts['retrieved_papers'] = [
                                {"title": "Deep Learning in Histopathology", "authors": ["Smith et al.", "Jones A.", "Lee K."], "pdf_url": "#"},
                                {"title": "Zero-shot Nucleus Segmentation", "authors": ["Doe et al.", "Wang Y."], "pdf_url": "#"},
                                {"title": "Transformer-based Instance Segmentation", "authors": ["Chen H.", "Liu Z."], "pdf_url": "#"},
                                {"title": "Semi-supervised Cell Tracking", "authors": ["Martinez J.", "Garcia R."], "pdf_url": "#"},
                                {"title": "Robust Loss Functions for Medical Imaging", "authors": ["Kumar P.", "Singh S."], "pdf_url": "#"},
                                {"title": "Contrastive Learning in Digital Pathology", "authors": ["Anderson V.", "Wilson T."], "pdf_url": "#"},
                                {"title": "Efficient ViTs for Mobile Deployment", "authors": ["Taylor M.", "Brown D."], "pdf_url": "#"}
                            ]
                        else:
                            st.write("🔍 **Agent 2:** Querying arXiv and retrieving top papers...")
                        
                        if 'summaries' not in st.session_state.artifacts:
                            st.write("🧠 **Agent 3:** Parsing PDFs with GROBID and extracting insights...")
                            time.sleep(2.5)
                            st.session_state.artifacts['summaries'] = {
                                "Deep Learning in Histopathology": {"full_summary": "This paper proposes a novel attention mechanism that improves nucleus segmentation by 15% on standard datasets. It extensively tests on overlapping and noisy cells, demonstrating a significant reduction in false positives compared to baseline Unet architectures. The authors also release a new annotated dataset for benchmarking."},
                                "Zero-shot Nucleus Segmentation": {"full_summary": "Zero-shot capabilities are explored using Vision Transformers, offering highly robust domain generalization. The study emphasizes the ability of ViTs to adapt to unseen tissue types without requiring fine-tuning, which dramatically lowers deployment friction in clinical settings."},
                                "Transformer-based Instance Segmentation": {"full_summary": "Focuses on separating tightly clustered cells using a bespoke Swin Transformer. The methodology relies on a dual-branch output predicting both semantic classes and instance boundaries, achieving SOTA on the PanNuke dataset."},
                                "Semi-supervised Cell Tracking": {"full_summary": "Leverages unlabelled temporal sequences to train a spatio-temporal graph convolutional network. By using pseudo-labels generated from optical flow, the authors reduce the need for manual cell tracking annotations by over 80% while maintaining comparable accuracy."},
                                "Robust Loss Functions for Medical Imaging": {"full_summary": "Analyzes the failure modes of standard Cross-Entropy and Dice loss when faced with extreme class imbalance. Proposes a dynamically weighted Focal-Tversky loss that adapts based on batch-level class distribution."}
                            }
                        else:
                            st.write("🧠 **Agent 3:** Parsing PDFs with GROBID and extracting insights...")
                        
                        if 'linked_evidence' not in st.session_state.artifacts:
                            st.write("🔗 **Agent 4:** Linking extracted evidence to research questions...")
                            time.sleep(1.5)
                            st.session_state.artifacts['linked_evidence'] = {
                                "Deep Learning in Histopathology": {
                                    "linked_questions": [
                                        {"question": "What are the latest architectures for nucleus segmentation?", "relevance": "high", "evidence": "Attention mechanisms improve segmentation by 15% (Smith et al.)"},
                                        {"question": "How do these models handle overlapping domains?", "relevance": "medium", "evidence": "Reduces false positives in overlapping cells"}
                                    ]
                                },
                                "Zero-shot Nucleus Segmentation": {
                                    "linked_questions": [
                                        {"question": "How do vision transformers compare to traditional CNNs in this space?", "relevance": "high", "evidence": "ViTs offer highly robust domain generalization without fine-tuning."}
                                    ]
                                },
                                "Transformer-based Instance Segmentation": {
                                    "linked_questions": [
                                        {"question": "What are the latest architectures for nucleus segmentation?", "relevance": "high", "evidence": "Bespoke Swin Transformer with dual-branch output."}
                                    ]
                                },
                                "Robust Loss Functions for Medical Imaging": {
                                    "linked_questions": [
                                        {"question": "What are the most common loss functions used for multi-class segmentation?", "relevance": "high", "evidence": "Proposes a dynamically weighted Focal-Tversky loss to replace standard Cross-Entropy."}
                                    ]
                                }
                            }
                        else:
                            st.write("🔗 **Agent 4:** Linking extracted evidence to research questions...")
                        
                        st.write("✍️ **Agent 5:** Synthesizing final markdown literature review...")
                        time.sleep(2.0)
                        
                        literature_review = f"""# 🔬 Literature Review: {st.session_state.research_topic}

## Abstract
This is a synthesized literature review generated by the LitAgent pipeline. Recent advancements in this field have significantly improved the accuracy and robustness of related tasks.

## 1. Introduction
The automated analysis of complex data relies heavily on accurate extraction and synthesis. This document reviews the most relevant literature retrieved from arXiv.

### 1.1 Challenges
- Variations in dataset quality
- Overlapping domains
- High computational density

## 2. Methodology
Many recent works utilize advanced deep learning architectures. **Smith et al. (2023)** proposed a novel attention-based framework that achieves state-of-the-art results.

> "Deep learning models have revolutionized complex data analysis." - *Agent 4 Linked Evidence*

## 3. Conclusion
The field is moving towards more generalized models that can handle diverse datasets with zero-shot capabilities.
"""
                    else:
                        # --- ACTUAL PIPELINE ---
                        # 1. Planning
                        if 'research_questions' not in st.session_state.artifacts:
                            st.write("🕵️‍♂️ **Agent 1:** Planning research strategy and formulating questions...")
                            planning_output = asyncio.run(Planning(st.session_state.research_topic))
                            st.session_state.artifacts['research_questions'] = planning_output["research_questions"]
                            st.session_state.planning_output = planning_output # Cache full output
                        else:
                            st.write("🕵️‍♂️ **Agent 1:** Planning research strategy and formulating questions...")
                        
                        # 2. Retrieval
                        if 'retrieved_papers' not in st.session_state.artifacts:
                            st.write("🔍 **Agent 2:** Querying arXiv and retrieving top papers...")
                            paper_retrieved = asyncio.run(PaperRetrieval(
                                st.session_state.planning_output,
                                max_results=st.session_state.rs_max_papers,
                                start_year=st.session_state.rs_start_year,
                                user_categories=st.session_state.rs_categories
                            ))
                            st.session_state.artifacts['retrieved_papers'] = paper_retrieved
                        else:
                            st.write("🔍 **Agent 2:** Querying arXiv and retrieving top papers...")
                        
                        # 3. Summarization
                        if 'summaries' not in st.session_state.artifacts:
                            st.write("🧠 **Agent 3:** Parsing PDFs with GROBID and extracting insights...")
                            summarizer_results = asyncio.run(SummarizePapers(st.session_state.artifacts['retrieved_papers']))
                            st.session_state.artifacts['summaries'] = summarizer_results
                        else:
                            st.write("🧠 **Agent 3:** Parsing PDFs with GROBID and extracting insights...")
                        
                        # 4. Linking
                        if 'linked_evidence' not in st.session_state.artifacts:
                            st.write("🔗 **Agent 4:** Linking extracted evidence to research questions...")
                            linker_results = asyncio.run(LinkQuestions(st.session_state.artifacts['summaries'], st.session_state.artifacts['research_questions']))
                            st.session_state.artifacts['linked_evidence'] = linker_results
                        else:
                            st.write("🔗 **Agent 4:** Linking extracted evidence to research questions...")
                        
                        # 5. Synthesizing
                        st.write("✍️ **Agent 5:** Synthesizing final markdown literature review...")
                        literature_review = asyncio.run(GenerateLiteratureReview(st.session_state.artifacts['linked_evidence'], st.session_state.artifacts['research_questions'], st.session_state.artifacts['summaries']))
                    
                    # Save to state
                    st.session_state.literature_review = literature_review
                    
                    # Cleanup: Delete downloaded PDFs
                    st.write("🧹 **Cleanup:** Removing downloaded PDFs from server...")
                    for paper in st.session_state.artifacts.get('retrieved_papers', []):
                        pdf_path = paper.get('downloaded_path')
                        if pdf_path and os.path.exists(pdf_path):
                            try:
                                os.remove(pdf_path)
                            except Exception as e:
                                print(f"⚠ Failed to delete {pdf_path}: {e}")
                                
                    status.update(label="Literature Review Complete!", state="complete", expanded=False)
                    st.rerun()
                    
                except Exception as e:
                    error_msg = str(e)
                    if "API key not valid" in error_msg or "API_KEY_INVALID" in error_msg or "400" in error_msg:
                        status.update(label="Pipeline Failed: Invalid API Key", state="error", expanded=True)
                        st.error("🔒 **Authentication Error**: The Gemini API Key you provided is invalid or expired. Please update it in the left sidebar.")
                    else:
                        status.update(label=f"Pipeline Failed: {error_msg}", state="error", expanded=True)
                    
                    st.session_state.pipeline_running = False
                    
                    # Provide an immediate recovery button
                    if st.button("← Go Back & Try Again", type="primary"):
                        st.session_state.artifacts = {}
                        st.rerun()
                        
                    st.stop()
        
        # Render Final Markdown if available
        if "literature_review" in st.session_state:
            # Row 1: Actions (aligned to the left below Reviewing title)
            col_actions_left, _ = st.columns([2, 3])
            
            with col_actions_left:
                # Action buttons
                col_d1, col_d2 = st.columns([1, 1])
                with col_d1:
                    st.download_button(
                        label="📥 Download as Markdown",
                        data=st.session_state.literature_review,
                        file_name="literature_review.md",
                        mime="text/markdown",
                        use_container_width=True
                    )
                with col_d2:
                    if st.button("← Start New Review", use_container_width=True, type="primary"):
                        st.session_state.pipeline_running = False
                        st.session_state.artifacts = {}
                        del st.session_state.literature_review
                        st.rerun()
            
            # Full width divider below the action buttons
            st.markdown("---")

            # Row 2: Side-by-Side Artifacts and Review (Phase 3)
            col_artifacts, col_review = st.columns([1, 2.8], gap="large")
            
            with col_artifacts:
                st.markdown("### 🗂️ Research Artifacts")
                st.markdown("Inspect the intermediate data generated by the agents during the pipeline.")
                
                if "research_questions" in st.session_state.artifacts:
                    with st.expander("🕵️‍♂️ Research Questions"):
                        with st.container(height=400, border=False):
                            for i, q in enumerate(st.session_state.artifacts['research_questions']):
                                st.write(f"**{i+1}.** {q}")
                
                if "retrieved_papers" in st.session_state.artifacts:
                    with st.expander("🔍 Retrieved Papers"):
                        with st.container(height=400, border=False):
                            for p in st.session_state.artifacts['retrieved_papers']:
                                st.markdown(f"**{p['title']}**")
                                st.caption(f"Authors: {', '.join(p['authors'][:3])}{'...' if len(p['authors']) > 3 else ''}")
                                if p.get('pdf_url'):
                                    st.markdown(f"[View PDF]({p['pdf_url']})")
                                st.divider()
                            
                if "summaries" in st.session_state.artifacts:
                    with st.expander("🧠 Extracted Summaries"):
                        with st.container(height=400, border=False):
                            for title, data in st.session_state.artifacts['summaries'].items():
                                st.markdown(f"**{title}**")
                                st.info(data['full_summary'][:300] + "..." if len(data['full_summary']) > 300 else data['full_summary'])
                            
                if "linked_evidence" in st.session_state.artifacts:
                    with st.expander("🔗 Linked Evidence"):
                        with st.container(height=400, border=False):
                            for title, data in st.session_state.artifacts['linked_evidence'].items():
                                if data.get("linked_questions"):
                                    st.markdown(f"**{title}**")
                                    for lq in data["linked_questions"]:
                                        st.markdown(f"- *Q: {lq['question']}* ({lq['relevance']})")
                                        st.caption(f"Evidence: {lq['evidence']}")

            with col_review:
                with st.container(height=800, border=False):
                    st.markdown(st.session_state.literature_review)
                st.markdown("---")

    # ── Always Visible Footer ──
    # Tech Stack Bar
    st.markdown("""
        <div style="margin-top:3rem;padding:2rem 0;text-align:center;border-top:1px solid #F1F5F9;">
            <div style="font-size:0.72rem;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:#94A3B8;margin-bottom:1.25rem;">Powered By</div>
            <div style="display:flex;justify-content:center;align-items:center;gap:2.5rem;flex-wrap:wrap;">
                <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">◆ Gemini</span>
                <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">◆ LangChain</span>
                <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">◆ GROBID</span>
                <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">◆ arXiv API</span>
                <span style="font-size:0.85rem;font-weight:500;color:#94A3B8;">◆ SQLite</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Bottom Padding
    st.markdown("<div style='height:4rem;'></div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
