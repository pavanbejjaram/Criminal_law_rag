from html import escape
import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
import streamlit as st
import torch


# ==================================================
# 1. PAGE CONFIGURATION & PATHS
# ==================================================

st.set_page_config(
    page_title="Indian Criminal Laws Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

QDRANT_PATH = BASE_DIR / "Data" / "qdrant_db"
MAPPINGS_PATH = BASE_DIR / "Data" / "processed" / "section_mappings.json"
IMAGE_PATH = BASE_DIR / "assets" / "criminal_laws_banner.png"

COLLECTION_NAME = "indian_criminal_laws_hybrid"


# ==================================================
# 2. STYLING
# ==================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=Public+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #0f172a;
    --ink-soft: #334155;
    --muted: #475569;
    --paper: #f5f8fd;
    --surface: #ffffff;
    --line: #c9d8ee;
    --blue: #2563eb;
    --blue-deep: #1e3a8a;
    --blue-bg: #eaf2fe;
    --blue-line: #bfd4f6;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Public Sans', system-ui, sans-serif;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
.stMarkdown, [data-testid="stWidgetLabel"] p {
    color: var(--ink);
}
.block-container { max-width: 1080px; padding-top: 2rem; padding-bottom: 6rem; }
h1, h2, h3, h4 {
    font-family: 'Newsreader', Georgia, serif !important;
    color: var(--blue-deep) !important;
}

/* ---------- Header ---------- */
.hero {
    background: var(--blue-bg);
    border: 1px solid var(--blue-line);
    border-left: 6px solid var(--blue);
    border-radius: 10px;
    padding: 34px 40px 30px 40px;
    margin-bottom: 28px;
}
.hero .hero-title {
    font-family: 'Newsreader', Georgia, serif;
    color: var(--blue-deep) !important;
    font-size: 40px;
    font-weight: 600;
    line-height: 1.15;
    margin: 0 0 12px 0;
}
.hero .hero-text {
    color: var(--ink-soft) !important;
    font-size: 16px;
    line-height: 1.6;
    max-width: 660px;
    margin: 0;
}
.intro-text {
    color: var(--ink-soft) !important;
    font-size: 16px; line-height: 1.6; max-width: 700px; margin: 14px 0 24px 0;
}
.section-heading {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 26px; font-weight: 600;
    color: var(--blue-deep) !important;
    margin: 4px 0 2px 0;
}
.section-note { color: var(--muted) !important; font-size: 14.5px; margin-bottom: 16px; }

/* ---------- Law cards ---------- */
.act-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 4px solid var(--blue);
    border-radius: 10px;
    padding: 20px 22px;
    min-height: 168px;
}
.act-card .act-short {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 30px; font-weight: 700; line-height: 1;
    color: var(--blue-deep) !important; margin-bottom: 6px;
}
.act-card .act-name { font-size: 14.5px; font-weight: 600; color: var(--ink) !important; margin-bottom: 10px; }
.act-card .act-replaces { font-size: 14px; color: var(--ink-soft) !important; line-height: 1.5; }
.act-card .act-covers { font-size: 14px; color: var(--muted) !important; margin-top: 6px; line-height: 1.5; }

/* ---------- Notes (replace the green / yellow alert boxes) ---------- */
.note {
    background: var(--blue-bg);
    border: 1px solid var(--blue-line);
    border-left: 4px solid var(--blue);
    border-radius: 8px;
    padding: 10px 14px;
    margin: 0 0 10px 0;
    font-size: 14.5px;
    line-height: 1.55;
    color: var(--ink) !important;
}

/* ---------- Old-to-new result ---------- */
.result-card {
    display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 5px solid var(--blue);
    border-radius: 10px;
    padding: 16px 20px;
    margin: 8px 0 12px 0;
}
.result-card .result-old, .result-card .result-new { flex: 1; min-width: 220px; }
.result-card .result-label { font-size: 13px; color: #5b7099 !important; margin-bottom: 2px; }
.result-card .result-sec { font-weight: 700; font-size: 16px; color: var(--blue-deep) !important; }
.result-card .result-title { font-size: 14px; color: #4b5f82 !important; margin-top: 2px; }
.result-card .result-old .result-sec { color: var(--blue-deep) !important; }
.result-card .result-new .result-sec { color: var(--blue) !important; }
.result-card .result-arrow { font-size: 24px; color: var(--blue) !important; font-weight: 600; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); background: transparent; }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 16px; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-weight: 500; color: var(--muted) !important; }
.stTabs [aria-selected="true"] p { color: var(--blue-deep) !important; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--blue) !important; }

/* ---------- Inputs ---------- */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1.5px solid #9db4d6 !important;
    border-radius: 8px !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18) !important;
}
input, textarea,
[data-baseweb="input"] input,
[data-baseweb="select"] input,
[data-baseweb="select"] div[value],
[data-baseweb="select"] span {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    background-color: transparent !important;
    caret-color: var(--ink);
    font-size: 15px !important;
}
input::placeholder, textarea::placeholder {
    color: #64748b !important; -webkit-text-fill-color: #64748b !important; opacity: 1 !important;
}
[data-baseweb="select"] svg, [data-baseweb="input"] svg { fill: var(--ink) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: #ffffff !important; }
[data-baseweb="popover"] li, [data-baseweb="menu"] li { color: var(--ink) !important; background: #ffffff !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover { background: var(--blue-bg) !important; }

/* ---------- Chat input ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: var(--paper) !important;
}
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 2px solid #9db4d6 !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--blue) !important; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {
    background: #ffffff !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
}
[data-testid="stChatInput"] button { background: var(--blue) !important; border-radius: 8px !important; }
[data-testid="stChatInput"] button svg { fill: #ffffff !important; color: #ffffff !important; }

/* ---------- Buttons ---------- */
.stButton > button {
    border-radius: 10px; font-weight: 500;
    border: 1.5px solid var(--blue-line);
    background: #ffffff; color: var(--ink) !important;
    text-align: left; padding: 10px 14px; line-height: 1.45;
}
.stButton > button p { color: var(--ink) !important; }
.stButton > button:hover { border-color: var(--blue); background: var(--blue-bg); }
.stButton > button:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }

/* ---------- Chat messages ---------- */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, [data-testid="stChatMessage"] span {
    color: var(--ink) !important; font-size: 15.5px; line-height: 1.65;
}

/* ---------- Mapping callout in chat ---------- */
.mapping-box {
    background: var(--blue-bg);
    border-left: 5px solid var(--blue);
    padding: 12px 16px; border-radius: 8px; margin-bottom: 14px;
    font-size: 15px; line-height: 1.6; color: var(--ink) !important;
}
.mapping-box strong { color: var(--blue-deep) !important; }
.mapping-box .mapping-title { font-weight: 700; margin-bottom: 4px; }

/* ---------- Source passages ---------- */
.source-title { font-weight: 700; color: var(--blue-deep) !important; margin-bottom: 2px; }
.source-meta { font-size: 13.5px; color: var(--muted) !important; margin-bottom: 8px; }
.source-text {
    font-size: 14.5px; color: var(--ink) !important; line-height: 1.65;
    background: var(--blue-bg); border-radius: 8px; padding: 12px 14px;
    margin-bottom: 16px; white-space: pre-wrap;
}

/* ---------- Expanders ---------- */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid var(--line) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    color: var(--blue-deep) !important; font-weight: 600;
}
[data-testid="stExpander"] summary svg { fill: var(--blue-deep) !important; }

/* ---------- Errors only (other alerts use .note) ---------- */
[data-testid="stAlert"] { border-radius: 8px; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: var(--ink) !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] * { color: var(--ink); }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: var(--blue-deep) !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: 13px; }
[data-testid="stCheckbox"] label span, [data-testid="stSlider"] label p { color: var(--ink) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"], [data-testid="stSliderThumbValue"] { color: var(--ink) !important; }

/* ---------- Spinner + footer ---------- */
[data-testid="stSpinner"] p { color: var(--ink) !important; }
.footer { text-align: center; color: var(--muted) !important; font-size: 13.5px; line-height: 1.6; padding-top: 8px; }
.footer * { color: var(--muted) !important; }

/* ---------- Force light form controls (override dark/red defaults) ---------- */
[data-testid="stTextInputRootElement"],
[data-testid="stTextInputRootElement"] > div,
[data-testid="stTextInputRootElement"] input,
[data-baseweb="input"], [data-baseweb="input"] > div,
[data-baseweb="base-input"], [data-baseweb="base-input"] input,
[data-baseweb="select"] > div, [data-baseweb="select"] > div > div,
[data-baseweb="select"] div[class*="ValueContainer"],
[data-baseweb="select"] div[class*="SingleValue"],
[data-baseweb="textarea"], [data-baseweb="textarea"] textarea {
    background-color: #ffffff !important;
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
}
[data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border: 1.5px solid #9db4d6 !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextInputRootElement"]:hover,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18) !important;
}
[data-testid="stTextInputRootElement"] button { background: #ffffff !important; }
[data-testid="stTextInputRootElement"] button svg,
[data-baseweb="select"] svg { fill: #1e3a8a !important; color: #1e3a8a !important; }
[data-testid="stTooltipIcon"] svg { fill: #5b7099 !important; color: #5b7099 !important; }

/* ---------- Replace remaining red highlights with blue ---------- */
[data-baseweb="tab-highlight"] { background-color: #2563eb !important; }
[data-baseweb="tab-border"] { background-color: #c9d8ee !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid #c9d8ee !important; }
[data-testid="stSlider"] [role="slider"] { background-color: #2563eb !important; border-color: #2563eb !important; }
[data-testid="stSlider"] div[data-baseweb="slider"] > div > div:first-child { background: #c9d8ee !important; }
[data-baseweb="checkbox"] > div:first-child { border-color: #2563eb !important; }
[data-baseweb="checkbox"] input:checked + div, [data-baseweb="checkbox"] [aria-checked="true"] > div:first-child {
    background-color: #2563eb !important; border-color: #2563eb !important;
}

/* ---------- Blue text for labels, selected values and typed text ---------- */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label, [data-testid="stSelectbox"] label,
[data-testid="stTextInput"] label, [data-testid="stSelectbox"] label p,
[data-testid="stTextInput"] label p {
    color: #1e3a8a !important;
    font-weight: 600 !important;
}
[data-testid="stTextInputRootElement"] input,
[data-baseweb="input"] input, [data-baseweb="base-input"] input,
[data-baseweb="select"] > div, [data-baseweb="select"] > div > div,
[data-baseweb="select"] div[class*="ValueContainer"],
[data-baseweb="select"] div[class*="SingleValue"],
[data-baseweb="select"] span, [data-baseweb="select"] div[value],
[data-baseweb="select"] input {
    color: #1e3a8a !important;
    -webkit-text-fill-color: #1e3a8a !important;
    font-weight: 500 !important;
}
[data-baseweb="popover"] li, [data-baseweb="menu"] li,
[data-baseweb="popover"] li *, [data-baseweb="menu"] li * {
    color: #1e3a8a !important;
    -webkit-text-fill-color: #1e3a8a !important;
}

</style>
""",
    unsafe_allow_html=True,
)


def note(message: str):
  """Soft blue message panel used instead of the default coloured alerts."""
  st.markdown(
      f'<div class="note">{escape(message)}</div>', unsafe_allow_html=True
  )


# ==================================================
# 3. HEADER
# ==================================================

if IMAGE_PATH.exists():
  st.image(str(IMAGE_PATH), use_container_width=True)
  st.markdown(
      '<p class="intro-text">Ask a question about the Bharatiya Nyaya Sanhita,'
      " the Bharatiya Nagarik Suraksha Sanhita or the Bharatiya Sakshya"
      " Adhiniyam, or find out which new section replaced an old one.</p>",
      unsafe_allow_html=True,
  )
else:
  st.markdown(
      """
      <div class="hero">
          <div class="hero-title">Indian Criminal Laws Assistant</div>
          <p class="hero-text">
              Ask a question about the Bharatiya Nyaya Sanhita, the Bharatiya
              Nagarik Suraksha Sanhita or the Bharatiya Sakshya Adhiniyam, or
              find out which new section replaced an old one. Every answer
              points to the section it comes from.
          </p>
      </div>
      """,
      unsafe_allow_html=True,
  )


# ==================================================
# 4. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
  st.session_state.messages = []

if "pending_question" not in st.session_state:
  st.session_state.pending_question = None


def clear_chat():
  st.session_state.messages = []
  st.session_state.pending_question = None


# ==================================================
# 5. SETTINGS & ACCESS KEY
# ==================================================

def get_saved_key(name: str) -> str:
  """Reads a key from Streamlit secrets (when deployed) or the .env file."""
  try:
    if name in st.secrets:
      return str(st.secrets[name]).strip()
  except Exception:
    pass  # no secrets file, e.g. when running locally
  return os.getenv(name, "").strip()


env_key = get_saved_key("GEMINI_API_KEY")

hf_token = get_saved_key("HF_TOKEN")
if hf_token:
  os.environ["HF_TOKEN"] = hf_token

with st.sidebar:
  st.header("Settings")

  st.subheader("Access key")
  typed_key = st.text_input(
      "Paste your access key",
      type="password",
      placeholder="Paste key here",
      help=(
          "A key typed here is used instead of the app's saved key."
      ),
  ).strip()

  # A key typed in the box always wins over the saved key
  gemini_key = typed_key or env_key

  if typed_key:
    note("Using the key you entered")
  elif env_key:
    note("Using the app's saved key")
  else:
    note("Enter your access key to get started")

  st.divider()

  st.subheader("How thorough to be")
  top_k_per_query = st.slider(
      "Sections to look up per topic",
      min_value=2,
      max_value=8,
      value=4,
      help="Higher numbers give fuller answers but take a little longer.",
  )

  use_multi_query = st.checkbox(
      "Split questions that cover several laws",
      value=True,
      help=(
          "When a question touches more than one law, each part is looked up"
          " on its own so nothing is missed."
      ),
  )

  show_sources = st.checkbox(
      "Show section references and source text",
      value=True,
  )

  st.divider()

  st.button(
      "Clear conversation",
      on_click=clear_chat,
      use_container_width=True,
  )

  st.divider()
  st.caption(
      "This assistant gives general legal information. It is not a substitute"
      " for advice from a lawyer."
  )

if not gemini_key:
  note("Enter your access key in the sidebar to get started.")
  st.stop()

os.environ["GEMINI_API_KEY"] = gemini_key


# ==================================================
# 6. LOAD SECTION MAPPINGS & LAW LIBRARY
# ==================================================


@st.cache_resource(show_spinner="Getting things ready...")
def load_section_mappings() -> dict:
  if not MAPPINGS_PATH.exists():
    raise FileNotFoundError(
        f"section_mappings.json not found at: {MAPPINGS_PATH}"
    )
  return json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Opening the law library...")
def load_vector_store():
  if not QDRANT_PATH.exists():
    raise FileNotFoundError(f"Qdrant database not found at: {QDRANT_PATH}")

  device = "cuda" if torch.cuda.is_available() else "cpu"
  model_kwargs = {"device": device}
  if device == "cuda":
    model_kwargs["model_kwargs"] = {"torch_dtype": torch.float16}

  embeddings = HuggingFaceEmbeddings(
      model_name="BAAI/bge-m3",
      model_kwargs=model_kwargs,
      encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
  )

  sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

  client = QdrantClient(path=str(QDRANT_PATH), read_only=True)

  collections = [c.name for c in client.get_collections().collections]
  if COLLECTION_NAME not in collections:
    raise ValueError(
        f"Collection '{COLLECTION_NAME}' not found in {QDRANT_PATH}."
    )

  vector_store = QdrantVectorStore(
      client=client,
      collection_name=COLLECTION_NAME,
      embedding=embeddings,
      sparse_embedding=sparse_embeddings,
      retrieval_mode=RetrievalMode.HYBRID,
      vector_name="dense",
      sparse_vector_name="sparse",
  )

  return vector_store, client


try:
  SECTION_MAPPINGS = load_section_mappings()
  vector_store, qdrant_client = load_vector_store()
except Exception as e:
  st.error(f"The assistant could not start. Details: {e}")
  st.stop()


# ==================================================
# 7. LANGUAGE MODEL & QUESTION PLANNER
# ==================================================


class SubQueries(BaseModel):
  queries: list[str] = Field(
      description=(
          "2 to 4 standalone legal search queries separating distinct Acts"
          " (BNS 2023, BNSS 2023, BSA 2023) and legal issues using formal"
          " Indian statutory terminology."
      )
  )


@st.cache_resource
def load_llm(api_key: str):
  llm_instance = init_chat_model(
      "google_genai:gemini-3.5-flash-lite", api_key=api_key
  )
  planner_instance = llm_instance.with_structured_output(SubQueries)
  return llm_instance, planner_instance


try:
  llm, query_planner = load_llm(gemini_key)
except Exception as e:
  st.error(f"The assistant could not connect. Check your access key. Details: {e}")
  st.stop()


# ==================================================
# 8. SECTION RESOLVER & RETRIEVAL
# ==================================================


def resolve_sections(query: str) -> tuple[str, list[tuple[str, str]]]:
  """
    Resolves legacy sections (IPC/CrPC/IEA -> BNS/BNSS/BSA) AND detects explicit
    2023 Act section citations so exact Bare_Act chunks are fetched deterministically.
    """
  legacy_patterns = [
      (
          r"\b(?:IPC|Indian Penal"
          r" Code)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "IPC_to_BNS",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:IPC|Indian"
          r" Penal Code)\b",
          "IPC_to_BNS",
      ),
      (
          r"\b(?:CrPC|Cr\.P\.C\.?|Code of Criminal"
          r" Procedure)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "CrPC_to_BNSS",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:CrPC|Cr\.P\.C\.?)\b",
          "CrPC_to_BNSS",
      ),
      (
          r"\b(?:IEA|Evidence Act|Indian Evidence"
          r" Act)\s*(?:Section|Sec\.?|s\.?)?\s*(\d+[A-Z]?)\b",
          "IEA_to_BSA",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:IEA|Evidence"
          r" Act|Indian Evidence Act)\b",
          "IEA_to_BSA",
      ),
  ]

  # Require 'Section/Sec/s.' keyword so year '2023' is never mistaken for a section number
  direct_2023_patterns = [
      (
          r"\b(?:BNS|Bharatiya Nyaya"
          r" Sanhita)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BNS 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BNS|Bharatiya"
          r" Nyaya Sanhita)\b",
          "BNS 2023",
      ),
      (
          r"\b(?:BNSS|Bharatiya Nagarik Suraksha"
          r" Sanhita)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BNSS 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BNSS|Bharatiya"
          r" Nagarik Suraksha Sanhita)\b",
          "BNSS 2023",
      ),
      (
          r"\b(?:BSA|Bharatiya Sakshya"
          r" Adhiniyam)(?:\s*,?\s*2023)?\s*(?:Section|Sec\.?|s\.?)\s*(\d+)\b",
          "BSA 2023",
      ),
      (
          r"\b(?:Section|Sec\.?|s\.?)\s*(\d+)\s*(?:of\s+(?:the\s+)?)?(?:BSA|Bharatiya"
          r" Sakshya Adhiniyam)\b",
          "BSA 2023",
      ),
  ]

  found_notes = []
  target_2023_sections = []
  seen_legacy = set()

  for pattern, map_key in legacy_patterns:
    for match in re.finditer(pattern, query, flags=re.IGNORECASE):
      sec_num = match.group(1).upper()
      raw_entry = SECTION_MAPPINGS.get(map_key, {}).get(sec_num)
      if not raw_entry or (map_key, sec_num) in seen_legacy:
        continue
      seen_legacy.add((map_key, sec_num))

      entries = raw_entry if isinstance(raw_entry, list) else [raw_entry]
      for item in entries:
        if isinstance(item, dict):
          new_act = item.get("new_act", "")
          new_sec = item.get("new_section", "")
          found_notes.append(
              f"- **{item.get('old_act', '')} Section"
              f" {item.get('old_section', sec_num)}** ({item.get('old_title', '')})"
              f" → **{new_act} Section {new_sec}**"
              f" ({item.get('new_title', '')})"
          )
          base_sec = re.match(r"^(\d+)", str(new_sec))
          if base_sec and new_act in {"BNS 2023", "BNSS 2023", "BSA 2023"}:
            target_2023_sections.append((new_act, base_sec.group(1)))

  for pattern, act_label in direct_2023_patterns:
    for match in re.finditer(pattern, query, flags=re.IGNORECASE):
      sec_num = match.group(1)
      if (act_label, sec_num) not in target_2023_sections:
        target_2023_sections.append((act_label, sec_num))

  mapping_str = "\n".join(found_notes) if found_notes else ""
  return mapping_str, list(dict.fromkeys(target_2023_sections))


def fetch_exact_bare_act_sections(
    targets: list[tuple[str, str]]
) -> list[Document]:
  exact_docs = []
  for act_label, sec_num in targets:
    q_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.act", match=MatchValue(value=act_label)
            ),
            FieldCondition(
                key="metadata.doc_type", match=MatchValue(value="Bare_Act")
            ),
            FieldCondition(
                key="metadata.section", match=MatchValue(value=str(sec_num))
            ),
        ]
    )
    points, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=q_filter,
        limit=5,
        with_payload=True,
        with_vectors=False,
    )
    for pt in points:
      payload = pt.payload or {}
      exact_docs.append(
          Document(
              page_content=payload.get("page_content", ""),
              metadata=payload.get("metadata", {}),
          )
      )
  return exact_docs


def retrieve_legal_context(
    question: str, k_per_query: int, decompose: bool
) -> tuple[str, list[Document]]:
  mapping_note, target_sections = resolve_sections(question)

  seen_keys = set()
  combined_docs = []

  def add_unique(docs: list[Document]):
    for doc in docs:
      meta = doc.metadata
      key = (
          meta.get("act"),
          meta.get("doc_type"),
          meta.get("section"),
          meta.get("title"),
      )
      if key not in seen_keys:
        seen_keys.add(key)
        combined_docs.append(doc)

  # 1. Exact section matches first
  add_unique(fetch_exact_bare_act_sections(target_sections))

  # 2. Split into focused queries OR search directly
  if decompose:
    try:
      plan = query_planner.invoke(
          "Decompose this Indian criminal law question into 2 to 4 focused"
          " standalone search queries, separating distinct Acts (BNS 2023,"
          " BNSS 2023, BSA 2023) and legal issues. Translate everyday terms"
          " into statutory legal terms (e.g., 'email records' ->"
          " 'admissibility of electronic records certificate', 'FIR' ->"
          " 'information in cognizable cases').\n\n"
          f"User Question: {question}\n"
          f"Resolved Mappings: {mapping_note or 'None'}"
      )
      queries = plan.queries or [question]
    except Exception:
      queries = [question]
  else:
    queries = [f"{question}\n{mapping_note}".strip()]

  for sub_q in queries:
    add_unique(vector_store.similarity_search(sub_q, k=k_per_query))

  return mapping_note, combined_docs


def format_docs(docs: list[Document]) -> str:
  formatted = []
  for idx, doc in enumerate(docs, start=1):
    meta = doc.metadata
    header = (
        f"[Doc {idx} | Act: {meta.get('act')} | Type: {meta.get('doc_type')} | "
        f"{meta.get('chapter')} | Section {meta.get('section')}:"
        f" {meta.get('title')}]"
    )
    formatted.append(f"{header}\n{doc.page_content}")
  return "\n\n---\n\n".join(formatted)


def mapping_to_html(note: str) -> str:
  """Turns the markdown-style mapping note into HTML for the callout box."""
  lines = [line.lstrip("- ").strip() for line in note.splitlines() if line]
  html = "<br>".join(lines)
  return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)


# ==================================================
# 9. PROMPT & ANSWER CHAIN
# ==================================================

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert legal assistant for Indian Criminal Laws:
        Bharatiya Nyaya Sanhita, 2023 (BNS), Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS),
        and Bharatiya Sakshya Adhiniyam, 2023 (BSA).

        Answer the user's question strictly using ONLY the provided Deterministic Section Mappings
        and Retrieved Statutory Context.

        STRICT CITATION RULES:
        1. Every legal claim, punishment, or procedural rule MUST include an inline citation in the
           format [Act Name, Section X] (e.g., [BNS 2023, Section 318(4)] or [BSA 2023, Section 63(4)]).
        2. If BPR&D Handbook commentary is used, cite it explicitly as [BPR&D BNS Handbook, Section X]
           and keep it distinct from bare statutory text.
        3. End every response with a 'Sources Cited' bullet list enumerating the exact Act, Chapter,
           Section number, and Section title of the retrieved chunks used.
        4. If any specific sub-question is not answered in the provided context, state for that point:
           "I could not find that information in the provided statutory documents."
        5. Explain legal concepts clearly with structured bullet points. This assistant provides
           general statutory information and is not a substitute for professional legal advice.
        """,
    ),
    (
        "human",
        """
        Verified Legacy-to-2023 Section Mappings:
        {deterministic_mapping}

        Retrieved Statutory & Commentary Context:
        {context}

        User Question:
        {question}
        """,
    ),
])

answer_chain = prompt_template | llm | StrOutputParser()


# ==================================================
# 10. OVERVIEW OF THE THREE LAWS
# ==================================================

st.markdown(
    '<div class="section-heading">The three new criminal laws</div>'
    '<div class="section-note">In force since 1 July 2024</div>',
    unsafe_allow_html=True,
)

laws = [
    (
        "BNS",
        "Bharatiya Nyaya Sanhita, 2023",
        "Replaces the Indian Penal Code, 1860. 358 sections.",
        "Offences and their punishments.",
    ),
    (
        "BNSS",
        "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "Replaces the Code of Criminal Procedure, 1973. 531 sections.",
        "FIR, arrest, investigation and trial.",
    ),
    (
        "BSA",
        "Bharatiya Sakshya Adhiniyam, 2023",
        "Replaces the Indian Evidence Act, 1872. 170 sections.",
        "What counts as evidence, including electronic records.",
    ),
]

columns = st.columns(3)
for col, (short, name, replaces, covers) in zip(columns, laws):
  with col:
    st.markdown(
        f"""
        <div class="act-card">
            <div class="act-short">{short}</div>
            <div class="act-name">{name}</div>
            <div class="act-replaces">{replaces}</div>
            <div class="act-covers">{covers}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")


# ==================================================
# 11. TABS
# ==================================================

chat_tab, mapping_tab, about_tab = st.tabs([
    "Ask a question",
    "Find the new section",
    "About the new laws",
])


# ==================================================
# 12. CHAT
# ==================================================

with chat_tab:
  st.markdown(
      '<div class="section-heading">Ask a question</div>'
      '<div class="section-note">Ask about offences and punishments, police'
      " and court procedure, evidence rules, or an old IPC, CrPC or Evidence"
      " Act section.</div>",
      unsafe_allow_html=True,
  )

  st.markdown("**Try one of these**")

  sample_questions = [
      (
          "Which section replaced IPC Section 420 under BNS 2023, what is its"
          " punishment, and what certificate makes email records admissible"
          " under BSA 2023?"
      ),
      (
          "What are the rules for Zero FIR and e-FIR under BNSS 2023, and can a"
          " woman be arrested after sunset?"
      ),
      "What is the new offence of Snatching and its punishment under BNS 2023?",
      (
          "Which section replaced Section 65B of the Indian Evidence Act, and"
          " what are the requirements for the certificate?"
      ),
  ]

  sample_columns = st.columns(2)
  for index, question in enumerate(sample_questions):
    with sample_columns[index % 2]:
      if st.button(
          question,
          key=f"sample_{index}",
          use_container_width=True,
      ):
        st.session_state.pending_question = question
        st.rerun()

  st.write("")

  # Earlier messages
  for message in st.session_state.messages:
    with st.chat_message(message["role"]):
      st.markdown(message["content"])

  # Input box
  user_query = st.chat_input("Type your question here")

  if st.session_state.pending_question:
    user_query = st.session_state.pending_question
    st.session_state.pending_question = None

  if user_query:
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
    })

    with st.chat_message("user"):
      st.markdown(user_query)

    with st.chat_message("assistant"):
      with st.spinner("Looking through the law..."):
        try:
          # Find the relevant sections
          mapping_note, retrieved_docs = retrieve_legal_context(
              user_query,
              k_per_query=top_k_per_query,
              decompose=use_multi_query,
          )

          # Show old-to-new section mapping if an old section was mentioned
          if show_sources and mapping_note:
            st.markdown(
                '<div class="mapping-box">'
                '<div class="mapping-title">Old section, new section</div>'
                f"{mapping_to_html(mapping_note)}</div>",
                unsafe_allow_html=True,
            )

          # Write the answer
          if not retrieved_docs:
            answer = (
                "I could not find that information in the provided statutory"
                " documents."
            )
          else:
            context = format_docs(retrieved_docs)
            answer = answer_chain.invoke({
                "deterministic_mapping": (
                    mapping_note or "No legacy IPC/CrPC/IEA section referenced."
                ),
                "context": context,
                "question": user_query,
            })

          st.markdown(answer)

          # Show the passages the answer is based on
          if show_sources and retrieved_docs:
            with st.expander(
                f"Sections this answer is based on ({len(retrieved_docs)})"
            ):
              for index, doc in enumerate(retrieved_docs, start=1):
                meta = doc.metadata
                act = meta.get("act", "Unknown Act")
                doc_type = meta.get("doc_type", "Bare_Act")
                chapter = meta.get("chapter", "")
                section = meta.get("section", "")
                title = meta.get("title", "")

                source_label = (
                    "Handbook commentary"
                    if "handbook" in str(doc_type).lower()
                    or "commentary" in str(doc_type).lower()
                    else "Text of the law"
                )
                body = doc.page_content[:900] + (
                    "..." if len(doc.page_content) > 900 else ""
                )
                body = (
                    body.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )

                st.markdown(
                    f'<div class="source-title">{act}, Section {section}:'
                    f" {title}</div>"
                    f'<div class="source-meta">{source_label}'
                    f"{' — ' + chapter if chapter else ''}</div>"
                    f'<div class="source-text">{body}</div>',
                    unsafe_allow_html=True,
                )

        except Exception as e:
          answer = "Something went wrong while answering your question."
          if "API_KEY_INVALID" in str(e) or "API key not valid" in str(e):
            answer = (
                "The access key was not accepted. Please paste a valid key in"
                " the sidebar under Settings, then ask again."
            )
            st.error(answer)
          else:
            st.error(f"{answer} Please try again. Details: {e}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })


# ==================================================
# 13. OLD-TO-NEW SECTION LOOKUP
# ==================================================

with mapping_tab:
  st.markdown(
      '<div class="section-heading">Find the new section</div>'
      '<div class="section-note">Pick the old law, enter a section number and'
      " see the section that replaced it.</div>",
      unsafe_allow_html=True,
  )

  col1, col2 = st.columns([1, 1])
  with col1:
    act_choice = st.selectbox(
        "Old law",
        options=[
            ("Indian Penal Code, 1860 → BNS 2023", "IPC_to_BNS"),
            ("Code of Criminal Procedure, 1973 → BNSS 2023", "CrPC_to_BNSS"),
            ("Indian Evidence Act, 1872 → BSA 2023", "IEA_to_BSA"),
        ],
        format_func=lambda x: x[0],
    )
  with col2:
    sec_input = (
        st.text_input(
            "Old section number",
            value="420",
            help="For example 420, 302, 154, 438, 65B or 498A.",
        )
        .strip()
        .upper()
    )

  if sec_input:
    map_key = act_choice[1]
    results = SECTION_MAPPINGS.get(map_key, {}).get(sec_input)
    if results:
      if isinstance(results, dict):
        results = [results]
      for entry in results:
        st.markdown(
            '<div class="result-card">'
            '<div class="result-old"><div class="result-label">Old law</div>'
            f'<div class="result-sec">{escape(str(entry["old_act"]))} Section'
            f' {escape(str(entry["old_section"]))}</div>'
            f'<div class="result-title">{escape(str(entry["old_title"]))}</div></div>'
            '<div class="result-arrow">→</div>'
            '<div class="result-new"><div class="result-label">New law</div>'
            f'<div class="result-sec">{escape(str(entry["new_act"]))} Section'
            f' {escape(str(entry["new_section"]))}</div>'
            f'<div class="result-title">{escape(str(entry["new_title"]))}</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
      note(
          f"Section {sec_input} was not found under"
          f" {act_choice[0].split(' →')[0]}. Check the number, and include any"
          " letter that follows it, such as 65B or 498A."
      )


# ==================================================
# 14. ABOUT TAB
# ==================================================

with about_tab:
  st.markdown(
      '<div class="section-heading">What changed</div>'
      '<div class="section-note">A short guide to the three new laws.</div>',
      unsafe_allow_html=True,
  )

  law_details = [
      (
          "Bharatiya Nyaya Sanhita, 2023 (replaces the IPC, 1860)",
          "Brings the substantive criminal law down from 511 sections in the"
          " IPC to 358. It adds new offences such as snatching (Section 304),"
          " mob lynching (Section 103(2)) and organised crime (Section 111),"
          " and introduces community service as a punishment.",
      ),
      (
          "Bharatiya Nagarik Suraksha Sanhita, 2023 (replaces the CrPC, 1973)",
          "Updates criminal procedure across 531 sections. It provides for Zero"
          " FIR and electronic FIR (Section 173), requires audio-video"
          " recording of searches and seizures (Section 105), and sets firm"
          " time limits for investigation, framing of charges and judgment.",
      ),
      (
          "Bharatiya Sakshya Adhiniyam, 2023 (replaces the Evidence Act, 1872)",
          "Updates the rules of evidence across 170 sections. Electronic and"
          " digital records such as emails, server logs, messages and location"
          " data are treated as primary evidence (Section 61), and the"
          " admissibility certificate is set out in Section 63(4) and the"
          " Schedule.",
      ),
      (
          "BPR&D comparative handbook",
          "Section-by-section notes from the Bureau of Police Research &"
          " Development on what was added, removed or changed between the old"
          " and new codes.",
      ),
  ]

  for title, description in law_details:
    with st.expander(title):
      st.write(description)

  note(
      "Every answer is drawn from the text of the three Acts and the BPR&D"
      " handbook, and old section numbers are converted using a fixed"
      " reference table."
  )


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Indian Criminal Laws Assistant<br>
        General legal information only. For advice on your situation, please
        speak to a lawyer.
    </div>
    """,
    unsafe_allow_html=True,
)