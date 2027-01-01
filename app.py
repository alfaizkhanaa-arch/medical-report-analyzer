import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import json
import datetime
import tempfile
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    load_report,
    split_documents,
    create_vectorstore,
    stop_vectorstore,
    build_analysis_chain,
    build_qa_chain,
    analyze_report,
)
from ocr_processor import (
    image_to_documents,
    pdf_with_ocr,
    TESSERACT_FOUND
)
from models import MedicalAnalysis
from translator import (
    translate_text,
    translate_list,
    test_translation,
    LANGUAGES
)
from trend_analyzer import (
    save_report_json,
    load_patient_reports,
    list_all_patients,
    plot_trend,
    compare_reports
)
from report_generator import generate_pdf_report
from auth_manager import (
    login_ui,
    register_ui,
    get_current_user,
    logout,
    profile_ui
)

load_dotenv()


# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Medical Report Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
 --bg:#f3f7fb; --surface:#ffffff; --line:#e2eaf2; --text:#172b43;
 --muted:#64788e; --blue:#2563eb; --teal:#0f9f9a; --soft:#eaf3ff;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(180deg,#f7faff 0%,#eef4f9 100%); color:var(--text);}
[data-testid="stAppViewContainer"] {background:transparent;}
[data-testid="stHeader"] {background:rgba(247,250,255,.88);}
.block-container {max-width:1500px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif!important;color:#18324d!important;letter-spacing:-.025em;}
h1 {font-weight:800!important;} p,label,.stMarkdown {color:#344b63;}
small,[data-testid="stCaptionContainer"] {color:var(--muted)!important;}
[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stExpander"],[data-testid="stForm"],[data-testid="stMetric"] {
 background:#fff!important;border:1px solid var(--line)!important;border-radius:16px!important;
 box-shadow:0 5px 18px rgba(28,62,94,.055);}
[data-testid="stMetric"] {padding:16px 18px;transition:transform .2s ease,box-shadow .2s ease;}
[data-testid="stMetric"]:hover {transform:translateY(-2px);box-shadow:0 10px 24px rgba(28,62,94,.10);}
[data-testid="stMetricLabel"] {color:#647b91!important;font-size:.82rem;}
[data-testid="stMetricValue"] {color:#173b5e!important;font-family:'Manrope',sans-serif;font-weight:800;}
section[data-testid="stSidebar"] {background:#fff;border-right:1px solid #e2eaf2;}
section[data-testid="stSidebar"]>div {padding-top:1.5rem;}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {color:#176b83!important;}
.stTabs [data-baseweb="tab-list"] {gap:6px;flex-wrap:wrap;background:#eaf1f7;padding:7px;border:1px solid #dce6ef;border-radius:14px;}
.stTabs [data-baseweb="tab"] {height:auto;min-height:38px;padding:8px 13px;border-radius:10px;color:#536a80;background:transparent;transition:all .18s ease;}
.stTabs [data-baseweb="tab"]:hover {background:#fff;color:#1d5d91;}
.stTabs [aria-selected="true"] {background:#fff!important;color:#155e9a!important;box-shadow:0 2px 8px rgba(28,62,94,.09);font-weight:700;border:1px solid #dce8f4!important;}
.stTabs [data-baseweb="tab-highlight"] {background:transparent;}
.stButton>button,.stDownloadButton>button {border:1px solid #1c75b9;border-radius:10px;min-height:42px;font-weight:700;color:#fff;background:linear-gradient(110deg,#176fae,#168f9a);box-shadow:0 4px 12px rgba(23,111,174,.15);transition:all .2s ease;}
.stButton>button:hover,.stDownloadButton>button:hover {transform:translateY(-2px);box-shadow:0 8px 18px rgba(23,111,174,.2);border-color:#0f788d;}
input,textarea,[data-baseweb="select"]>div {background:#fff!important;border-color:#d7e2ec!important;border-radius:10px!important;color:#203b55!important;}
[data-testid="stFileUploader"] section {border:1.5px dashed #91b8d5;border-radius:14px;background:#f4f9fd;transition:background .2s ease,border-color .2s ease;}
[data-testid="stFileUploader"] section:hover {background:#eaf5fc;border-color:#3b91c8;}
[data-testid="stAlert"] {border-radius:12px;border:1px solid #dce8f2;background:#f8fbfe;}
[data-testid="stExpander"] {overflow:hidden;}
[data-testid="stExpander"] summary {font-weight:650;color:#24435f;}
[data-testid="stChatMessage"] {background:#fff;border:1px solid #e1eaf2;border-radius:14px;padding:12px 15px;margin:8px 0;box-shadow:0 3px 10px rgba(28,62,94,.04);}
[data-testid="stChatInput"] {border:1px solid #b9d1e4;border-radius:13px;background:#fff;}
[data-testid="stProgressBar"]>div>div {background:linear-gradient(90deg,#168f9a,#367ed2);}
.hero {position:relative;overflow:hidden;padding:28px 32px;border-radius:18px;background:linear-gradient(115deg,#e7f3ff 0%,#e8f8f7 100%);border:1px solid #d6e8f2;box-shadow:0 8px 24px rgba(30,75,110,.07);margin:4px 0 22px;animation:fadeUp .5s ease both;}
.hero:after {content:'';position:absolute;width:230px;height:230px;right:-70px;top:-125px;border-radius:50%;background:rgba(48,145,190,.10);}
.hero-kicker {color:#167c8b;text-transform:uppercase;letter-spacing:.14em;font-size:.72rem;font-weight:800;}
.hero-title {color:#173b5e;font:800 clamp(1.55rem,3vw,2.4rem) 'Manrope',sans-serif;margin:8px 0 5px;}
.hero-sub {color:#526d84;font-size:.96rem;margin:0;}
.flag-box {background:#fff3f1;border:1px solid #f4c9c3;border-left:4px solid #dc6256;border-radius:10px;padding:11px 14px;margin:6px 0;color:#913d35;}
.rec-box {background:#effaf5;border:1px solid #c9ead9;border-left:4px solid #26996a;border-radius:10px;padding:11px 14px;margin:6px 0;color:#246b4c;}
.info-card {background:#fff;border-radius:14px;padding:18px;border:1px solid #e0e9f1;margin:6px 0;box-shadow:0 4px 14px rgba(28,62,94,.045);}
.section-eyebrow {color:#167c8b;font-size:.72rem;text-transform:uppercase;letter-spacing:.13em;font-weight:800;}
div[data-testid="stPlotlyChart"] {background:#fff;border:1px solid #e2eaf2;border-radius:14px;overflow:hidden;padding:5px;}
hr {border-color:#e0e8f0!important;}
@keyframes fadeUp {from{opacity:0;transform:translateY(9px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:900px){.block-container{padding:1rem 1rem 2rem}.stTabs [data-baseweb="tab-list"]{gap:4px;padding:6px}.stTabs [data-baseweb="tab"]{padding:7px 9px;font-size:12px}.hero{padding:21px 19px}}
@media(max-width:600px){.block-container{padding-left:.75rem;padding-right:.75rem}[data-testid="stMetric"]{padding:11px}.stTabs [data-baseweb="tab"]{font-size:11px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# SESSION STATE DEFAULTS
# ─────────────────────────────────────────
DEFAULTS = {
    "vectorstore":   None,
    "analysis":      None,
    "chain":         None,
    "docs":          None,
    "all_reports":   [],
    "chat_history":  [],
    "model":         "llama-3.3-70b-versatile",
    "language":      "English",
    "logged_in":     False,
    "username":      "",
    "translate_ok":  None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────
# GROQ MODELS
# ─────────────────────────────────────────
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3-32b",
    "qwen-qwq-32b",
    "qwen-2.5-32b",
    "qwen-2.5-coder-32b",
    "deepseek-r1-distill-qwen-32b",
    "mistral-saba-24b",
]


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def safe_get(obj, attr, default="N/A"):
    val = getattr(obj, attr, default)
    return val if val is not None else default


def score_color(score: int) -> str:
    if score >= 70: return "#00cc66"
    if score >= 40: return "#ffaa00"
    return "#ff4444"


def score_label(score: int) -> str:
    if score >= 70: return "Good Health"
    if score >= 40: return "Fair — Monitor Carefully"
    return "Poor — Immediate Attention"


def valid_reports() -> list:
    return [
        r for r in st.session_state.get("all_reports", [])
        if r is not None
        and isinstance(r, dict)
        and r.get("analysis") is not None
        and getattr(r.get("analysis"), "health_score", None) is not None
    ]


# ─────────────────────────────────────────
# AUTH GATE
# ─────────────────────────────────────────
if not st.session_state["logged_in"]:
    st.markdown("""
        <h1 style='text-align:center; color:#83e9dc;'>
            🏥 Medical Report Analyzer
        </h1>
        <p style='text-align:center; color:#aaa; font-size:16px;'>
            AI-Powered · Groq LLM · LangChain · ChromaDB
        </p>
    """, unsafe_allow_html=True)
    st.divider()

    auth_t1, auth_t2 = st.tabs(["🔐 Login", "📝 Register"])
    with auth_t1:
        login_ui()
    with auth_t2:
        register_ui()
    st.stop()


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <h2 style='color:#4a9eff; margin-bottom:0;'>🏥 MedAnalyzer</h2>
        <p style='color:#888; font-size:12px; margin-top:2px;'>
            AI Medical Report Analysis
        </p>
    """, unsafe_allow_html=True)

    st.markdown(f"👤 **{st.session_state['username'].title()}**")
    st.divider()

    # Model selector — Feature 19
    st.subheader("🤖 AI Model")
    st.session_state["model"] = st.selectbox(
        "Groq Model",
        options=GROQ_MODELS,
        index=0,
        label_visibility="collapsed"
    )

    # Language selector — Feature 12
    st.subheader("🌐 Language")
    st.session_state["language"] = st.selectbox(
        "Output Language",
        options=list(LANGUAGES.keys()),
        index=0,
        label_visibility="collapsed"
    )

    st.divider()

    # Status indicators
    st.subheader("📊 Status")
    if st.session_state.get("analysis"):
        score = safe_get(st.session_state["analysis"], "health_score", 50)
        try:
            score = int(score)
        except Exception:
            score = 50
        st.success("✅ Report Loaded")
        st.metric("Health Score", f"{score}/100")
    else:
        st.info("📤 No report loaded")

    if TESSERACT_FOUND:
        st.success("✅ OCR: Ready")
    else:
        st.warning("⚠️ OCR: Not Found")
        st.caption("winget install -e --id UB-Mannheim.TesseractOCR")

    st.divider()

    # Session stats
    rpts = valid_reports()
    st.metric("Session Reports",  len(rpts))
    st.metric("Chat Messages",    len(st.session_state["chat_history"]))

    st.divider()

    if st.button("🚪 Logout", use_container_width=True):
        stop_vectorstore(st.session_state.get("vectorstore"))
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        logout()
        st.rerun()

    st.divider()
    st.caption("Project 11 · RAG Portfolio")
    st.caption("Groq + LangChain + ChromaDB")


# ─────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────
(
    tab_upload,
    tab_patient,
    tab_tests,
    tab_risks,
    tab_medicines,
    tab_notes,
    tab_recs,
    tab_qa,
    tab_translate,
    tab_compare,
    tab_trend,
    tab_pdf,
    tab_profile,
) = st.tabs([
    "📤 Upload",
    "👤 Patient",
    "🧪 Tests",
    "⚠️ Risks",
    "💊 Medicines",
    "📋 Notes",
    "✅ Recommendations",
    "💬 Q&A Chat",
    "🌐 Translate",
    "🔀 Compare",
    "📈 Trends",
    "📄 Export PDF",
    "👤 Profile",
])


# ══════════════════════════════════════════
# TAB 1 — UPLOAD & ANALYZE
# Features: 1 PDF/TXT, 2 OCR, 3 AI Analysis
# ══════════════════════════════════════════
with tab_upload:
    st.header("📤 Upload & Analyze Medical Report")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        uploaded_file = st.file_uploader(
            "Upload PDF or TXT medical report",
            type=["pdf", "txt"],
            help="Scanned PDFs work too if Tesseract OCR is installed."
        )

    with col_right:
        st.markdown("#### ⚙️ Options")
        use_ocr = st.checkbox(
            "🔍 Force OCR (scanned PDF)",
            value=False,
            disabled=not TESSERACT_FOUND,
            help="Force OCR even if text is extractable."
        )
        patient_name_input = st.text_input(
            "👤 Patient Name Override",
            placeholder="Optional — overrides extracted name"
        )

    st.divider()

    analyze_btn = st.button(
        "🔬 Analyze Report",
        type="primary",
        use_container_width=True,
        disabled=(uploaded_file is None)
    )

    if analyze_btn and uploaded_file:

        with st.status("🔬 Processing Report...", expanded=True) as status:
            try:

                # ── Step 1: Load ──
                st.write("📖 Loading report...")
                if use_ocr and TESSERACT_FOUND:
                    suffix = ".pdf"
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=suffix
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    docs = pdf_with_ocr(tmp_path)
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                else:
                    docs = load_report(uploaded_file)

                if not docs:
                    st.error(
                        "❌ No text extracted. "
                        "Try enabling OCR for scanned PDFs."
                    )
                    st.stop()

                st.session_state["docs"] = docs
                st.write(f"✅ Loaded {len(docs)} page(s)")

                # ── Step 2: Split ──
                st.write("✂️ Splitting into chunks...")
                chunks = split_documents(docs)
                if not chunks:
                    st.error("❌ Chunking failed — document may be empty.")
                    st.stop()
                st.write(f"✅ {len(chunks)} chunks created")

                # ── Step 3: Vectorstore ──
                st.write("🧠 Building in-memory vectorstore...")
                st.session_state["vectorstore"] = create_vectorstore(
                    chunks,
                    old_vectorstore=st.session_state.get("vectorstore")
                )
                st.write("✅ Vectorstore ready (EphemeralClient)")

                # ── Step 4: Analyze ──
                st.write("🔬 Running AI medical analysis...")
                analysis = analyze_report(
                    vectorstore=st.session_state["vectorstore"],
                    model=st.session_state["model"],
                    groq_api_key=os.getenv("GROQ_API_KEY")
                )
                st.session_state["analysis"] = analysis
                st.write("✅ Analysis complete")

                # ── Step 5: Build Q&A Chain ──
                st.write("💬 Building Q&A chain...")
                st.session_state["chain"] = build_qa_chain(
                    vectorstore=st.session_state["vectorstore"],
                    model=st.session_state["model"],
                    groq_api_key=os.getenv("GROQ_API_KEY")
                )
                st.write("✅ Q&A chain ready (plain English)")

                # ── Step 6: Save trend ──
                patient_obj  = getattr(analysis, "patient_info", None)
                p_name_found = getattr(patient_obj, "name", None) or "Unknown"
                final_name   = patient_name_input.strip() or p_name_found

                entry = {
                    "patient_name": final_name,
                    "file_name":    uploaded_file.name,
                    "timestamp":    datetime.datetime.now().isoformat(),
                    "analysis":     analysis,
                }
                st.session_state["all_reports"].append(entry)

                try:
                    save_report_json(final_name, analysis)
                    st.write(f"✅ Trend saved for '{final_name}'")
                except Exception as e:
                    st.write(f"⚠️ Trend save skipped: {e}")

                status.update(
                    label="✅ Report Analyzed Successfully!",
                    state="complete"
                )

            except Exception as e:
                status.update(label="❌ Failed", state="error")
                st.error(f"❌ Error: {e}")
                st.stop()

        # ── Results Preview ──
        st.divider()
        st.subheader("📊 Quick Results")

        analysis = st.session_state["analysis"]
        score    = getattr(analysis, "health_score", 50) or 50
        flags    = getattr(analysis, "emergency_flags", []) or []
        tests    = getattr(analysis, "test_results", []) or []
        risks    = getattr(analysis, "disease_risks", []) or []
        meds     = getattr(analysis, "medicines", []) or []
        summary  = getattr(analysis, "summary", "") or ""

        try:
            score = int(score)
        except Exception:
            score = 50

        # Metrics row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🏥 Health Score", f"{score}/100")
        c2.metric("🧪 Tests",        len(tests))
        c3.metric("⚠️ Risks",        len(risks))
        c4.metric("💊 Medicines",    len(meds))
        c5.metric("🚨 Flags",        len(flags))

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Health Score", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": score_color(score)},
                "steps": [
                    {"range": [0,  40], "color": "#3d1010"},
                    {"range": [40, 70], "color": "#3d2e10"},
                    {"range": [70,100], "color": "#10301a"},
                ],
            }
        ))
        fig_gauge.update_layout(
            height=250,
            paper_bgcolor="#0E1117",
            font={"color": "white"},
            margin=dict(t=40, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Emergency flags
        if flags:
            st.error("🚨 **Emergency Flags Detected:**")
            for flag in flags:
                st.markdown(
                    f'<div class="flag-box">🔴 {flag}</div>',
                    unsafe_allow_html=True
                )
        else:
            st.success("✅ No emergency flags detected.")

        # Summary
        if summary:
            st.info(f"📋 **Summary:** {summary}")

        st.success(
            "✅ Done! Navigate the tabs above to explore full results."
        )


# ══════════════════════════════════════════
# TAB 2 — PATIENT INFO
# Features: 4, 9, 10, 20
# ══════════════════════════════════════════
with tab_patient:
    st.header("👤 Patient Information")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        patient = getattr(analysis, "patient_info", None)
        score   = getattr(analysis, "health_score", 50) or 50
        flags   = getattr(analysis, "emergency_flags", []) or []
        follow  = getattr(analysis, "follow_up_date", None)
        summary = getattr(analysis, "summary", "") or ""

        try:
            score = int(score)
        except Exception:
            score = 50

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🪪 Patient Details")
            st.markdown(
                f'<div class="info-card">'
                f'<b>Name:</b> {safe_get(patient,"name")}<br>'
                f'<b>Age:</b> {safe_get(patient,"age")}<br>'
                f'<b>Gender:</b> {safe_get(patient,"gender")}<br>'
                f'<b>Blood Group:</b> {safe_get(patient,"blood_group")}'
                f'</div>',
                unsafe_allow_html=True
            )

        with col2:
            st.markdown("### 🏥 Health Score")
            color = score_color(score)
            label = score_label(score)
            st.markdown(
                f"""
                <div style='text-align:center; padding:20px;
                    background:#1e2130; border-radius:12px;
                    border:2px solid {color};'>
                    <h1 style='color:{color}; margin:0;'>{score}</h1>
                    <p style='color:#aaa; margin:4px 0 0 0;'>/ 100</p>
                    <p style='color:{color}; font-weight:bold;
                        margin:6px 0 0 0;'>{label}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.divider()

        # Progress bar
        st.markdown("#### 📊 Health Score Progress")
        st.progress(score / 100)

        # Follow-up date — Feature 20
        if follow:
            st.info(f"📅 **Follow-up Date:** {follow}")

        # Summary
        st.markdown("#### 📋 Clinical Summary")
        st.write(summary or "No summary available.")

        # Emergency flags — Feature 10
        st.markdown("#### 🚨 Emergency Flags")
        if flags:
            for flag in flags:
                st.markdown(
                    f'<div class="flag-box">🔴 {flag}</div>',
                    unsafe_allow_html=True
                )
        else:
            st.success("✅ No emergency flags detected.")


# ══════════════════════════════════════════
# TAB 3 — TEST RESULTS
# Feature: 5
# ══════════════════════════════════════════
with tab_tests:
    st.header("🧪 Test Results")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        tests = getattr(analysis, "test_results", []) or []

        if not tests:
            st.warning("No test results found in this report.")
        else:
            statuses = [
                getattr(t, "status", "Normal") or "Normal"
                for t in tests
            ]

            # Summary counts
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🟢 Normal",   statuses.count("Normal"))
            c2.metric("🔴 High",     statuses.count("High"))
            c3.metric("🟡 Low",      statuses.count("Low"))
            c4.metric("🚨 Critical", statuses.count("Critical"))

            # Bar chart
            status_counts = {
                "Normal":   statuses.count("Normal"),
                "High":     statuses.count("High"),
                "Low":      statuses.count("Low"),
                "Critical": statuses.count("Critical"),
            }
            fig_bar = px.bar(
                x=list(status_counts.keys()),
                y=list(status_counts.values()),
                color=list(status_counts.keys()),
                color_discrete_map={
                    "Normal":   "#00cc66",
                    "High":     "#ff4444",
                    "Low":      "#ffaa00",
                    "Critical": "#aa44ff",
                },
                title="Test Status Distribution",
                labels={"x": "Status", "y": "Count"}
            )
            fig_bar.update_layout(
                paper_bgcolor="#0E1117",
                plot_bgcolor="#0E1117",
                font=dict(color="white"),
                showlegend=False,
                height=280,
                margin=dict(t=40, b=20)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            st.divider()
            st.markdown(f"**{len(tests)} test(s) found:**")

            STATUS_ICONS = {
                "Normal":   "🟢",
                "High":     "🔴",
                "Low":      "🟡",
                "Critical": "🚨",
            }

            for test in tests:
                t_name   = getattr(test, "test_name", "Unknown") or "Unknown"
                t_value  = getattr(test, "value", "N/A") or "N/A"
                t_unit   = getattr(test, "unit", "") or ""
                t_range  = getattr(test, "normal_range", "N/A") or "N/A"
                t_status = getattr(test, "status", "Normal") or "Normal"
                icon     = STATUS_ICONS.get(t_status, "⚪")

                with st.expander(
                    f"{icon} **{t_name}** — {t_value} {t_unit} ({t_status})"
                ):
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Value",        f"{t_value} {t_unit}")
                    col2.metric("Normal Range", t_range)
                    col3.metric("Status",       t_status)

            # DataFrame + CSV download
            st.divider()
            rows = [
                {
                    "Test Name":    getattr(t, "test_name", ""),
                    "Value":        getattr(t, "value", ""),
                    "Unit":         getattr(t, "unit", ""),
                    "Normal Range": getattr(t, "normal_range", ""),
                    "Status":       getattr(t, "status", ""),
                }
                for t in tests
            ]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "⬇️ Download Tests CSV",
                data=df.to_csv(index=False),
                file_name="test_results.csv",
                mime="text/csv",
                use_container_width=True
            )


# ══════════════════════════════════════════
# TAB 4 — DISEASE RISKS
# Feature: 6
# ══════════════════════════════════════════
with tab_risks:
    st.header("⚠️ Disease Risk Assessment")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        risks = getattr(analysis, "disease_risks", []) or []

        if not risks:
            st.success("✅ No disease risks identified.")
        else:
            levels = [
                getattr(r, "risk_level", "Low") or "Low"
                for r in risks
            ]

            # Summary counts
            c1, c2, c3 = st.columns(3)
            c1.metric("🟢 Low Risk",    levels.count("Low"))
            c2.metric("🟡 Medium Risk", levels.count("Medium"))
            c3.metric("🔴 High Risk",   levels.count("High"))

            # Pie chart
            level_counts = {
                "Low":    levels.count("Low"),
                "Medium": levels.count("Medium"),
                "High":   levels.count("High"),
            }
            fig_pie = px.pie(
                names=list(level_counts.keys()),
                values=list(level_counts.values()),
                color=list(level_counts.keys()),
                color_discrete_map={
                    "Low":    "#00cc66",
                    "Medium": "#ffaa00",
                    "High":   "#ff4444",
                },
                title="Risk Level Distribution",
                hole=0.4
            )
            fig_pie.update_layout(
                paper_bgcolor="#0E1117",
                font=dict(color="white"),
                height=300,
                margin=dict(t=40, b=10)
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.divider()
            st.markdown(f"**{len(risks)} risk(s) identified:**")

            RISK_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}

            for risk in risks:
                disease = getattr(risk, "disease", "Unknown") or "Unknown"
                level   = getattr(risk, "risk_level", "Low") or "Low"
                reason  = getattr(risk, "reason", "N/A") or "N/A"
                icon    = RISK_ICONS.get(level, "⚪")

                with st.expander(
                    f"{icon} **{disease}** — {level} Risk"
                ):
                    st.markdown(f"**Risk Level:** {level}")
                    st.markdown(f"**Reason:** {reason}")

            # CSV
            st.divider()
            rows = [
                {
                    "Disease":    getattr(r, "disease", ""),
                    "Risk Level": getattr(r, "risk_level", ""),
                    "Reason":     getattr(r, "reason", ""),
                }
                for r in risks
            ]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "⬇️ Download Risks CSV",
                data=df.to_csv(index=False),
                file_name="disease_risks.csv",
                mime="text/csv",
                use_container_width=True
            )


# ══════════════════════════════════════════
# TAB 5 — MEDICINES
# Feature: 7
# ══════════════════════════════════════════
with tab_medicines:
    st.header("💊 Medicines & Prescriptions")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        medicines = getattr(analysis, "medicines", []) or []

        if not medicines:
            st.warning("No medicines found in this report.")
        else:
            st.markdown(f"**{len(medicines)} medicine(s) found:**")

            for med in medicines:
                m_name  = getattr(med, "name", "Unknown") or "Unknown"
                m_dose  = getattr(med, "dosage", "N/A") or "N/A"
                m_freq  = getattr(med, "frequency", "N/A") or "N/A"
                m_purp  = getattr(med, "purpose", "N/A") or "N/A"

                with st.expander(f"💊 **{m_name}**"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Dosage:** {m_dose}")
                        st.markdown(f"**Frequency:** {m_freq}")
                    with col2:
                        st.markdown(f"**Purpose:** {m_purp}")

            # CSV
            st.divider()
            rows = [
                {
                    "Medicine":  getattr(m, "name", ""),
                    "Dosage":    getattr(m, "dosage", ""),
                    "Frequency": getattr(m, "frequency", ""),
                    "Purpose":   getattr(m, "purpose", ""),
                }
                for m in medicines
            ]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "⬇️ Download Medicines CSV",
                data=df.to_csv(index=False),
                file_name="medicines.csv",
                mime="text/csv",
                use_container_width=True
            )


# ══════════════════════════════════════════
# TAB 6 — DOCTOR NOTES
# Feature: 8
# ══════════════════════════════════════════
with tab_notes:
    st.header("📋 Doctor Notes & Visit History")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        notes = getattr(analysis, "doctor_notes", []) or []

        if not notes:
            st.warning("No doctor notes found in this report.")
        else:
            st.markdown(f"**{len(notes)} note(s) found:**")

            for i, note in enumerate(notes):
                n_text   = getattr(note, "note", "") or ""
                n_date   = getattr(note, "date", None) or "Date not specified"
                n_doctor = (
                    getattr(note, "doctor_name", None) or "Not specified"
                )

                with st.expander(
                    f"📋 Note {i+1} — {n_date} — Dr. {n_doctor}"
                ):
                    col1, col2 = st.columns(2)
                    col1.markdown(f"**Doctor:** {n_doctor}")
                    col2.markdown(f"**Date:** {n_date}")
                    st.divider()
                    st.write(n_text or "No note content.")


# ══════════════════════════════════════════
# TAB 7 — RECOMMENDATIONS
# Feature: 18
# ══════════════════════════════════════════
with tab_recs:
    st.header("✅ Recommendations")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        recs  = getattr(analysis, "recommendations", []) or []
        flags = getattr(analysis, "emergency_flags", []) or []
        follow= getattr(analysis, "follow_up_date", None)

        # Emergency flags first
        if flags:
            st.error("🚨 **Urgent Actions Required:**")
            for flag in flags:
                st.markdown(
                    f'<div class="flag-box">🔴 {flag}</div>',
                    unsafe_allow_html=True
                )
            st.divider()

        if not recs:
            st.warning("No recommendations found.")
        else:
            st.markdown(f"**{len(recs)} recommendation(s):**")
            for i, rec in enumerate(recs, 1):
                st.markdown(
                    f'<div class="rec-box">'
                    f'✅ <b>{i}.</b> {rec}'
                    f'</div>',
                    unsafe_allow_html=True
                )

        # Follow-up
        if follow:
            st.divider()
            st.info(f"📅 **Scheduled Follow-up:** {follow}")

        # Download
        if recs:
            st.divider()
            rec_text = "\n".join(
                f"{i}. {r}" for i, r in enumerate(recs, 1)
            )
            st.download_button(
                "⬇️ Download Recommendations",
                data=rec_text,
                file_name="recommendations.txt",
                mime="text/plain",
                use_container_width=True
            )


# ══════════════════════════════════════════
# TAB 8 — Q&A CHAT
# Feature: 11
# ══════════════════════════════════════════
with tab_qa:
    st.header("💬 Ask Questions About This Report")

    if not st.session_state.get("chain"):
        st.info("📤 Upload and analyze a report first.")
    else:
        st.markdown(
            "Ask anything about the medical report. "
            "The AI answers in **plain English** using only the "
            "uploaded document."
        )
        st.divider()

        # Chat history
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        # Quick questions
        st.markdown("**💡 Quick Questions:**")
        q_cols = st.columns(3)
        quick_qs = [
            "What is the patient's diagnosis?",
            "Which tests are abnormal?",
            "What medicines are prescribed?",
            "What are the main health risks?",
            "When is the follow-up appointment?",
            "Summarize this report simply.",
        ]
        for i, q in enumerate(quick_qs):
            if q_cols[i % 3].button(
                q, key=f"qq_{i}", use_container_width=True
            ):
                st.session_state["_quick_q"] = q
                st.rerun()

        # Handle quick question trigger
        if "_quick_q" in st.session_state:
            q = st.session_state.pop("_quick_q")
            st.session_state["chat_history"].append(
                {"role": "user", "content": q}
            )
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        result = st.session_state["chain"].invoke(
                            {"query": q}
                        )
                        answer = (
                            result.get("result", "")
                            if isinstance(result, dict)
                            else str(result)
                        )
                        st.write(answer)
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as e:
                        err = f"❌ Error: {e}"
                        st.error(err)
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": err}
                        )

        # Free-form input
        user_q = st.chat_input(
            "Type your question here... e.g. What is the hemoglobin level?"
        )
        if user_q:
            st.session_state["chat_history"].append(
                {"role": "user", "content": user_q}
            )
            with st.chat_message("user"):
                st.write(user_q)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        result = st.session_state["chain"].invoke(
                            {"query": user_q}
                        )
                        answer = (
                            result.get("result", "")
                            if isinstance(result, dict)
                            else str(result)
                        )
                        st.write(answer)
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as e:
                        err = f"❌ Error: {e}"
                        st.error(err)
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": err}
                        )

        # Chat controls
        if st.session_state["chat_history"]:
            st.divider()
            col1, col2 = st.columns(2)

            if col1.button(
                "🗑️ Clear Chat", use_container_width=True
            ):
                st.session_state["chat_history"] = []
                st.rerun()

            chat_txt = "\n\n".join(
                f"[{m['role'].upper()}]: {m['content']}"
                for m in st.session_state["chat_history"]
            )
            col2.download_button(
                "⬇️ Download Chat",
                data=chat_txt,
                file_name="chat_history.txt",
                mime="text/plain",
                use_container_width=True
            )


# ══════════════════════════════════════════
# TAB 9 — TRANSLATE
# Feature: 12
# ══════════════════════════════════════════
with tab_translate:
    st.header("🌐 Translate Report Content")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        # Test connectivity once
        if st.session_state["translate_ok"] is None:
            with st.spinner("Testing translation service..."):
                st.session_state["translate_ok"] = test_translation()

        if not st.session_state["translate_ok"]:
            st.error(
                "❌ Google Translate is unreachable. "
                "Check your internet connection."
            )
            if st.button("🔄 Retry Connection", use_container_width=True):
                st.session_state["translate_ok"] = test_translation()
                st.rerun()
        else:
            st.success("✅ Google Translate connected")
            st.divider()

            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("#### ⚙️ Settings")
                target_lang = st.selectbox(
                    "Target Language",
                    options=[
                        l for l in LANGUAGES.keys()
                        if l != "English"
                    ],
                    index=0
                )
                sections = st.multiselect(
                    "Sections to Translate",
                    options=[
                        "Summary",
                        "Recommendations",
                        "Disease Risks",
                        "Doctor Notes",
                        "Emergency Flags",
                    ],
                    default=["Summary", "Recommendations"]
                )
                translate_btn = st.button(
                    "🌐 Translate Now",
                    type="primary",
                    use_container_width=True,
                    disabled=not sections
                )

            with col2:
                st.markdown("#### 📄 Translated Output")

                if not sections:
                    st.warning("Select at least one section.")

                elif translate_btn:
                    with st.spinner(
                        f"Translating to {target_lang}..."
                    ):

                        # Summary
                        if "Summary" in sections:
                            try:
                                summary = (
                                    getattr(analysis, "summary", "") or ""
                                )
                                if summary:
                                    t = translate_text(summary, target_lang)
                                    st.markdown("##### 📋 Summary")
                                    st.info(t)
                                else:
                                    st.warning("No summary available.")
                            except Exception as e:
                                st.error(f"❌ Summary: {e}")

                        # Recommendations
                        if "Recommendations" in sections:
                            try:
                                recs = (
                                    getattr(
                                        analysis, "recommendations", []
                                    ) or []
                                )
                                if recs:
                                    st.markdown(
                                        "##### ✅ Recommendations"
                                    )
                                    t_recs = translate_list(
                                        recs, target_lang
                                    )
                                    for i, r in enumerate(t_recs, 1):
                                        st.markdown(f"{i}. {r}")
                                else:
                                    st.warning("No recommendations.")
                            except Exception as e:
                                st.error(f"❌ Recommendations: {e}")

                        # Disease Risks
                        if "Disease Risks" in sections:
                            try:
                                risks = (
                                    getattr(
                                        analysis, "disease_risks", []
                                    ) or []
                                )
                                if risks:
                                    st.markdown("##### ⚠️ Disease Risks")
                                    RISK_ICONS = {
                                        "Low": "🟢",
                                        "Medium": "🟡",
                                        "High": "🔴"
                                    }
                                    for r in risks:
                                        disease = (
                                            getattr(r, "disease", "") or ""
                                        )
                                        level = (
                                            getattr(
                                                r, "risk_level", "Low"
                                            ) or "Low"
                                        )
                                        reason = (
                                            getattr(r, "reason", "") or ""
                                        )
                                        t_d = translate_text(
                                            disease, target_lang
                                        )
                                        t_r = translate_text(
                                            reason, target_lang
                                        )
                                        icon = RISK_ICONS.get(level, "⚪")
                                        st.markdown(
                                            f"{icon} **{t_d}** "
                                            f"({level}): {t_r}"
                                        )
                                else:
                                    st.warning("No disease risks.")
                            except Exception as e:
                                st.error(f"❌ Disease Risks: {e}")

                        # Doctor Notes
                        if "Doctor Notes" in sections:
                            try:
                                notes = (
                                    getattr(
                                        analysis, "doctor_notes", []
                                    ) or []
                                )
                                if notes:
                                    st.markdown("##### 📋 Doctor Notes")
                                    for i, n in enumerate(notes, 1):
                                        nt = (
                                            getattr(n, "note", "") or ""
                                        )
                                        t_n = translate_text(
                                            nt, target_lang
                                        )
                                        st.markdown(f"**Note {i}:** {t_n}")
                                else:
                                    st.warning("No doctor notes.")
                            except Exception as e:
                                st.error(f"❌ Doctor Notes: {e}")

                        # Emergency Flags
                        if "Emergency Flags" in sections:
                            try:
                                flags = (
                                    getattr(
                                        analysis, "emergency_flags", []
                                    ) or []
                                )
                                if flags:
                                    st.markdown(
                                        "##### 🚨 Emergency Flags"
                                    )
                                    t_flags = translate_list(
                                        flags, target_lang
                                    )
                                    for flag in t_flags:
                                        st.error(f"🔴 {flag}")
                                else:
                                    st.success("No emergency flags.")
                            except Exception as e:
                                st.error(f"❌ Emergency Flags: {e}")

                        st.success(
                            f"✅ Translation to {target_lang} complete!"
                        )
                else:
                    st.info(
                        "👈 Select sections and click **Translate Now**"
                    )


# ══════════════════════════════════════════
# TAB 10 — COMPARE REPORTS
# Feature: 17
# ══════════════════════════════════════════
with tab_compare:
    st.header("🔀 Compare Multiple Reports")

    rpts = valid_reports()

    if len(rpts) < 2:
        st.info(
            "📤 Upload at least **2 reports** in this session to compare.\n\n"
            f"Currently loaded: **{len(rpts)}** report(s)."
        )
    else:
        report_labels = [
            f"{r['patient_name']} — {r['file_name']} — "
            f"{r['timestamp'][:16].replace('T',' ')}"
            for r in rpts
        ]

        col1, col2 = st.columns(2)
        with col1:
            idx_a = st.selectbox(
                "Report A",
                range(len(rpts)),
                format_func=lambda i: report_labels[i],
                key="cmp_a"
            )
        with col2:
            idx_b = st.selectbox(
                "Report B",
                range(len(rpts)),
                format_func=lambda i: report_labels[i],
                index=min(1, len(rpts) - 1),
                key="cmp_b"
            )

        if idx_a == idx_b:
            st.warning("⚠️ Select two different reports.")
        else:
            ana_a = rpts[idx_a]["analysis"]
            ana_b = rpts[idx_b]["analysis"]

            score_a = int(getattr(ana_a, "health_score", 50) or 50)
            score_b = int(getattr(ana_b, "health_score", 50) or 50)
            tests_a = len(getattr(ana_a, "test_results",  []) or [])
            tests_b = len(getattr(ana_b, "test_results",  []) or [])
            risks_a = len(getattr(ana_a, "disease_risks", []) or [])
            risks_b = len(getattr(ana_b, "disease_risks", []) or [])
            meds_a  = len(getattr(ana_a, "medicines",     []) or [])
            meds_b  = len(getattr(ana_b, "medicines",     []) or [])
            flags_a = len(getattr(ana_a, "emergency_flags",[]) or [])
            flags_b = len(getattr(ana_b, "emergency_flags",[]) or [])

            st.divider()
            st.subheader("📊 Side-by-Side Metrics")

            compare_rows = [
                ("🏥 Health Score", score_a, score_b),
                ("🧪 Tests Found",  tests_a, tests_b),
                ("⚠️ Risks Found",  risks_a, risks_b),
                ("💊 Medicines",    meds_a,  meds_b),
                ("🚨 Flags",        flags_a, flags_b),
            ]

            hdr = st.columns([2, 1, 1])
            hdr[0].markdown("**Metric**")
            hdr[1].markdown("**Report A**")
            hdr[2].markdown("**Report B**")

            for metric, va, vb in compare_rows:
                row = st.columns([2, 1, 1])
                row[0].markdown(metric)
                row[1].metric("", va)
                delta = vb - va
                row[2].metric(
                    "",
                    vb,
                    delta=f"{'+' if delta >= 0 else ''}{delta}"
                )

            # Radar chart
            st.divider()
            st.subheader("📡 Radar Chart")

            categories = [
                "Health Score", "Tests", "Risks", "Medicines", "Flags"
            ]
            vals_a = [score_a, tests_a*5, risks_a*10, meds_a*5, flags_a*20]
            vals_b = [score_b, tests_b*5, risks_b*10, meds_b*5, flags_b*20]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=vals_a + [vals_a[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name="Report A",
                line_color="#4a9eff"
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=vals_b + [vals_b[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name="Report B",
                line_color="#ff6644"
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100])
                ),
                paper_bgcolor="#0E1117",
                font=dict(color="white"),
                height=400,
                margin=dict(t=40, b=40)
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            # Summary comparison
            st.divider()
            st.subheader("📋 Summary Comparison")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Report A:**")
                st.info(getattr(ana_a, "summary", "N/A") or "N/A")
            with c2:
                st.markdown("**Report B:**")
                st.info(getattr(ana_b, "summary", "N/A") or "N/A")


# ══════════════════════════════════════════
# TAB 11 — TRENDS
# Features: 13, 14
# ══════════════════════════════════════════
with tab_trend:
    st.header("📈 Health Trend Analyzer")

    rpts        = valid_reports()
    all_patients = list_all_patients()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("👤 Select Patient")

        patient_options = sorted(set(
            [r["patient_name"] for r in rpts] + all_patients
        ))

        if patient_options:
            selected_patient = st.selectbox(
                "Patient",
                options=patient_options,
                label_visibility="collapsed"
            )
        else:
            selected_patient = st.text_input(
                "Enter patient name",
                placeholder="e.g. John Doe"
            )

        load_btn = st.button(
            "📈 Load Trends",
            type="primary",
            use_container_width=True
        )

    with col2:
        if rpts:
            st.subheader("📊 Session Reports")
            rows = []
            for r in rpts:
                a = r.get("analysis")
                if a:
                    rows.append({
                        "Patient": r.get("patient_name", "N/A"),
                        "File":    r.get("file_name", "N/A"),
                        "Time":    (
                            r.get("timestamp", "")[:16]
                            .replace("T", " ")
                            if r.get("timestamp") else "N/A"
                        ),
                        "Score":   getattr(a, "health_score", "N/A"),
                        "Tests":   len(getattr(a, "test_results", []) or []),
                        "Risks":   len(getattr(a, "disease_risks",[]) or []),
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

    if load_btn and selected_patient:
        with st.spinner(f"Loading trends for '{selected_patient}'..."):
            try:
                saved = load_patient_reports(selected_patient)
                if not saved:
                    st.warning(
                        f"No saved records found for '{selected_patient}'."
                    )
                else:
                    st.success(f"✅ {len(saved)} record(s) found")

                    fig = plot_trend(saved, selected_patient)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("Could not generate trend chart.")

                    # Historical table
                    st.subheader("📋 Historical Records")
                    hist = []
                    for rec in saved:
                        a = rec.get("analysis", {})
                        hist.append({
                            "Timestamp": (
                                rec.get("timestamp", "")[:16]
                                .replace("T", " ")
                            ),
                            "Score": a.get("health_score", "N/A"),
                            "Tests": len(a.get("test_results",  []) or []),
                            "Risks": len(a.get("disease_risks", []) or []),
                            "Flags": len(a.get("emergency_flags",[]) or []),
                        })
                    if hist:
                        st.dataframe(
                            pd.DataFrame(hist),
                            use_container_width=True
                        )

            except Exception as e:
                st.error(f"❌ Trend error: {e}")


# ══════════════════════════════════════════
# TAB 12 — EXPORT PDF
# Feature: 15
# ══════════════════════════════════════════
with tab_pdf:
    st.header("📄 Export Report as PDF")

    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("📤 Upload and analyze a report first.")
    else:
        st.markdown(
            "Generate a professional **15-section PDF report** "
            "with all extracted medical information."
        )

        col1, col2 = st.columns(2)
        with col1:
            include_tests = st.checkbox("Include Test Results",  value=True)
            include_risks = st.checkbox("Include Disease Risks", value=True)
        with col2:
            include_meds  = st.checkbox("Include Medicines",     value=True)
            include_notes = st.checkbox("Include Doctor Notes",  value=True)

        st.divider()

        gen_btn = st.button(
            "📄 Generate PDF",
            type="primary",
            use_container_width=True
        )

        if gen_btn:
            with st.spinner("Generating PDF..."):
                try:
                    pdf_bytes = generate_pdf_report(
                        analysis=analysis,
                        include_tests=include_tests,
                        include_risks=include_risks,
                        include_meds=include_meds,
                        include_notes=include_notes
                    )

                    patient  = getattr(analysis, "patient_info", None)
                    p_name   = getattr(patient, "name", "report") or "report"
                    safe_nm  = p_name.replace(" ", "_").lower()
                    date_str = datetime.datetime.now().strftime("%Y%m%d")
                    filename = f"medical_report_{safe_nm}_{date_str}.pdf"

                    st.download_button(
                        label="⬇️ Download PDF",
                        data=pdf_bytes,
                        file_name=filename,
                        mime="application/pdf",
                        use_container_width=True
                    )
                    st.success(f"✅ PDF ready: **{filename}**")
                    st.info(
                        "📄 PDF includes: Title · Emergency Flags · "
                        "Patient Info · Health Score · Summary · "
                        "Tests · Risks · Medicines · Notes · "
                        "Recommendations · Statistics · Disclaimer"
                    )

                except Exception as e:
                    st.error(f"❌ PDF error: {e}")


# ══════════════════════════════════════════
# TAB 13 — PROFILE
# Features: 16, 20
# ══════════════════════════════════════════
with tab_profile:
    st.header("👤 User Profile")

    username = get_current_user()
    st.markdown(f"**Logged in as:** `{username}`")
    st.divider()

    profile_ui()

    st.divider()
    st.subheader("📊 Session Statistics")

    rpts = valid_reports()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reports Analyzed", len(rpts))
    c2.metric("Chat Messages",    len(st.session_state["chat_history"]))
    c3.metric(
        "Model",
        st.session_state["model"].split("/")[-1]
    )
    c4.metric("Language", st.session_state["language"])

    if rpts:
        scores = []
        for r in rpts:
            try:
                s = int(
                    getattr(r["analysis"], "health_score", 50) or 50
                )
                scores.append(s)
            except Exception:
                scores.append(50)

        avg = sum(scores) / len(scores)
        st.metric(
            "Average Health Score (Session)",
            f"{avg:.1f}/100"
        )

        # Mini score chart
        fig_scores = px.line(
            x=list(range(1, len(scores)+1)),
            y=scores,
            markers=True,
            title="Health Scores This Session",
            labels={"x": "Report #", "y": "Score"}
        )
        fig_scores.update_layout(
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font=dict(color="white"),
            height=250,
            margin=dict(t=40, b=20)
        )
        fig_scores.add_hline(
            y=70, line_dash="dot",
            line_color="green",
            annotation_text="Good"
        )
        fig_scores.add_hline(
            y=40, line_dash="dot",
            line_color="orange",
            annotation_text="Fair"
        )
        st.plotly_chart(fig_scores, use_container_width=True)

    st.divider()
    st.subheader("🗂️ All Saved Patients")
    all_pts = list_all_patients()
    if all_pts:
        for p in all_pts:
            col1, col2 = st.columns([3, 1])
            col1.markdown(f"👤 **{p}**")
            try:
                recs = load_patient_reports(p)
                col2.markdown(f"`{len(recs)} report(s)`")
            except Exception:
                col2.markdown("`N/A`")
    else:
        st.info("No saved patient data yet.")