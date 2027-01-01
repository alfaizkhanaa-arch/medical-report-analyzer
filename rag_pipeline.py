import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import gc
import re
import json
import time
import tempfile
import chromadb
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts  import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.documents import Document

from ocr_processor import extract_text_with_ocr, TESSERACT_FOUND
from models import (
    MedicalAnalysis, PatientInfo, TestResult,
    DiseaseRisk, MedicineInfo, DoctorVisitNote
)

load_dotenv()


# ─────────────────────────────────────────
# EMBEDDINGS
# ─────────────────────────────────────────
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# ─────────────────────────────────────────
# VECTORSTORE — EPHEMERAL (PURE RAM)
# ─────────────────────────────────────────
def stop_vectorstore(vectorstore=None):
    """
    Release ephemeral vectorstore from memory.
    No files to delete — purely in RAM.
    """
    if vectorstore is not None:
        try:
            vectorstore._client.clear_system_cache()
        except Exception:
            pass
        try:
            vectorstore._client._system.stop()
        except Exception:
            pass
    gc.collect()
    time.sleep(0.3)


def create_vectorstore(chunks, old_vectorstore=None):
    """
    Create a pure in-memory ChromaDB using EphemeralClient.
    - No persist_directory
    - No chroma_db folder ever created
    - No default_tenant error
    - Lives only in RAM
    """
    stop_vectorstore(old_vectorstore)

    embeddings = get_embeddings()

    # EphemeralClient = RAM only, never touches disk
    client = chromadb.EphemeralClient()

    vectorstore = Chroma(
        client=client,
        embedding_function=embeddings,
    )

    vectorstore.add_documents(chunks)

    print(f"✅ EphemeralClient vectorstore: {len(chunks)} chunks")
    return vectorstore


# ─────────────────────────────────────────
# LOAD REPORT
# ─────────────────────────────────────────
def load_report(uploaded_file) -> list:
    """
    Accepts Streamlit UploadedFile.
    Returns raw LangChain Documents — NOT chunked.
    Call split_documents() after this.
    """
    suffix = ".pdf" if uploaded_file.name.lower().endswith(".pdf") else ".txt"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    docs = []
    try:
        if suffix == ".pdf":
            loader = PyMuPDFLoader(tmp_path)
            docs   = loader.load()

            # Sparse text → try OCR
            total_text = " ".join(d.page_content for d in docs).strip()
            if len(total_text) < 100 and TESSERACT_FOUND:
                print("⚠️ Sparse PDF — switching to OCR")
                ocr_text = extract_text_with_ocr(tmp_path)
                if ocr_text.strip():
                    docs = [Document(
                        page_content=ocr_text,
                        metadata={"source": uploaded_file.name}
                    )]
        else:
            text = uploaded_file.getvalue().decode("utf-8", errors="replace")
            docs = [Document(
                page_content=text,
                metadata={"source": uploaded_file.name}
            )]

    except Exception as e:
        print(f"⚠️ load_report error: {e}")
        docs = []

    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    print(f"✅ Loaded {len(docs)} pages from {uploaded_file.name}")
    return docs


# ─────────────────────────────────────────
# SPLIT DOCUMENTS
# ─────────────────────────────────────────
def split_documents(docs: list) -> list:
    """
    Accepts raw Documents.
    Returns chunked Documents ready for vectorstore.
    """
    if not docs:
        print("⚠️ split_documents: empty input")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Split into {len(chunks)} chunks")
    return chunks


# ─────────────────────────────────────────
# FALLBACK — never return None
# ─────────────────────────────────────────
def fallback_analysis() -> MedicalAnalysis:
    return MedicalAnalysis(
        patient_info=PatientInfo(
            name="Unknown",
            age=None,
            gender=None,
            blood_group=None
        ),
        summary="Could not extract structured data from this report.",
        health_score=50,
        test_results=[],
        disease_risks=[],
        medicines=[],
        doctor_notes=[],
        recommendations=["Please consult a doctor for proper analysis."],
        follow_up_date=None,
        emergency_flags=[]
    )


# ─────────────────────────────────────────
# 3-LAYER JSON PARSER
# ─────────────────────────────────────────
def extract_json(text: str):
    # Layer 1: direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Layer 2: markdown code block
    match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except Exception:
            pass

    # Layer 3: first { ... } in text
    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    return None


# ─────────────────────────────────────────
# PROMPT 1 — MEDICAL ANALYSIS
# Used by: build_analysis_chain() → analyze_report()
# Returns: structured JSON
# ─────────────────────────────────────────
MEDICAL_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an expert medical AI assistant. Analyze the medical report carefully.

Context from medical report:
{context}

Task: {question}

Return ONLY valid JSON — no extra text, no explanation, no markdown:
{{
  "patient_info": {{
    "name": "string or null",
    "age": "string or null",
    "gender": "string or null",
    "blood_group": "string or null"
  }},
  "summary": "2-3 sentence plain-English summary",
  "health_score": 0-100,
  "test_results": [
    {{
      "test_name": "string",
      "value": "string",
      "unit": "string or null",
      "normal_range": "string or null",
      "status": "Normal | High | Low | Critical"
    }}
  ],
  "disease_risks": [
    {{
      "disease": "string",
      "risk_level": "Low | Medium | High",
      "reason": "string"
    }}
  ],
  "medicines": [
    {{
      "name": "string",
      "dosage": "string or null",
      "frequency": "string or null",
      "purpose": "string or null"
    }}
  ],
  "doctor_notes": [
    {{
      "note": "string",
      "date": "string or null",
      "doctor_name": "string or null"
    }}
  ],
  "recommendations": ["string"],
  "follow_up_date": "string or null",
  "emergency_flags": ["string"]
}}
"""
)


# ─────────────────────────────────────────
# PROMPT 2 — CONVERSATIONAL Q&A
# Used by: build_qa_chain()
# Returns: plain English answer (NO JSON)
# ─────────────────────────────────────────
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful and friendly medical assistant.

Answer the question clearly and concisely in plain English
based ONLY on the medical report provided below.

Rules:
- Do NOT return JSON
- Do NOT use code blocks or bullet formatting
- Write naturally like a doctor explaining to a patient
- Keep your answer to 2-5 sentences
- If the information is not in the report, say:
  "This information is not available in the uploaded report."

Medical Report:
{context}

Question: {question}

Answer:"""
)


# ─────────────────────────────────────────
# BUILD ANALYSIS CHAIN
# For structured JSON extraction only
# ─────────────────────────────────────────
def build_analysis_chain(
    vectorstore,
    model: str = "llama-3.3-70b-versatile",
    groq_api_key: str = None
):
    """
    Builds RetrievalQA chain with MEDICAL_PROMPT.
    Use for one-shot structured analysis → JSON output.
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0.1      # low temp for consistent JSON
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 6}
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": MEDICAL_PROMPT},
        return_source_documents=False
    )

    print("✅ Analysis chain built (JSON output)")
    return chain


# ─────────────────────────────────────────
# BUILD Q&A CHAIN
# For free-text conversational chat only
# ─────────────────────────────────────────
def build_qa_chain(
    vectorstore,
    model: str = "llama-3.3-70b-versatile",
    groq_api_key: str = None
):
    """
    Builds RetrievalQA chain with QA_PROMPT.
    Use for chat tab → plain English answers, NO JSON.
    """
    api_key = groq_api_key or os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0.3      # slightly higher for natural responses
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=False
    )

    print("✅ Q&A chain built (plain English output)")
    return chain


# ─────────────────────────────────────────
# ANALYZE REPORT — always returns MedicalAnalysis
# ─────────────────────────────────────────
def analyze_report(
    vectorstore,
    model: str = "llama-3.3-70b-versatile",
    groq_api_key: str = None
) -> MedicalAnalysis:
    """
    One-shot structured analysis.
    Builds analysis chain → invokes → parses JSON → Pydantic.
    Always returns MedicalAnalysis — never None.
    """
    try:
        chain = build_analysis_chain(
            vectorstore=vectorstore,
            model=model,
            groq_api_key=groq_api_key
        )

        question = (
            "Extract ALL medical information: patient details, "
            "test results, disease risks, medicines, doctor notes, "
            "recommendations, follow-up date, and emergency flags."
        )

        result = chain.invoke({"query": question})
        raw    = (
            result.get("result", "")
            if isinstance(result, dict)
            else str(result)
        )

        data = extract_json(raw)
        if data is None:
            print("⚠️ JSON parse failed — using fallback")
            return fallback_analysis()

        try:
            analysis = MedicalAnalysis(
                patient_info=PatientInfo(
                    name=data.get("patient_info", {}).get("name"),
                    age=data.get("patient_info", {}).get("age"),
                    gender=data.get("patient_info", {}).get("gender"),
                    blood_group=data.get("patient_info", {}).get("blood_group")
                ),
                summary=data.get("summary", ""),
                health_score=int(data.get("health_score", 50)),
                test_results=[
                    TestResult(**t)
                    for t in data.get("test_results", [])
                ],
                disease_risks=[
                    DiseaseRisk(**d)
                    for d in data.get("disease_risks", [])
                ],
                medicines=[
                    MedicineInfo(**m)
                    for m in data.get("medicines", [])
                ],
                doctor_notes=[
                    DoctorVisitNote(**n)
                    for n in data.get("doctor_notes", [])
                ],
                recommendations=data.get("recommendations", []),
                follow_up_date=data.get("follow_up_date"),
                emergency_flags=data.get("emergency_flags", [])
            )
            print("✅ MedicalAnalysis built successfully")
            return analysis

        except Exception as e:
            print(f"⚠️ Pydantic build failed: {e}")
            return fallback_analysis()

    except Exception as e:
        print(f"⚠️ analyze_report error: {e}")
        return fallback_analysis()