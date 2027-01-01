import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import datetime
from fpdf import FPDF

from models import MedicalAnalysis


# ─────────────────────────────────────────
# LATIN-1 CLEANER — required for FPDF2
# Emoji and unicode chars crash FPDF2
# Always pass text through clean() first
# ─────────────────────────────────────────
def clean(text) -> str:
    """Strip any character that FPDF2/Helvetica cannot encode."""
    if text is None:
        return ""
    return str(text).encode("latin-1", errors="ignore").decode("latin-1")


# ─────────────────────────────────────────
# FPDF SUBCLASS WITH HEADER/FOOTER
# ─────────────────────────────────────────
class MedicalPDF(FPDF):

    def __init__(self, patient_name: str = "Patient"):
        super().__init__()
        self.patient_name = clean(patient_name)
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)

    def header(self):
        # Blue header bar
        self.set_fill_color(30, 80, 160)
        self.rect(0, 0, 210, 18, "F")

        self.set_font("Helvetica", "B", 13)
        self.set_text_color(255, 255, 255)
        self.set_y(4)
        self.cell(0, 10, clean("Medical Report Analysis"), align="C", ln=True)
        self.set_text_color(0, 0, 0)
        self.ln(6)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        self.cell(0, 10,
            clean(f"Generated: {date_str}  |  Page {self.page_no()}  |  AI-Generated — Not a substitute for professional medical advice"),
            align="C"
        )
        self.set_text_color(0, 0, 0)


# ─────────────────────────────────────────
# SAFE CELL / MULTI_CELL WRAPPERS
# ─────────────────────────────────────────
def sc(pdf: MedicalPDF, w, h, text, **kwargs):
    """Safe cell — always cleans text before writing."""
    pdf.cell(w, h, clean(text), **kwargs)


def smc(pdf: MedicalPDF, w, h, text, **kwargs):
    """Safe multi_cell — always cleans text before writing."""
    pdf.multi_cell(w, h, clean(text), **kwargs)


# ─────────────────────────────────────────
# SECTION TITLE HELPER
# ─────────────────────────────────────────
def section_title(pdf: MedicalPDF, title: str):
    """Render a colored section header bar."""
    pdf.ln(3)
    pdf.set_fill_color(230, 240, 255)
    pdf.set_draw_color(30, 80, 160)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 50, 120)
    pdf.cell(0, 9, clean(f"  {title}"), ln=True, fill=True, border="LB")
    pdf.set_text_color(0, 0, 0)
    pdf.set_draw_color(0, 0, 0)
    pdf.ln(2)


# ─────────────────────────────────────────
# KEY-VALUE ROW HELPER
# ─────────────────────────────────────────
def kv_row(pdf: MedicalPDF, label: str, value: str, zebra: bool = False):
    """Render one label: value row with optional zebra shading."""
    if zebra:
        pdf.set_fill_color(245, 248, 255)
        fill = True
    else:
        fill = False

    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(55, 7, clean(label + ":"), fill=fill)
    pdf.set_font("Helvetica", "", 9)
    smc(pdf, 0, 7, value if value else "N/A", fill=fill)


# ─────────────────────────────────────────
# STATUS COLOR HELPER
# ─────────────────────────────────────────
def status_color(pdf: MedicalPDF, status: str):
    """Set text color based on test/risk status."""
    s = (status or "Normal").strip()
    if s == "Normal":
        pdf.set_text_color(0, 160, 0)
    elif s == "High":
        pdf.set_text_color(200, 0, 0)
    elif s == "Low":
        pdf.set_text_color(200, 120, 0)
    elif s == "Critical":
        pdf.set_text_color(150, 0, 200)
    else:
        pdf.set_text_color(80, 80, 80)


def reset_color(pdf: MedicalPDF):
    pdf.set_text_color(0, 0, 0)


# ─────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────
def generate_pdf_report(
    analysis: MedicalAnalysis,
    include_tests: bool = True,
    include_risks: bool = True,
    include_meds:  bool = True,
    include_notes: bool = True,
) -> bytes:
    """
    Generate a full PDF report from a MedicalAnalysis object.
    Returns raw PDF bytes (ready for st.download_button).
    All text is cleaned through clean() to avoid FPDF2 encoding errors.
    """

    # ── Unpack analysis safely ──
    patient      = getattr(analysis, "patient_info", None)
    p_name       = getattr(patient, "name", "Unknown") or "Unknown"
    p_age        = getattr(patient, "age", "N/A") or "N/A"
    p_gender     = getattr(patient, "gender", "N/A") or "N/A"
    p_blood      = getattr(patient, "blood_group", "N/A") or "N/A"
    summary      = getattr(analysis, "summary", "") or ""
    health_score = getattr(analysis, "health_score", 50) or 50
    test_results = getattr(analysis, "test_results", []) or []
    disease_risks= getattr(analysis, "disease_risks", []) or []
    medicines    = getattr(analysis, "medicines", []) or []
    doctor_notes = getattr(analysis, "doctor_notes", []) or []
    recommendations = getattr(analysis, "recommendations", []) or []
    follow_up    = getattr(analysis, "follow_up_date", None)
    flags        = getattr(analysis, "emergency_flags", []) or []

    # ── Create PDF ──
    pdf = MedicalPDF(patient_name=p_name)
    pdf.add_page()

    # ══════════════════════════════════════
    # SECTION 1 — REPORT TITLE
    # ══════════════════════════════════════
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(30, 80, 160)
    pdf.cell(0, 12, clean("AI Medical Report Analysis"), ln=True, align="C")
    pdf.set_text_color(0, 0, 0)

    date_str = datetime.datetime.now().strftime("%B %d, %Y at %H:%M")
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(0, 6, clean(f"Report generated on {date_str}"), ln=True, align="C")
    pdf.ln(4)

    # ══════════════════════════════════════
    # SECTION 2 — EMERGENCY FLAGS
    # ══════════════════════════════════════
    if flags:
        pdf.set_fill_color(255, 220, 220)
        pdf.set_draw_color(200, 0, 0)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(180, 0, 0)
        pdf.cell(0, 8, clean("  EMERGENCY FLAGS DETECTED"), ln=True, fill=True, border=1)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("Helvetica", "", 9)
        for flag in flags:
            pdf.cell(0, 6, clean(f"  * {flag}"), ln=True)
        pdf.ln(3)
        pdf.set_draw_color(0, 0, 0)

    # ══════════════════════════════════════
    # SECTION 3 — PATIENT INFORMATION
    # ══════════════════════════════════════
    section_title(pdf, "PATIENT INFORMATION")

    kv_row(pdf, "Name",        p_name,    zebra=False)
    kv_row(pdf, "Age",         str(p_age),zebra=True)
    kv_row(pdf, "Gender",      p_gender,  zebra=False)
    kv_row(pdf, "Blood Group", p_blood,   zebra=True)

    if follow_up:
        kv_row(pdf, "Follow-up Date", str(follow_up), zebra=False)

    pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 4 — HEALTH SCORE
    # ══════════════════════════════════════
    section_title(pdf, "HEALTH SCORE")

    score_int = int(health_score)

    # Score number
    pdf.set_font("Helvetica", "B", 28)
    if score_int >= 70:
        pdf.set_text_color(0, 160, 0)
    elif score_int >= 40:
        pdf.set_text_color(200, 120, 0)
    else:
        pdf.set_text_color(200, 0, 0)
    pdf.cell(0, 14, clean(f"{score_int} / 100"), ln=True, align="C")
    reset_color(pdf)

    # Progress bar
    bar_w = 160
    bar_x = (210 - bar_w) / 2
    bar_y = pdf.get_y()
    bar_h = 6

    # Background
    pdf.set_fill_color(220, 220, 220)
    pdf.rect(bar_x, bar_y, bar_w, bar_h, "F")

    # Fill
    fill_w = int(bar_w * score_int / 100)
    if score_int >= 70:
        pdf.set_fill_color(0, 160, 0)
    elif score_int >= 40:
        pdf.set_fill_color(200, 120, 0)
    else:
        pdf.set_fill_color(200, 0, 0)
    pdf.rect(bar_x, bar_y, fill_w, bar_h, "F")

    pdf.ln(bar_h + 4)

    # Label
    pdf.set_font("Helvetica", "I", 9)
    if score_int >= 70:
        label = "Good Health"
    elif score_int >= 40:
        label = "Fair Health — Monitor Carefully"
    else:
        label = "Poor Health — Immediate Attention Required"
    pdf.cell(0, 6, clean(label), ln=True, align="C")
    pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 5 — SUMMARY
    # ══════════════════════════════════════
    section_title(pdf, "CLINICAL SUMMARY")
    pdf.set_font("Helvetica", "", 9)
    smc(pdf, 0, 6, summary or "No summary available.")
    pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 6 — TEST RESULTS
    # ══════════════════════════════════════
    if include_tests:
        section_title(pdf, f"TEST RESULTS  ({len(test_results)} found)")

        if not test_results:
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 6, clean("No test results found."), ln=True)
        else:
            # Table header
            pdf.set_fill_color(30, 80, 160)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(55, 7, clean("Test Name"),    fill=True, border=1)
            pdf.cell(30, 7, clean("Value"),        fill=True, border=1)
            pdf.cell(20, 7, clean("Unit"),         fill=True, border=1)
            pdf.cell(45, 7, clean("Normal Range"), fill=True, border=1)
            pdf.cell(30, 7, clean("Status"),       fill=True, border=1, ln=True)
            reset_color(pdf)

            # Table rows
            for i, t in enumerate(test_results):
                t_name   = getattr(t, "test_name", "") or ""
                t_value  = getattr(t, "value", "") or ""
                t_unit   = getattr(t, "unit", "") or ""
                t_range  = getattr(t, "normal_range", "") or ""
                t_status = getattr(t, "status", "Normal") or "Normal"

                if i % 2 == 0:
                    pdf.set_fill_color(245, 248, 255)
                else:
                    pdf.set_fill_color(255, 255, 255)

                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(0, 0, 0)
                pdf.cell(55, 6, clean(t_name),  fill=True, border=1)
                pdf.cell(30, 6, clean(t_value), fill=True, border=1)
                pdf.cell(20, 6, clean(t_unit),  fill=True, border=1)
                pdf.cell(45, 6, clean(t_range), fill=True, border=1)

                status_color(pdf, t_status)
                pdf.set_font("Helvetica", "B", 8)
                pdf.cell(30, 6, clean(t_status), fill=True, border=1, ln=True)
                reset_color(pdf)

        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 7 — DISEASE RISKS
    # ══════════════════════════════════════
    if include_risks:
        section_title(pdf, f"DISEASE RISK ASSESSMENT  ({len(disease_risks)} found)")

        if not disease_risks:
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 6, clean("No disease risks identified."), ln=True)
        else:
            # Table header
            pdf.set_fill_color(30, 80, 160)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(60, 7, clean("Disease"),    fill=True, border=1)
            pdf.cell(30, 7, clean("Risk Level"), fill=True, border=1)
            pdf.cell(90, 7, clean("Reason"),     fill=True, border=1, ln=True)
            reset_color(pdf)

            for i, r in enumerate(disease_risks):
                r_disease = getattr(r, "disease", "") or ""
                r_level   = getattr(r, "risk_level", "Low") or "Low"
                r_reason  = getattr(r, "reason", "") or ""

                if i % 2 == 0:
                    pdf.set_fill_color(245, 248, 255)
                else:
                    pdf.set_fill_color(255, 255, 255)

                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(0, 0, 0)

                # Save Y before multi_cell
                row_y = pdf.get_y()
                row_x = pdf.get_x()

                pdf.cell(60, 6, clean(r_disease), fill=True, border=1)

                # Risk level colored
                if r_level == "Low":
                    pdf.set_text_color(0, 160, 0)
                elif r_level == "Medium":
                    pdf.set_text_color(200, 120, 0)
                else:
                    pdf.set_text_color(200, 0, 0)
                pdf.set_font("Helvetica", "B", 8)
                pdf.cell(30, 6, clean(r_level), fill=True, border=1)
                reset_color(pdf)

                pdf.set_font("Helvetica", "", 8)
                pdf.cell(90, 6, clean(r_reason[:80]), fill=True, border=1, ln=True)

        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 8 — MEDICINES
    # ══════════════════════════════════════
    if include_meds:
        section_title(pdf, f"MEDICINES & PRESCRIPTIONS  ({len(medicines)} found)")

        if not medicines:
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 6, clean("No medicines found."), ln=True)
        else:
            # Table header
            pdf.set_fill_color(30, 80, 160)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(50, 7, clean("Medicine"),  fill=True, border=1)
            pdf.cell(35, 7, clean("Dosage"),    fill=True, border=1)
            pdf.cell(35, 7, clean("Frequency"), fill=True, border=1)
            pdf.cell(60, 7, clean("Purpose"),   fill=True, border=1, ln=True)
            reset_color(pdf)

            for i, m in enumerate(medicines):
                m_name  = getattr(m, "name", "") or ""
                m_dose  = getattr(m, "dosage", "") or ""
                m_freq  = getattr(m, "frequency", "") or ""
                m_purp  = getattr(m, "purpose", "") or ""

                if i % 2 == 0:
                    pdf.set_fill_color(245, 248, 255)
                else:
                    pdf.set_fill_color(255, 255, 255)

                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(0, 0, 0)
                pdf.cell(50, 6, clean(m_name[:28]), fill=True, border=1)
                pdf.cell(35, 6, clean(m_dose[:20]), fill=True, border=1)
                pdf.cell(35, 6, clean(m_freq[:20]), fill=True, border=1)
                pdf.cell(60, 6, clean(m_purp[:35]), fill=True, border=1, ln=True)

        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 9 — DOCTOR NOTES
    # ══════════════════════════════════════
    if include_notes:
        section_title(pdf, f"DOCTOR NOTES  ({len(doctor_notes)} found)")

        if not doctor_notes:
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 6, clean("No doctor notes found."), ln=True)
        else:
            for i, note in enumerate(doctor_notes):
                n_text   = getattr(note, "note", "") or ""
                n_date   = getattr(note, "date", "") or "Date not specified"
                n_doctor = getattr(note, "doctor_name", "") or "Not specified"

                # Note box
                pdf.set_fill_color(250, 250, 240)
                pdf.set_font("Helvetica", "B", 9)
                pdf.cell(0, 6,
                    clean(f"Note {i+1}  |  {n_date}  |  Dr. {n_doctor}"),
                    fill=True, border="LTR", ln=True
                )
                pdf.set_font("Helvetica", "", 8)
                smc(pdf, 0, 5, n_text, border="LBR", fill=True)
                pdf.ln(2)

        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 10 — RECOMMENDATIONS
    # ══════════════════════════════════════
    section_title(pdf, f"RECOMMENDATIONS  ({len(recommendations)} items)")

    if not recommendations:
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 6, clean("No recommendations available."), ln=True)
    else:
        pdf.set_font("Helvetica", "", 9)
        for i, rec in enumerate(recommendations):
            pdf.cell(8, 6, clean(f"{i+1}."), )
            smc(pdf, 0, 6, str(rec))
        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 11 — STATISTICS SUMMARY BOX
    # ══════════════════════════════════════
    section_title(pdf, "REPORT STATISTICS")

    stats = [
        ("Health Score",       f"{score_int}/100"),
        ("Tests Found",        str(len(test_results))),
        ("Disease Risks",      str(len(disease_risks))),
        ("Medicines",          str(len(medicines))),
        ("Doctor Notes",       str(len(doctor_notes))),
        ("Recommendations",    str(len(recommendations))),
        ("Emergency Flags",    str(len(flags))),
        ("Follow-up Date",     str(follow_up) if follow_up else "Not specified"),
    ]

    for j, (lbl, val) in enumerate(stats):
        kv_row(pdf, lbl, val, zebra=(j % 2 == 0))

    pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 12 — TEST STATUS SUMMARY
    # ══════════════════════════════════════
    if include_tests and test_results:
        section_title(pdf, "TEST STATUS SUMMARY")

        statuses = [getattr(t, "status", "Normal") or "Normal" for t in test_results]
        counts = {
            "Normal":   statuses.count("Normal"),
            "High":     statuses.count("High"),
            "Low":      statuses.count("Low"),
            "Critical": statuses.count("Critical"),
        }

        col_w = 40
        pdf.set_font("Helvetica", "B", 9)
        for label, count in counts.items():
            status_color(pdf, label)
            pdf.cell(col_w, 7, clean(f"{label}: {count}"), border=1, align="C")
        reset_color(pdf)
        pdf.ln(9)
        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 13 — RISK LEVEL SUMMARY
    # ══════════════════════════════════════
    if include_risks and disease_risks:
        section_title(pdf, "RISK LEVEL SUMMARY")

        levels = [getattr(r, "risk_level", "Low") or "Low" for r in disease_risks]
        risk_counts = {
            "Low":    levels.count("Low"),
            "Medium": levels.count("Medium"),
            "High":   levels.count("High"),
        }

        col_w = 53
        pdf.set_font("Helvetica", "B", 9)
        for label, count in risk_counts.items():
            status_color(pdf, label)
            pdf.cell(col_w, 7, clean(f"{label} Risk: {count}"), border=1, align="C")
        reset_color(pdf)
        pdf.ln(9)
        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 14 — EMERGENCY FLAGS DETAIL
    # ══════════════════════════════════════
    if flags:
        section_title(pdf, f"EMERGENCY FLAGS DETAIL  ({len(flags)} flags)")
        pdf.set_fill_color(255, 230, 230)
        for flag in flags:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(180, 0, 0)
            pdf.cell(0, 6, clean(f"  [ALERT] {flag}"), fill=True, ln=True)
        reset_color(pdf)
        pdf.ln(3)

    # ══════════════════════════════════════
    # SECTION 15 — DISCLAIMER
    # ══════════════════════════════════════
    pdf.ln(5)
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font("Helvetica", "I", 7)
    pdf.set_text_color(100, 100, 100)
    smc(pdf, 0, 5,
        "DISCLAIMER: This report is generated by an AI system for informational purposes only. "
        "It is NOT a substitute for professional medical diagnosis, advice, or treatment. "
        "Always consult a qualified healthcare provider for medical decisions. "
        "Emergency flags detected by this system should be verified by a licensed physician immediately.",
        fill=True, border=1
    )
    reset_color(pdf)

    # ── Return PDF bytes ──
    return bytes(pdf.output())