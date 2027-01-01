import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import json
import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from models import MedicalAnalysis

# ─────────────────────────────────────────
# STORAGE CONFIG
# ─────────────────────────────────────────
TRENDS_DIR = "./patient_trends"
os.makedirs(TRENDS_DIR, exist_ok=True)


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
def _safe_filename(name: str) -> str:
    """Convert patient name to a safe filename."""
    return "".join(
        c if c.isalnum() or c in ("_", "-") else "_"
        for c in name.strip().lower()
    )


def _get_patient_file(patient_name: str) -> str:
    """Return the JSON file path for a given patient."""
    safe = _safe_filename(patient_name)
    return os.path.join(TRENDS_DIR, f"{safe}.json")


# ─────────────────────────────────────────
# SERIALIZE MedicalAnalysis → dict
# ─────────────────────────────────────────
def _analysis_to_dict(analysis: MedicalAnalysis) -> dict:
    """
    Convert a MedicalAnalysis Pydantic model to a
    plain dict safe for JSON serialization.
    """
    try:
        patient = getattr(analysis, "patient_info", None)
        test_results = getattr(analysis, "test_results", []) or []
        disease_risks = getattr(analysis, "disease_risks", []) or []
        medicines = getattr(analysis, "medicines", []) or []
        doctor_notes = getattr(analysis, "doctor_notes", []) or []

        return {
            "patient_info": {
                "name":        getattr(patient, "name", None),
                "age":         getattr(patient, "age", None),
                "gender":      getattr(patient, "gender", None),
                "blood_group": getattr(patient, "blood_group", None),
            },
            "summary":      getattr(analysis, "summary", ""),
            "health_score": getattr(analysis, "health_score", 50),
            "test_results": [
                {
                    "test_name":    getattr(t, "test_name", ""),
                    "value":        getattr(t, "value", ""),
                    "unit":         getattr(t, "unit", ""),
                    "normal_range": getattr(t, "normal_range", ""),
                    "status":       getattr(t, "status", "Normal"),
                }
                for t in test_results
            ],
            "disease_risks": [
                {
                    "disease":    getattr(r, "disease", ""),
                    "risk_level": getattr(r, "risk_level", "Low"),
                    "reason":     getattr(r, "reason", ""),
                }
                for r in disease_risks
            ],
            "medicines": [
                {
                    "name":      getattr(m, "name", ""),
                    "dosage":    getattr(m, "dosage", ""),
                    "frequency": getattr(m, "frequency", ""),
                    "purpose":   getattr(m, "purpose", ""),
                }
                for m in medicines
            ],
            "doctor_notes": [
                {
                    "note":        getattr(n, "note", ""),
                    "date":        getattr(n, "date", ""),
                    "doctor_name": getattr(n, "doctor_name", ""),
                }
                for n in doctor_notes
            ],
            "recommendations":  getattr(analysis, "recommendations", []) or [],
            "follow_up_date":   getattr(analysis, "follow_up_date", None),
            "emergency_flags":  getattr(analysis, "emergency_flags", []) or [],
        }

    except Exception as e:
        print(f"⚠️ _analysis_to_dict error: {e}")
        return {}


# ─────────────────────────────────────────
# SAVE REPORT TO JSON
# ─────────────────────────────────────────
def save_report_json(patient_name: str, analysis: MedicalAnalysis) -> bool:
    """
    Append a new analysis entry to the patient's JSON trend file.
    Each entry includes a timestamp and the full analysis dict.
    Returns True on success, False on failure.
    """
    if not patient_name or analysis is None:
        print("⚠️ save_report_json: invalid patient_name or analysis")
        return False

    try:
        file_path = _get_patient_file(patient_name)

        # Load existing records
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        else:
            records = []

        # Append new entry
        entry = {
            "timestamp":    datetime.datetime.now().isoformat(),
            "patient_name": patient_name,
            "analysis":     _analysis_to_dict(analysis)
        }
        records.append(entry)

        # Save back
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        print(f"✅ Saved trend entry for '{patient_name}' → {file_path}")
        return True

    except Exception as e:
        print(f"⚠️ save_report_json error: {e}")
        return False


# ─────────────────────────────────────────
# LOAD PATIENT REPORTS FROM JSON
# ─────────────────────────────────────────
def load_patient_reports(patient_name: str) -> list:
    """
    Load all saved trend entries for a patient.
    Returns a list of dicts sorted by timestamp ascending.
    Returns [] if no records found.
    """
    if not patient_name:
        return []

    try:
        file_path = _get_patient_file(patient_name)

        if not os.path.exists(file_path):
            print(f"⚠️ No trend file found for '{patient_name}'")
            return []

        with open(file_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        # Sort by timestamp
        records.sort(key=lambda x: x.get("timestamp", ""))
        print(f"✅ Loaded {len(records)} trend record(s) for '{patient_name}'")
        return records

    except Exception as e:
        print(f"⚠️ load_patient_reports error: {e}")
        return []


# ─────────────────────────────────────────
# LIST ALL PATIENTS
# ─────────────────────────────────────────
def list_all_patients() -> list:
    """
    Return a list of all patient names that have saved trend files.
    """
    try:
        files = [
            f.replace(".json", "")
            for f in os.listdir(TRENDS_DIR)
            if f.endswith(".json")
        ]
        return sorted(files)
    except Exception as e:
        print(f"⚠️ list_all_patients error: {e}")
        return []


# ─────────────────────────────────────────
# PLOT TREND CHART
# ─────────────────────────────────────────
def plot_trend(records: list, patient_name: str = "Patient"):
    """
    Build a Plotly figure showing:
    - Health score over time (line chart)
    - Test result statuses over time (bar chart)
    - Risk level counts over time (stacked bar)

    Returns a Plotly Figure or None if no data.
    """
    if not records:
        print("⚠️ plot_trend: no records to plot")
        return None

    try:
        timestamps   = []
        scores       = []
        normal_counts   = []
        high_counts     = []
        low_counts      = []
        critical_counts = []
        low_risk_counts    = []
        medium_risk_counts = []
        high_risk_counts   = []

        for rec in records:
            ts = rec.get("timestamp", "")[:19].replace("T", " ")
            timestamps.append(ts)

            analysis = rec.get("analysis", {})

            # Health score
            scores.append(analysis.get("health_score", 50))

            # Test result status counts
            tests = analysis.get("test_results", []) or []
            statuses = [t.get("status", "Normal") for t in tests]
            normal_counts.append(statuses.count("Normal"))
            high_counts.append(statuses.count("High"))
            low_counts.append(statuses.count("Low"))
            critical_counts.append(statuses.count("Critical"))

            # Risk level counts
            risks = analysis.get("disease_risks", []) or []
            levels = [r.get("risk_level", "Low") for r in risks]
            low_risk_counts.append(levels.count("Low"))
            medium_risk_counts.append(levels.count("Medium"))
            high_risk_counts.append(levels.count("High"))

        # ── Build subplot figure ──
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=[
                f"📈 Health Score Over Time — {patient_name}",
                "🧪 Test Result Status Counts",
                "⚠️ Disease Risk Level Counts"
            ],
            vertical_spacing=0.12
        )

        # ── Row 1: Health Score Line ──
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=scores,
                mode="lines+markers",
                name="Health Score",
                line=dict(color="#00CC96", width=3),
                marker=dict(size=8),
                hovertemplate="Time: %{x}<br>Score: %{y}/100<extra></extra>"
            ),
            row=1, col=1
        )

        # Reference lines
        fig.add_hline(
            y=70, line_dash="dot",
            line_color="green",
            annotation_text="Good (70)",
            row=1, col=1
        )
        fig.add_hline(
            y=40, line_dash="dot",
            line_color="orange",
            annotation_text="Fair (40)",
            row=1, col=1
        )

        # ── Row 2: Test Statuses Stacked Bar ──
        fig.add_trace(
            go.Bar(
                x=timestamps, y=normal_counts,
                name="Normal", marker_color="#00CC96",
                hovertemplate="Normal: %{y}<extra></extra>"
            ),
            row=2, col=1
        )
        fig.add_trace(
            go.Bar(
                x=timestamps, y=high_counts,
                name="High", marker_color="#EF553B",
                hovertemplate="High: %{y}<extra></extra>"
            ),
            row=2, col=1
        )
        fig.add_trace(
            go.Bar(
                x=timestamps, y=low_counts,
                name="Low", marker_color="#FFA15A",
                hovertemplate="Low: %{y}<extra></extra>"
            ),
            row=2, col=1
        )
        fig.add_trace(
            go.Bar(
                x=timestamps, y=critical_counts,
                name="Critical", marker_color="#AB63FA",
                hovertemplate="Critical: %{y}<extra></extra>"
            ),
            row=2, col=1
        )

        # ── Row 3: Risk Levels Stacked Bar ──
        fig.add_trace(
            go.Bar(
                x=timestamps, y=low_risk_counts,
                name="Low Risk", marker_color="#19D3F3",
                hovertemplate="Low Risk: %{y}<extra></extra>"
            ),
            row=3, col=1
        )
        fig.add_trace(
            go.Bar(
                x=timestamps, y=medium_risk_counts,
                name="Medium Risk", marker_color="#FF6692",
                hovertemplate="Medium Risk: %{y}<extra></extra>"
            ),
            row=3, col=1
        )
        fig.add_trace(
            go.Bar(
                x=timestamps, y=high_risk_counts,
                name="High Risk", marker_color="#EF553B",
                hovertemplate="High Risk: %{y}<extra></extra>"
            ),
            row=3, col=1
        )

        # ── Layout ──
        fig.update_layout(
            height=900,
            barmode="stack",
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5
            ),
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font=dict(color="white"),
            margin=dict(t=80, b=80, l=40, r=40)
        )

        fig.update_xaxes(tickangle=-30, tickfont=dict(size=10))
        fig.update_yaxes(gridcolor="#333333")

        return fig

    except Exception as e:
        print(f"⚠️ plot_trend error: {e}")
        return None


# ─────────────────────────────────────────
# COMPARE TWO REPORTS
# ─────────────────────────────────────────
def compare_reports(record_a: dict, record_b: dict) -> dict:
    """
    Compare two saved report records.
    Returns a dict with delta values for key metrics.
    """
    try:
        a = record_a.get("analysis", {})
        b = record_b.get("analysis", {})

        score_a = a.get("health_score", 50)
        score_b = b.get("health_score", 50)

        tests_a = a.get("test_results", []) or []
        tests_b = b.get("test_results", []) or []

        risks_a = a.get("disease_risks", []) or []
        risks_b = b.get("disease_risks", []) or []

        return {
            "score_delta":   score_b - score_a,
            "score_a":       score_a,
            "score_b":       score_b,
            "tests_a":       len(tests_a),
            "tests_b":       len(tests_b),
            "risks_a":       len(risks_a),
            "risks_b":       len(risks_b),
            "timestamp_a":   record_a.get("timestamp", "")[:19],
            "timestamp_b":   record_b.get("timestamp", "")[:19],
            "improved":      score_b > score_a,
        }

    except Exception as e:
        print(f"⚠️ compare_reports error: {e}")
        return {}