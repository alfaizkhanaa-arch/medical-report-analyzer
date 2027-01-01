import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from typing import List, Optional
from pydantic import BaseModel, Field


class PatientInfo(BaseModel):
    name:        Optional[str] = Field(default=None)
    age:         Optional[str] = Field(default=None)
    gender:      Optional[str] = Field(default=None)
    blood_group: Optional[str] = Field(default=None)


class TestResult(BaseModel):
    test_name:    Optional[str] = Field(default=None)
    value:        Optional[str] = Field(default=None)
    unit:         Optional[str] = Field(default=None)
    normal_range: Optional[str] = Field(default=None)
    status:       Optional[str] = Field(default="Normal")


class DiseaseRisk(BaseModel):
    disease:    Optional[str] = Field(default=None)
    risk_level: Optional[str] = Field(default="Low")
    reason:     Optional[str] = Field(default=None)


class MedicineInfo(BaseModel):
    name:      Optional[str] = Field(default=None)
    dosage:    Optional[str] = Field(default=None)
    frequency: Optional[str] = Field(default=None)
    purpose:   Optional[str] = Field(default=None)


class DoctorVisitNote(BaseModel):
    note:        Optional[str] = Field(default=None)
    date:        Optional[str] = Field(default=None)
    doctor_name: Optional[str] = Field(default=None)


class MedicalAnalysis(BaseModel):
    patient_info:    Optional[PatientInfo]       = Field(default=None)
    summary:         Optional[str]               = Field(default="")
    health_score:    Optional[int]               = Field(default=50)
    test_results:    Optional[List[TestResult]]  = Field(default_factory=list)
    disease_risks:   Optional[List[DiseaseRisk]] = Field(default_factory=list)
    medicines:       Optional[List[MedicineInfo]]= Field(default_factory=list)
    doctor_notes:    Optional[List[DoctorVisitNote]] = Field(default_factory=list)
    recommendations: Optional[List[str]]         = Field(default_factory=list)
    follow_up_date:  Optional[str]               = Field(default=None)
    emergency_flags: Optional[List[str]]         = Field(default_factory=list)