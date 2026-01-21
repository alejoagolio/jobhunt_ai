from __future__ import annotations

from pydantic import BaseModel, Field
from typing import List, Optional, Literal


class JobPosting(BaseModel):
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    employment_type: Optional[str] = None

    education_requires_student: bool = False
    education_requires_graduate: bool = False
    education_degree_names: List[str] = Field(default_factory=list)
    education_degree_tags_accepted: List[str] = Field(default_factory=list)

    english_required_min: Literal["none", "basic", "intermediate", "advanced", "native"] = "none"

    responsibilities: List[str] = Field(default_factory=list)
    requirements_must: List[str] = Field(default_factory=list)
    requirements_nice: List[str] = Field(default_factory=list)
    tech_stack: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    apply_link: Optional[str] = None


class Experience(BaseModel):
    role: str
    company: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    bullets: List[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    name: Optional[str] = None
    headline: Optional[str] = None
    target_roles: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    languages_raw: List[str] = Field(default_factory=list)

    is_graduate: bool = False
    degree_name: Optional[str] = None
    degree_tags: List[str] = Field(default_factory=list)
    english_level: Literal["none", "basic", "intermediate", "advanced", "native"] = "none"
    education: List[str] = Field(default_factory=list)

    hard_skills: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    tools_stack: List[str] = Field(default_factory=list)

    experiences: List[Experience] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    links: List[str] = Field(default_factory=list)


class RequirementCheck(BaseModel):
    requirement: str
    kind: Literal["must", "nice", "other"] = "other"
    matched: bool
    evidence: Optional[str] = None  # cita literal de tu CV/profile (o bullet)
    gap: Optional[str] = None       # por qué no matchea / qué falta


class FitResult(BaseModel):
    score: int = Field(ge=0, le=100)
    bucket: Literal["APPLY", "MAYBE", "NO"]
    reasons: List[str] = Field(default_factory=list)     # 3-6 bullets
    gaps: List[str] = Field(default_factory=list)        # 0-6 bullets
    keywords: List[str] = Field(default_factory=list)    # para tailoring
    red_flags: List[str] = Field(default_factory=list)
    checks: List[RequirementCheck] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


DocumentLanguage = Literal["es", "en"]


class TailoredDocs(BaseModel):
    language: DocumentLanguage
    language_confidence: Literal["high", "medium", "low"] = "medium"
    cv_md: str
    cover_letter_md: str
    apply_kit_md: str
    changes_summary: List[str] = Field(default_factory=list)
    claims_risk: List[str] = Field(default_factory=list)


class QAReview(BaseModel):
    issues: List[str] = Field(default_factory=list)
    fixed_cv_md: Optional[str] = None
    fixed_cover_letter_md: Optional[str] = None
    fixed_apply_kit_md: Optional[str] = None
