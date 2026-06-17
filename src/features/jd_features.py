"""
jd_features.py — Job Description Feature Extraction
=====================================================
Parses a free-text job description and returns a structured
JDFeatures dataclass used downstream by all candidate feature modules.

Design decisions
----------------
* Regex-based keyword/section extraction — no model dependency, CPU-only.
* Skill vocabulary is derived from the dataset profiling run (133 known skills).
* All extraction is case-insensitive and whitespace-tolerant.
* `extract_jd_features` is the sole public entry-point.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# ─── Known skill vocabulary (sourced from outputs/skill_frequency.csv) ────────
# These are the 133 skills observed in the actual dataset.  The list is used
# both for JD extraction and for skill-match scoring.
KNOWN_SKILLS: frozenset[str] = frozenset(
    [
        # Core engineering
        "Python", "Java", "Go", "Rust", "JavaScript", "TypeScript",
        "SQL", "HTML", "CSS",
        # Web / API
        "React", "Angular", "Vue.js", "Next.js", "Node.js", "Django",
        "Flask", "FastAPI", "Spring Boot", "GraphQL", "REST APIs", "gRPC",
        "Tailwind", "Redux", "Webpack",
        # Data engineering
        "Spark", "Airflow", "Kafka", "Hadoop", "ETL", "dbt",
        "Databricks", "Snowflake", "BigQuery", "PostgreSQL", "MongoDB",
        "Redis", "Data Pipelines", "Apache Beam", "Apache Flink",
        # Cloud / infra
        "AWS", "GCP", "Azure", "Docker", "Kubernetes", "Terraform",
        "Microservices", "CI/CD",
        # ML / AI
        "LLMs", "LangChain", "Hugging Face Transformers",
        "Sentence Transformers", "Embeddings", "Vector Search",
        "Semantic Search", "FAISS", "Pinecone", "RAG",
        "Fine-tuning LLMs", "Prompt Engineering", "Information Retrieval",
        "Recommendation Systems", "Feature Engineering",
        "Data Science", "Statistical Modeling",
        "Computer Vision", "Image Classification", "Object Detection",
        "YOLO", "OpenCV", "CNN", "GANs", "Diffusion Models",
        "Speech Recognition", "ASR", "TTS",
        "Reinforcement Learning", "Time Series", "Forecasting",
        "MLOps", "MLflow", "Kubeflow", "BentoML",
        "Weights & Biases", "QLoRA",
        # Business / ops tools
        "Excel", "PowerPoint", "SQL", "SAP", "Tally",
        "Salesforce CRM", "Agile", "Scrum", "Project Management",
        "Six Sigma", "Accounting", "Marketing", "Sales",
        "SEO", "Content Writing",
        # Design
        "Figma", "Photoshop", "Illustrator",
    ]
)

# ─── Section header patterns ───────────────────────────────────────────────────
_SECTION_RE = re.compile(
    r"""
    (?:^|\n)                           # start of line
    [ \t]*                             # optional indent
    (?P<header>
        (?:requirements?|qualifications?|must[\s-]have|mandatory|required) |
        (?:preferred|nice[\s-]to[\s-]have|desired|bonus|good[\s-]to[\s-]have) |
        (?:responsibilities?|duties|you[\s]will) |
        (?:about[\s]the[\s]role|about[\s]the[\s]job|overview|description) |
        (?:skills?|technical[\s]skills?) |
        (?:experience|background)
    )
    [ \t]*[:\-–]?[ \t]*$              # optional colon/dash then EOL
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ─── Experience extraction ─────────────────────────────────────────────────────
_EXP_RE = re.compile(
    r"""
    (?:
        (\d+)\s*(?:\+|plus)?\s*(?:to|\-)\s*(\d+)   # "3 to 5 years" or "3-5 years"
      | (\d+)\s*\+?\s*                               # "5+ years"
    )
    \s*years?(?:\s+of)?\s+(?:experience|exp)
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ─── Title extraction keywords ─────────────────────────────────────────────────
_TITLE_KEYWORDS: list[str] = [
    "engineer", "developer", "scientist", "analyst", "manager",
    "architect", "lead", "director", "consultant", "specialist",
    "designer", "devops", "mlops", "researcher", "principal", "staff",
]

# ─── Bullet/list item separator ───────────────────────────────────────────────
_BULLET_RE = re.compile(r"[\n•\-–*]+\s*")


# =============================================================================
# Dataclass
# =============================================================================

@dataclass
class JDFeatures:
    """Structured representation of a parsed job description."""

    raw_text: str                                  = field(repr=False)
    required_skills: list[str]                     = field(default_factory=list)
    preferred_skills: list[str]                    = field(default_factory=list)
    all_skills: list[str]                          = field(default_factory=list)   # union
    min_experience: float                          = 0.0
    max_experience: float | None                   = None
    preferred_titles: list[str]                    = field(default_factory=list)
    keywords: list[str]                            = field(default_factory=list)
    # Metadata
    has_required_section: bool                     = False
    has_preferred_section: bool                    = False

    @property
    def required_skill_set(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.required_skills)

    @property
    def preferred_skill_set(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.preferred_skills)

    @property
    def all_skill_set(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.all_skills)


# =============================================================================
# Internal helpers
# =============================================================================

def _normalise(text: str) -> str:
    """Lower-case and collapse whitespace for comparison."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _extract_skills_from_text(text: str) -> list[str]:
    """
    Scan *text* for any known skill token, case-insensitively.
    Returns a de-duplicated list in the order they first appear.
    """
    found: list[str] = []
    seen: set[str] = set()
    norm = _normalise(text)
    for skill in KNOWN_SKILLS:
        # Use word-boundary match to avoid "Go" matching "Django"
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, norm):
            key = skill.lower()
            if key not in seen:
                seen.add(key)
                found.append(skill)
    return found


def _split_into_sections(text: str) -> dict[str, str]:
    """
    Split a JD into named sections by scanning for header lines.

    Supports two header styles:
        1. Standalone line:  ``Requirements``  (matched by _SECTION_RE)
        2. Inline colon:     ``Requirements:``  (handled by line scan below)

    Returns {section_label: body_text}.  Always includes "_full" key.
    """
    # ── Strategy 1: line-by-line scan (works for most real JDs) ───────────
    # ORDER MATTERS: more-specific patterns must precede overlapping ones.
    _HEADER_MAP: list[tuple[list[str], str]] = [
        (["requirement", "must have", "mandatory", "qualification"], "required"),
        (["preferred", "nice to have", "desired", "bonus", "good to have"], "preferred"),
        (["technical skill", "key skill", "core skill"], "skills"),
        (["responsibilit", "duti", "you will", "about the role", "overview"], "responsibilities"),
        (["experience", "background"], "experience"),
    ]

    # A line is a section header only if it:
    #   (a) is short (<= 60 chars), AND
    #   (b) ends with ':' or is title-cased / all-caps, AND
    #   (c) doesn't start with a bullet character
    _BULLET_START = re.compile(r"^[\-\*•–]")

    def _is_header_line(raw_line: str) -> bool:
        stripped = raw_line.strip()
        if not stripped or len(stripped) > 60:
            return False
        if _BULLET_START.match(stripped):
            return False
        return stripped.endswith(":") or stripped.isupper() or stripped.istitle()

    sections: dict[str, str] = {}
    current_section: str = "body"
    lines_for_section: list[str] = []

    def _flush(section: str, lines: list[str]) -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.setdefault(section, "")
            sections[section] += "\n" + body

    for line in text.splitlines():
        stripped_for_match = line.strip().rstrip(":").strip().lower()
        matched_section: str | None = None

        # Only classify as a section header if the line *looks* like a header
        if _is_header_line(line):
            for keywords, label in _HEADER_MAP:
                if any(kw in stripped_for_match for kw in keywords):
                    matched_section = label
                    break

        if matched_section is not None:
            _flush(current_section, lines_for_section)
            current_section = matched_section
            lines_for_section = []
        else:
            lines_for_section.append(line)

    _flush(current_section, lines_for_section)


    # ── Fallback: if nothing useful was split, put everything in body ──────
    if not any(k in sections for k in ("required", "preferred", "skills")):
        sections["body"] = text

    # Always expose the full text for fallback skill extraction
    sections["_full"] = text
    return sections


def _extract_min_experience(text: str) -> tuple[float, float | None]:
    """
    Return (min_years, max_years|None) parsed from experience mentions.
    Takes the smallest lower-bound found (most lenient requirement).
    """
    mins: list[float] = []
    maxs: list[float] = []
    for m in _EXP_RE.finditer(text):
        lo, hi, single = m.group(1), m.group(2), m.group(3)
        if lo and hi:
            mins.append(float(lo))
            maxs.append(float(hi))
        elif single:
            mins.append(float(single))
    return (
        min(mins) if mins else 0.0,
        max(maxs) if maxs else None,
    )


def _extract_preferred_titles(text: str) -> list[str]:
    """
    Extract plausible job-title fragments from the text.
    Looks for lines/bullets containing title keywords.
    """
    titles: list[str] = []
    seen: set[str] = set()
    for line in _BULLET_RE.split(text):
        line = line.strip()
        if not line or len(line) > 80:
            continue
        norm_line = line.lower()
        for kw in _TITLE_KEYWORDS:
            if kw in norm_line:
                t = re.sub(r"\s+", " ", line[:60]).strip()
                if t.lower() not in seen:
                    seen.add(t.lower())
                    titles.append(t)
                break
    return titles[:10]  # cap at 10


def _extract_keywords(text: str, top_n: int = 20) -> list[str]:
    """
    Simple keyword extraction: tokenise, remove stopwords, return top-N by
    frequency.  No external NLP library required.
    """
    stopwords = {
        "the", "and", "or", "a", "an", "in", "of", "to", "for", "with",
        "on", "at", "from", "by", "as", "is", "are", "be", "will", "we",
        "you", "our", "your", "have", "has", "this", "that", "it", "its",
        "their", "they", "can", "able", "good", "strong", "ability",
        "experience", "work", "working", "role", "team", "skill", "skills",
        "must", "nice", "bonus", "required", "preferred", "ideal",
        "candidate", "candidates", "job", "position", "looking",
    }
    tokens = re.findall(r"[a-zA-Z][\w+#.\-]*", text)
    freq: dict[str, int] = {}
    for tok in tokens:
        low = tok.lower()
        if len(low) >= 3 and low not in stopwords:
            freq[low] = freq.get(low, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])][:top_n]


# =============================================================================
# Public API
# =============================================================================

def extract_jd_features(jd_text: str) -> JDFeatures:
    """
    Parse a free-text job description and return a :class:`JDFeatures` object.

    Parameters
    ----------
    jd_text:
        Raw job description text (may contain markdown, bullets, headers).

    Returns
    -------
    JDFeatures
        Structured feature container ready for downstream use.
    """
    if not jd_text or not jd_text.strip():
        log.warning("extract_jd_features received empty JD text.")
        return JDFeatures(raw_text="")

    sections = _split_into_sections(jd_text)

    # ── Required skills ────────────────────────────────────────────────────
    req_text = sections.get("required", "") + "\n" + sections.get("skills", "")
    required_skills = _extract_skills_from_text(req_text) if req_text.strip() else []

    # ── Preferred skills ───────────────────────────────────────────────────
    pref_text = sections.get("preferred", "")
    preferred_skills = _extract_skills_from_text(pref_text) if pref_text.strip() else []

    # ── Fallback: if no section split worked, extract from full text ───────
    if not required_skills and not preferred_skills:
        log.debug("No required/preferred sections found; extracting skills from full JD.")
        required_skills = _extract_skills_from_text(sections["_full"])

    # ── Deduplicate: preferred ∩ required → keep only in required ──────────
    req_set = {s.lower() for s in required_skills}
    preferred_skills = [s for s in preferred_skills if s.lower() not in req_set]
    all_skills = required_skills + [s for s in preferred_skills if s.lower() not in req_set]

    # ── Experience ─────────────────────────────────────────────────────────
    exp_text = sections.get("experience", "") + "\n" + sections.get("required", "")
    min_exp, max_exp = _extract_min_experience(
        exp_text if exp_text.strip() else jd_text
    )

    # ── Titles ─────────────────────────────────────────────────────────────
    titles = _extract_preferred_titles(jd_text)

    # ── Keywords ───────────────────────────────────────────────────────────
    keywords = _extract_keywords(jd_text)

    jdf = JDFeatures(
        raw_text=jd_text,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        all_skills=all_skills,
        min_experience=min_exp,
        max_experience=max_exp,
        preferred_titles=titles,
        keywords=keywords,
        has_required_section="required" in sections,
        has_preferred_section="preferred" in sections,
    )
    log.debug(
        "JD parsed — required_skills=%d, preferred_skills=%d, min_exp=%.1f",
        len(required_skills), len(preferred_skills), min_exp,
    )
    return jdf
