"""
Misconception Analyzer Pipeline
================================
Assignment A: AI Engineer Intern

Processes student interaction logs, uses an LLM to identify misconceptions,
and aggregates results into a teacher's dashboard report.

Usage:
    python pipeline.py                  # uses mock LLM
    GEMINI_API_KEY=<key> python pipeline.py --real-llm
"""

import json
import os
import re
import time
import logging
import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# ─────────────────────────── Logging Setup ───────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# I.  DATA PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

REQUIRED_FIELDS = {
    "student_id", "subject", "concept",
    "question_text", "correct_answer", "student_answer",
    "is_correct", "timestamp",
}


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load student_logs.json, validate every record, and return a clean DataFrame.

    Validation rules
    ----------------
    • All REQUIRED_FIELDS must be present (non-null, non-empty string where applicable).
    • `is_correct` must be a boolean; string 'true'/'false' are coerced.
    • `timestamp` must be a valid ISO-8601 datetime; invalid values are rejected.
    • `student_id` must be a non-empty string.
    • Malformed rows are logged as warnings and excluded from the clean output.
    """
    log.info("Loading data from: %s", filepath)
    with open(filepath, "r", encoding="utf-8") as fh:
        raw_records = json.load(fh)

    clean_rows, rejected = [], []

    for idx, record in enumerate(raw_records):
        row_label = f"row[{idx}]"

        # ── 1. Check for required fields ────────────────────────────────────
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            log.warning("%s REJECTED – missing fields: %s", row_label, missing)
            rejected.append((idx, record, f"missing fields: {missing}"))
            continue

        # ── 2. Validate student_id ───────────────────────────────────────────
        if not isinstance(record["student_id"], str) or not record["student_id"].strip():
            log.warning("%s REJECTED – student_id is null/empty", row_label)
            rejected.append((idx, record, "invalid student_id"))
            continue

        # ── 3. Coerce and validate is_correct ────────────────────────────────
        raw_is_correct = record["is_correct"]
        if isinstance(raw_is_correct, bool):
            is_correct = raw_is_correct
        elif isinstance(raw_is_correct, str) and raw_is_correct.lower() in ("true", "false"):
            is_correct = raw_is_correct.lower() == "true"
        else:
            log.warning("%s REJECTED – is_correct='%s' is not a boolean", row_label, raw_is_correct)
            rejected.append((idx, record, f"invalid is_correct: {raw_is_correct!r}"))
            continue

        # ── 4. Parse timestamp securely ──────────────────────────────────────
        try:
            ts_str = record["timestamp"]
            # Accept Z-suffix and +00:00 style offsets
            ts_str_norm = ts_str.replace("Z", "+00:00")
            parsed_ts = datetime.fromisoformat(ts_str_norm)
        except (ValueError, TypeError, AttributeError) as exc:
            log.warning("%s REJECTED – unparseable timestamp '%s': %s", row_label, record.get("timestamp"), exc)
            rejected.append((idx, record, f"invalid timestamp: {exc}"))
            continue

        # ── 5. Ensure text fields are non-empty strings ───────────────────────
        text_fields = ["subject", "concept", "question_text", "correct_answer", "student_answer"]
        field_error = None
        for field in text_fields:
            val = record.get(field)
            if not isinstance(val, str) or not val.strip():
                field_error = f"empty/invalid field: {field}"
                break
        if field_error:
            log.warning("%s REJECTED – %s", row_label, field_error)
            rejected.append((idx, record, field_error))
            continue

        # ── 6. Build clean record ─────────────────────────────────────────────
        clean_rows.append({
            "student_id":     record["student_id"].strip(),
            "subject":        record["subject"].strip(),
            "concept":        record["concept"].strip(),
            "question_text":  record["question_text"].strip(),
            "correct_answer": str(record["correct_answer"]).strip(),
            "student_answer": str(record["student_answer"]).strip(),
            "is_correct":     is_correct,
            "timestamp":      parsed_ts,
        })

    df = pd.DataFrame(clean_rows)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df.sort_values("timestamp", inplace=True)
        df.reset_index(drop=True, inplace=True)

    log.info("Clean records: %d | Rejected records: %d", len(clean_rows), len(rejected))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# II.  MISCONCEPTION ANALYSIS  (LLM)
# ══════════════════════════════════════════════════════════════════════════════

# ── Prompt templates ──────────────────────────────────────────────────────────

ZERO_SHOT_PROMPT = """You are an expert math and physics tutor analyzing why a student answered a question incorrectly.

## Student Submission
- Subject: {subject}
- Concept: {concept}
- Question: {question_text}
- Correct Answer: {correct_answer}
- Student's Answer: {student_answer}

## Task
Identify the single most likely misconception or error that caused the student's wrong answer.

## Rules
- Be specific and concise (max 20 words for the misconception label).
- Do NOT hallucinate; base your analysis strictly on the information provided.
- Classify severity as: "low" | "medium" | "high"
  - low   = arithmetic slip, easy to fix
  - medium = procedural error, needs targeted practice
  - high  = fundamental conceptual gap

## Output Format
Return ONLY valid JSON — no markdown fences, no prose:
{{
  "misconception": "<concise label>",
  "explanation": "<one-sentence explanation of the error>",
  "severity": "low|medium|high",
  "remediation_hint": "<one concrete next step for the teacher>"
}}"""

# Few-shot version: two worked examples ground the model and reduce hallucination
FEW_SHOT_PROMPT = """You are an expert math and physics tutor analyzing student misconceptions.

### Example 1
Subject: Math | Concept: Fractions
Question: 1/2 + 1/3 = ?  |  Correct: 5/6  |  Student: 2/5
Output:
{{
  "misconception": "Added numerators and denominators separately",
  "explanation": "Student added 1+1=2 and 2+3=5 without finding a common denominator.",
  "severity": "high",
  "remediation_hint": "Use visual fraction strips to show why a common denominator is needed."
}}

### Example 2
Subject: Physics | Concept: Kinematics
Question: v = u + at, u=0, a=9.8, t=2  |  Correct: 19.6  |  Student: 9.8
Output:
{{
  "misconception": "Forgot to multiply acceleration by time",
  "explanation": "Student returned only 'a' instead of computing a*t when u=0.",
  "severity": "medium",
  "remediation_hint": "Walk through dimensional analysis: m/s² × s = m/s."
}}

### Now analyze this submission
Subject: {subject} | Concept: {concept}
Question: {question_text}  |  Correct: {correct_answer}  |  Student: {student_answer}

## Rules
- Base your analysis strictly on the information provided; do not invent facts.
- Classify severity as: "low" | "medium" | "high"

## Output Format
Return ONLY valid JSON — no markdown fences, no prose:
{{
  "misconception": "<concise label>",
  "explanation": "<one-sentence explanation>",
  "severity": "low|medium|high",
  "remediation_hint": "<one concrete next step>"
}}"""

# ── Severity → point deduction mapping (used in mastery score) ───────────────
SEVERITY_DEDUCTION = {"low": 5, "medium": 15, "high": 25}

# ── Mock LLM (keyword-based fallback) ────────────────────────────────────────

_MOCK_RULES = [
    # Fractions
    (r"fraction|1/\d|2/\d|3/\d",
     "Added numerators and denominators separately",
     "Student ignored the need for a common denominator when adding/subtracting fractions.",
     "high",
     "Use fraction bar diagrams to build intuition for equivalent fractions."),
    # Kinematics / multiplication
    (r"kinematics|v\s*=\s*u\s*\+\s*at|distance|speed",
     "Forgot to apply the full kinematic formula",
     "Student used only part of the formula, likely substituting incorrectly.",
     "medium",
     "Practice formula substitution with dimensional-analysis checks."),
    # Algebra – distribution
    (r"distribut|3\(|simplif",
     "Failed to distribute the coefficient correctly",
     "Student did not multiply all terms inside the parentheses.",
     "medium",
     "Use the area model of multiplication to illustrate distribution."),
    # Algebra – solving equations
    (r"solve|algebra|equation|2x|x/",
     "Incorrect inverse operation when isolating variable",
     "Student applied an operation to only one side of the equation.",
     "medium",
     "Reinforce the 'balance model': whatever you do to one side, do to the other."),
    # Newton / F=ma
    (r"newton|f\s*=\s*ma|force",
     "Added mass and acceleration instead of multiplying",
     "Student confused the F=ma relationship, treating it as addition.",
     "high",
     "Demonstrate F=ma with real objects on a friction-less surface simulation."),
    # Geometry
    (r"area|circle|geometry",
     "Used circumference formula instead of area formula",
     "Student computed 2πr (circumference) rather than πr² (area).",
     "medium",
     "Draw and label the distinction between area and perimeter/circumference."),
]


def _mock_llm_analyze(row: dict) -> dict:
    """Simulate an LLM response using keyword matching."""
    haystack = " ".join([
        row.get("concept", ""),
        row.get("question_text", ""),
        row.get("subject", ""),
    ]).lower()

    for pattern, misconception, explanation, severity, hint in _MOCK_RULES:
        if re.search(pattern, haystack, re.IGNORECASE):
            return {
                "misconception": misconception,
                "explanation": explanation,
                "severity": severity,
                "remediation_hint": hint,
            }

    # Fallback
    return {
        "misconception": "Unclassified procedural error",
        "explanation": "The student's answer does not match the expected result; exact error unclear from available data.",
        "severity": "medium",
        "remediation_hint": "Review the worked solution step-by-step with the student.",
    }


# ── Real LLM via Gemini REST API ──────────────────────────────────────────────

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.0-flash:generateContent?key={api_key}"
)


def _call_gemini(prompt: str, api_key: str, retries: int = 3, backoff: float = 2.0) -> str:
    """
    POST a prompt to Gemini and return the raw text response.
    Implements exponential-backoff retry for transient failures.
    """
    url = GEMINI_URL.format(api_key=api_key)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.Timeout:
            log.warning("Gemini timeout (attempt %d/%d)", attempt, retries)
        except requests.exceptions.HTTPError as exc:
            log.warning("Gemini HTTP error %s (attempt %d/%d)", exc.response.status_code, attempt, retries)
            if exc.response.status_code in (400, 401, 403):
                raise  # Non-retriable
        except Exception as exc:
            log.warning("Gemini error: %s (attempt %d/%d)", exc, attempt, retries)

        if attempt < retries:
            time.sleep(backoff ** attempt)

    raise RuntimeError("Gemini API unavailable after all retries.")


def _parse_llm_json(raw_text: str) -> dict:
    """
    Robustly extract a JSON object from LLM text output.
    Handles markdown fences, leading/trailing prose.
    """
    # Strip ```json ... ``` fences
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).replace("```", "").strip()
    # Find the first { ... } block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in LLM output: {raw_text!r}")
    return json.loads(match.group())


def build_prompt(row: dict, strategy: str = "few_shot") -> str:
    """
    Construct the analysis prompt for an incorrect submission.

    strategy
    --------
    "zero_shot" – direct instruction only (faster, slightly more hallucination-prone)
    "few_shot"  – includes worked examples (more reliable, recommended)

    In testing, few_shot produced more specific and actionable misconception labels
    because the examples anchored the model to the expected output format and
    reasoning depth. Zero_shot occasionally returned vague labels like "calculation
    error" without identifying the underlying conceptual gap.
    """
    template = FEW_SHOT_PROMPT if strategy == "few_shot" else ZERO_SHOT_PROMPT
    return template.format(
        subject=row["subject"],
        concept=row["concept"],
        question_text=row["question_text"],
        correct_answer=row["correct_answer"],
        student_answer=row["student_answer"],
    )


def analyze_misconception(
    row: dict,
    strategy: str = "few_shot",
    use_real_llm: bool = False,
    api_key: str = "",
) -> dict:
    """
    Analyze a single incorrect submission and return a misconception dict.

    Falls back to mock if:
    - use_real_llm is False
    - API key is missing
    - LLM service fails or returns unparseable output
    """
    if not use_real_llm or not api_key:
        log.debug("Using mock LLM for %s / %s", row["student_id"], row["concept"])
        return _mock_llm_analyze(row)

    prompt = build_prompt(row, strategy=strategy)
    try:
        raw = _call_gemini(prompt, api_key)
        result = _parse_llm_json(raw)
        # Validate required keys
        for key in ("misconception", "explanation", "severity", "remediation_hint"):
            if key not in result:
                raise ValueError(f"Missing key in LLM response: {key}")
        if result["severity"] not in SEVERITY_DEDUCTION:
            result["severity"] = "medium"
        return result
    except Exception as exc:
        log.warning("LLM analysis failed (%s); falling back to mock. Error: %s", row["student_id"], exc)
        return _mock_llm_analyze(row)


# ══════════════════════════════════════════════════════════════════════════════
# III.  AGGREGATION  – Concept Mastery Score
# ══════════════════════════════════════════════════════════════════════════════

def time_weight(ts: pd.Timestamp, now: pd.Timestamp, half_life_days: float = 30.0) -> float:
    """
    Exponential decay: recent attempts count more than older ones.
    weight = 2^(-age_in_days / half_life_days)
    """
    age_days = (now - ts).total_seconds() / 86400
    return math.pow(2.0, -age_days / half_life_days)


def compute_mastery_score(
    attempts: pd.DataFrame,
    misconception_severities: list[str],
    now: pd.Timestamp,
) -> float:
    """
    Compute a weighted mastery score (0–100) for a student on one concept.

    Formula
    -------
    1. Each attempt earns a base score:
         correct   → 100 pts × time_weight
         incorrect → 0   pts × time_weight (plus a severity deduction applied to the running total)
    2. Weighted average of all attempt scores = raw_score.
    3. Deduct severity penalties (SEVERITY_DEDUCTION) for each wrong answer.
    4. Clamp to [0, 100].

    Why this is actionable:
    - Time-weighting surfaces *recent* struggles, not historical averages.
    - Severity deductions distinguish a careless slip from a deep conceptual gap.
    - A score of 0-40 → urgent intervention; 41-70 → targeted review; 71-100 → mastered.
    """
    if attempts.empty:
        return 0.0

    weights = attempts["timestamp"].apply(lambda ts: time_weight(ts, now))
    scores = attempts["is_correct"].apply(lambda c: 100.0 if c else 0.0)

    weighted_sum = (scores * weights).sum()
    weight_total = weights.sum()
    raw_score = weighted_sum / weight_total if weight_total > 0 else 0.0

    # Apply severity deductions
    total_deduction = sum(SEVERITY_DEDUCTION.get(s, 15) for s in misconception_severities)
    final_score = max(0.0, min(100.0, raw_score - total_deduction))
    return round(final_score, 1)


def aggregate(df: pd.DataFrame, analyses: list[dict]) -> dict:
    """
    Build the teacher_report structure from clean data + LLM analyses.

    analyses: list of dicts with keys:
        student_id, concept, misconception, explanation, severity, remediation_hint
    """
    now = pd.Timestamp.now(tz="UTC")
    analysis_map: dict[tuple, list] = {}
    for a in analyses:
        key = (a["student_id"], a["concept"])
        analysis_map.setdefault(key, []).append(a)

    report = {}
    for student_id, student_df in df.groupby("student_id"):
        sid = str(student_id)
        report[sid] = {"concepts": {}}
        for concept, concept_df in student_df.groupby("concept"):
            key = (sid, concept)
            concept_analyses = analysis_map.get(key, [])
            severities = [a["severity"] for a in concept_analyses]

            mastery = compute_mastery_score(concept_df, severities, now)

            report[sid]["concepts"][concept] = {
                "mastery_score": mastery,
                "total_attempts": len(concept_df),
                "correct_attempts": int(concept_df["is_correct"].sum()),
                "identified_misconceptions": [
                    a["misconception"] for a in concept_analyses
                ],
                "explanations": [
                    a["explanation"] for a in concept_analyses
                ],
                "remediation_hints": list({
                    a["remediation_hint"] for a in concept_analyses
                }),
                "mastery_band": (
                    "Urgent Intervention" if mastery <= 40
                    else "Targeted Review" if mastery <= 70
                    else "Mastered"
                ),
            }

    return report


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    input_path: str = "student_logs.json",
    output_path: str = "teacher_report.json",
    prompting_strategy: str = "few_shot",
    use_real_llm: bool = False,
    api_key: str = "",
) -> dict:
    log.info("═══ Misconception Analyzer Pipeline ════")

    # ── Step 1: Load & clean ──────────────────────────────────────────────────
    df = load_and_clean(input_path)
    if df.empty:
        log.error("No valid records found. Exiting.")
        return {}
    log.info("DataFrame shape after cleaning: %s", df.shape)

    # ── Step 2: Analyze incorrect submissions ─────────────────────────────────
    incorrect_df = df[~df["is_correct"]].copy()
    log.info("Incorrect submissions to analyze: %d", len(incorrect_df))

    analyses = []
    for _, row in incorrect_df.iterrows():
        result = analyze_misconception(
            row.to_dict(),
            strategy=prompting_strategy,
            use_real_llm=use_real_llm,
            api_key=api_key,
        )
        analyses.append({
            "student_id": row["student_id"],
            "concept":    row["concept"],
            **result,
        })
        log.info(
            "  %s | %-20s | [%s] %s",
            row["student_id"], row["concept"],
            result["severity"].upper(), result["misconception"],
        )
        if use_real_llm and api_key:
            log.info("  Waiting 30s to respect Gemini free-tier rate limit...")
            time.sleep(30)

    # ── Step 3: Aggregate into teacher report ─────────────────────────────────
    report = aggregate(df, analyses)

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log.info("Teacher report written to: %s", output_path)

    # ── Step 4: Console summary ───────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  TEACHER REPORT SUMMARY")
    print("═" * 60)
    for student, data in report.items():
        print(f"\n  {student}")
        for concept, info in data["concepts"].items():
            band = info["mastery_band"]
            score = info["mastery_score"]
            badge = "🔴" if band == "Urgent Intervention" else "🟡" if band == "Targeted Review" else "🟢"
            print(f"    {badge} {concept:<25} score={score:>5.1f}%  [{band}]")
            for m in info["identified_misconceptions"]:
                print(f"        ✗ {m}")
    print("\n" + "═" * 60)

    return report


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Misconception Analyzer Pipeline")
    parser.add_argument("--input",    default="student_logs.json", help="Path to student logs JSON")
    parser.add_argument("--output",   default="teacher_report.json", help="Path for output report")
    parser.add_argument("--strategy", default="few_shot", choices=["zero_shot", "few_shot"],
                        help="Prompting strategy (few_shot recommended)")
    parser.add_argument("--real-llm", action="store_true", help="Use Gemini API instead of mock")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if args.real_llm and not api_key:
        log.warning("--real-llm requested but GEMINI_API_KEY not set; falling back to mock.")

    run_pipeline(
        input_path=args.input,
        output_path=args.output,
        prompting_strategy=args.strategy,
        use_real_llm=args.real_llm,
        api_key=api_key,
    )
