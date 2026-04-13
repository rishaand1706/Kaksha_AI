# Misconception Analyzer Pipeline
### Assignment A — AI Engineer Intern

A lightweight Python data pipeline that ingests student interaction logs, uses an LLM to classify misconceptions, and produces an actionable teacher report with per-student concept mastery scores.

---

## Quick Start

```bash
pip install pandas requests

# Run with mock LLM (no API key needed)
python pipeline.py

# Run with real Gemini API
GEMINI_API_KEY=your_key python pipeline.py --real-llm

# Switch prompting strategy
python pipeline.py --strategy zero_shot
```

Output: `teacher_report.json`

---

## Project Structure

```
.
├── pipeline.py          # Main pipeline (all three stages)
├── student_logs.json    # Mock student interaction data (12 records, 2 malformed)
├── teacher_report.json  # Generated output
└── README.md
```

---

## Stage I — Data Processing

**`load_and_clean(filepath)`** loads `student_logs.json` into a Pandas DataFrame with these validation rules:

| Check | Rule |
|-------|------|
| Required fields | All 8 fields must be present; missing fields → row rejected |
| `student_id` | Must be a non-null, non-empty string |
| `is_correct` | Must be bool; `"true"`/`"false"` strings are coerced |
| `timestamp` | Must parse as ISO-8601; `Z` suffix and `+00:00` both accepted |
| Text fields | `subject`, `concept`, `question_text`, `correct_answer`, `student_answer` must be non-empty strings |

**Malformed rows in `student_logs.json`:**
- Row 10: `student_id: null` and `is_correct: "maybe"` (invalid bool + null ID)
- Row 11: missing `subject` field entirely

Both are logged as warnings and excluded from analysis.

---

## Stage II — Misconception Analysis (LLM)

### Prompting Strategies

Two strategies are implemented, selectable via `--strategy`:

#### `few_shot` (recommended, default)
Provides two worked examples before asking the model to analyze a new submission. The examples anchor the model to the expected JSON format and reasoning depth.

#### `zero_shot`
Direct instruction only — no examples. Faster but more prone to vague outputs like "calculation error" without identifying the underlying conceptual gap.

**Verdict:** `few_shot` consistently produced more specific misconception labels (e.g. *"Added numerators and denominators separately"* vs *"arithmetic error"*) and better-calibrated severity ratings. The few-shot examples effectively demonstrated the level of specificity expected.

### Resilience

The `analyze_misconception` function handles:
- **API timeouts** — 15s request timeout with exponential-backoff retry (up to 3 attempts)
- **HTTP errors** — non-retriable (4xx) errors raise immediately; 5xx errors retry
- **Malformed JSON** — regex strips markdown fences and finds the first `{...}` block
- **Missing keys** — validates all required keys; falls back to mock on failure
- **No API key** — silently uses the mock LLM

### Mock LLM

When no real API is available, `_mock_llm_analyze()` uses keyword pattern matching on `concept + question_text` to select a plausible misconception. All the exact prompts that would be sent to the real LLM are defined as `ZERO_SHOT_PROMPT` and `FEW_SHOT_PROMPT` constants in `pipeline.py`.

---

## Stage III — Concept Mastery Score

### Formula

```
1. Per attempt: score = 100 if correct else 0
2. Time weight:  w = 2^(−age_days / 30)   [half-life = 30 days]
3. Raw score  = Σ(score × w) / Σ(w)
4. Severity deduction per wrong answer: high=25pts, medium=15pts, low=5pts
5. Final score = clamp(raw_score − Σdeductions, 0, 100)
```

### Why this is actionable

- **Time-weighting** surfaces *recent* struggles rather than averaging over all history. A student who once failed but now consistently succeeds will show a high score.
- **Severity deductions** distinguish a careless arithmetic slip (low, −5) from a deep conceptual gap (high, −25), so the score reflects *how wrong* the student is, not just *how often*.
- **Mastery bands** give the teacher a direct action signal:
  - 🔴 0–40 → Urgent Intervention
  - 🟡 41–70 → Targeted Review
  - 🟢 71–100 → Mastered

### Output format

```json
{
  "S01": {
    "concepts": {
      "Fractions": {
        "mastery_score": 0.0,
        "total_attempts": 3,
        "correct_attempts": 1,
        "identified_misconceptions": ["Added numerators and denominators separately"],
        "explanations": ["Student ignored the need for a common denominator."],
        "remediation_hints": ["Use fraction bar diagrams to build intuition."],
        "mastery_band": "Urgent Intervention"
      }
    }
  }
}
```

---

## Substituting the API Key

The pipeline reads the key from the `GEMINI_API_KEY` environment variable:

```bash
export GEMINI_API_KEY=your_key_here
python pipeline.py --real-llm
```

To use a different LLM provider, replace `_call_gemini()` in `pipeline.py` with any function that accepts `(prompt: str, api_key: str) -> str`. The rest of the pipeline is provider-agnostic.

---

## Extending the Pipeline

| Want to... | Change |
|------------|--------|
| Add more misconception patterns | Extend `_MOCK_RULES` in `pipeline.py` |
| Adjust mastery half-life | Change `half_life_days` in `time_weight()` |
| Change severity deductions | Edit `SEVERITY_DEDUCTION` dict |
| Use a different LLM | Replace `_call_gemini()` |
| Add more student data | Append records to `student_logs.json` |
