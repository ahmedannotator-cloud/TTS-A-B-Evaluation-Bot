# TTS A/B Evaluation Bot

**A checklist-driven review workbench for pairwise TTS comparison.**

> The reviewer listens. The rules engine scores. The language model explains.

![UI overview](docs/screenshots/ui-overview.png)
> **Bring your own key.** This repository contains no API keys. Create your own Gemini API key, copy `.env.example` to `.env`, and set `GEMINI_API_KEY` before running the app.

## What it is

This is a local Flask application that supports a human reviewer who is comparing two text-to-speech clips, A and B, against the same script. The reviewer works through a six-dimension checklist for each clip; the app turns those selections into dimension verdicts with a deterministic rules engine, computes an overall preference, and uses Gemini to write short English rationales and a comparative justification. A separate Arabic analysis is generated for the report.

The tool does **not** ingest, play, or analyse audio files. It is the scoring and documentation layer that sits beside your listening workflow.

## What it is not

- It is not a MOS predictor and does not estimate audio quality from a waveform.
- It is not a trained preference model. Scoring is explicit token rules over the reviewer's checklist.
- It is not a benchmark or a leaderboard entry. It is a reviewer workbench.
- It is not a replacement for listening to both clips.

## How a review runs

```mermaid
flowchart LR
    S[Script + reference voice description] --> C[Reviewer checklist<br/>6 dimensions × 2 clips]
    C --> R[Token rules engine<br/>per dimension]
    R --> W[Weighted overall verdict]
    W --> G[Gemini writes rationales<br/>and justification]
    G --> V[Word-count, language,<br/>and phrase validation]
    V --> O[Report + local history]
    O --> F[Reviewer correction loop]
    F --> L[Local learning DB]
```

1. Enter the script (the text that was spoken) and a short description of the target speaker or reference voice.
2. For each clip, mark the positive and negative observations in the six dimensions, and add short readable notes.
3. The rules engine scores each dimension for A and B. Serious pronunciation deviations override the normal signal count.
4. The overall preference is computed from weighted dimension wins: pacing and intonation count double, and persona likeness is the tie-breaker.
5. Gemini writes the two non-comparative rationales and the comparative justification. Word counts, prohibited phrases, and the English-only rule are validated.
6. If the reviewer disagrees, the correction is stored locally; after the same correction pattern recurs three times, it can become an auto-applied rule for later reviews.

## The six dimensions

| Key | Dimension | Role in overall |
|---|---|---|
| `audio_and_recording_quality` | Audio and recording quality | Weight 1 |
| `pronunciation_faithfulness` | Pronunciation faithfulness | Weight 1; serious deviations force a verdict |
| `pacing` | Pacing and rhythm | Weight 2; always produces a winner |
| `intonation` | Intonation and stress | Weight 2; always produces a winner |
| `persona_likeness` | Similarity to the reference voice | Weight 1; tie-breaker |
| `nativeness` | Natural, native-sounding delivery | Weight 1 |

Each dimension has its own vocabulary of positive and negative signals (for example `signal_clean` vs `hiss_hum`, or `natural_pauses` vs `rushed_speech`). The checklist text is mapped to these tokens before scoring, so the engine works on structured observations rather than free-form sentiment.

## Scoring rules

- Each dimension compares the positive-signal score minus negative-signal score for A and B.
- A dimension returns `A Better`, `B Better`, `Both Good`, or `Both Bad`; pacing and intonation are forced to name a winner.
- The overall verdict is a weighted vote: `pacing` and `intonation` carry weight 2, the other four dimensions carry weight 1.
- If the weighted vote is tied, `persona_likeness` decides. If that is also tied, the current policy defaults to `A Better`.
- Pronunciation is checked first for a list of serious deviations; more serious errors lose the dimension even if the general signal count is positive.

These are policy choices, not empirically calibrated constants. They are visible and editable in `DIMENSION_CONFIG`, `compute_overall_from_dimensions`, and `score_dimension_logic` in `app.py`.

## Output validation

The generated text is checked before it reaches the report:

- Rationale A and B: 10–100 words each.
- Justification: 10–50 words and must refer to the selection with `my pick`, `the one I picked`, or `the one I chose`.
- Comparative phrases such as "Audio A", "better than", or "compared to" are rejected in the non-comparative rationales.
- The rationales and justification are kept English-only; an Arabic character block triggers replacement with safe text.
- If the model output is unusable, a template built from the dimension verdicts is used instead.

## Features

- Arabic-first RTL review interface with side-by-side A/B checklists.
- Six explicit dimensions with positive/negative observation tokens.
- Deterministic rules engine with per-dimension explanations and score details.
- Serious-pronunciation override.
- Weighted overall verdict with a documented tie-break policy.
- Gemini-written rationales and justification, with strict validation and a local fallback.
- Arabic analysis generated from the computed verdicts.
- Review and correction loop stored in a local learning database.
- Local history with per-evaluation review status.
- Single-file Flask app with no database server and no build step.

## Quick start

Requirements: Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

Download the repository as a ZIP (green **Code** button → **Download ZIP**), extract it, then open a terminal in the project folder:

```bash
python -m venv .venv
```

Windows:

```bat
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env`, paste your key, then run:

```bash
python app.py
```

Open <http://127.0.0.1:8080>.

The interface loads without a key, but report generation returns a clear configuration error until `GEMINI_API_KEY` is set.

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes for report generation | A single Gemini API key. |
| `GEMINI_API_KEYS` | No | Comma-separated keys used in rotation; takes precedence when set. |

Model names are constants at the top of `app.py`: `MODEL_PRIMARY` (`gemini-2.5-flash`) and `MODEL_FALLBACK` (`gemini-2.5-flash-lite`). Quota errors (HTTP 429 / `RESOURCE_EXHAUSTED`) rotate to the next key and retry.

The server binds to `127.0.0.1` only. Never commit `.env`; if a key is exposed, revoke it in Google AI Studio.

## HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Review interface. |
| POST | `/analyze` | JSON: `text_prompt`, `ref_voice`, `dimensions_a`, `dimensions_b`. Returns the full report. |
| POST | `/review` | JSON: `evaluation_id`, `corrected_dimensions`, `user_notes`. Stores a correction. |
| GET | `/history` | Returns stored evaluations. |
| GET | `/history_item/<index>` | Returns one stored evaluation. |

## Project structure

```text
TTS-A-B-Evaluation-Bot/
├── app.py                              # Flask app, rules engine, and UI
├── TTS_Evaluation_Rules_Engine.txt     # Human-readable rules database
├── requirements.txt
├── .env.example                        # Template only; no real keys
├── .gitignore
├── SECURITY.md
└── docs/
    └── screenshots/
        └── ui-overview.png
```

## Local data and privacy

The app writes three files next to `app.py`:

- `evaluation_history_v6.json` — evaluations and report text;
- `review_history_v6.json` — reviewer corrections;
- `learning_db.json` — keyword weights and learned rules.

All three are excluded by `.gitignore` because they can contain real client scripts, notes, and review data. They are created on first use. Delete them before sharing a copy of the project folder.

No audio is uploaded. The report text you submit is sent to the Gemini API under your key. The app has no authentication and is intended for local, single-user use.

## Limitations

- The rules engine matches checklist vocabulary, not audio. A reviewer who writes outside the supported token set can get an unexpected dimension verdict.
- Pacing and intonation always name a winner, and a complete tie defaults to A. This is a policy choice in the current code, not a measurement.
- The learning layer is a small local rule store, not a trained model. It should be treated as a convenience, not as ground truth.
- Rationales and justifications are English-only by design; the Arabic analysis is generated separately from the computed verdicts.
- The tool does not measure MOS, SNR, latency, or any acoustic property. Do not present its output as an objective audio metric.
- The app is a portfolio prototype, not a hardened production service.

## AI-assisted development

This project was built by Ahmed Osman with substantial AI assistance for code generation and refactoring. The six dimensions, checklist vocabulary, weighting policy, and review loop were designed and iterated by a human reviewer. The code is published as a workbench for inspection and reuse, not as validated measurement science.

## ملخص عربي

**بوت تقييم ثنائي لمقارنة مقطعين صوتيين من نماذج تحويل النص إلى كلام.**

- يعمل محليًا، ويحتاج مفتاح Gemini API واحدًا فقط لكتابة التبريرات.
- لا يرفع ملفات صوتية ولا يقيس جودة الصوت؛ هو طبقة التوثيق والتقييم بجانب الاستماع.
- ستة أبعاد: جودة التسجيل، دقة النطق، الإيقاع، التنغيم، تشابه الشخصية، والأصالة.
- النتيجة تُحسب بقواعد ثابتة من قوائم الملاحظات، مع وزن مضاعف للإيقاع والتنغيم.
- النموذج يكتب التبريرات فقط، وتُراجع الكلمات والعبارات الممنوعة قبل العرض.
- التصحيحات تُحفظ محليًا في قاعدة تعلم بسيطة، وملفات التاريخ مستثناة من Git.
- التشغيل عبر `python app.py` ثم فتح `http://127.0.0.1:8080`.
- لا ترفع ملف `.env` إلى GitHub، ولا تضع المفتاح داخل الكود.

## References and related work

- Blizzard Challenge 2025: recent TTS evaluation design and listening-test practice.
- "Beyond Naturalness" (2026): expanding TTS evaluation beyond a single naturalness score.
- SpeechMOS, SHEET, and UTMOSv2: open tools and models for speech quality and MOS-style prediction.
- VERSA and ATTEST: evaluation toolkits for speech generation and related tasks.
- General LLM-judge frameworks such as promptfoo and DeepEval, which informed the separation between deterministic scoring and generated explanation.

## License

## License

MIT License. See [LICENSE](LICENSE).
