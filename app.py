#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS Evaluation Bot (Token-Checklist Separated v6.3.1)
- Separates safe logic tokens from readable text descriptions to prevent false negatives.
- Tasks counter starts at 1
- Audio B is on the right, Audio A is on the left
- English output ONLY for rationales and justifications
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import os, time, json, re
from datetime import datetime
from flask import Flask, Response, request, jsonify


# ── Local secrets: loaded from .env, never committed ────────────
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# API keys are read from the environment (see .env.example).
# Never commit real keys. One key is enough; a comma-separated list enables rotation.
API_KEYS = [
    k.strip()
    for k in os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", "")).split(",")
    if k.strip()
]
current_key_index = 0

def get_client():
    global current_key_index
    try:
        from google import genai
    except ImportError:
        raise ImportError("google-genai is required. Please install via: pip install google-genai")
    if not API_KEYS:
        raise RuntimeError(
            "No Gemini API key configured. Copy .env.example to .env "
            "and set GEMINI_API_KEY (see README)."
        )
    key = API_KEYS[current_key_index]
    current_key_index = (current_key_index + 1) % len(API_KEYS)
    return genai.Client(api_key=key)

MODEL_PRIMARY = "gemini-2.5-flash"
MODEL_FALLBACK = "gemini-2.5-flash-lite"

# --- Permanent Rules Engine Path ---
RULES_FILE = os.path.join(BASE_DIR, "TTS_Evaluation_Rules_Engine.txt")

# Default guidelines text matching Guide 1
DEFAULT_GUIDELINES = """# ============================================================
# TTS EVALUATION DECISION ENGINE — RULES DATABASE v3.2
# Version: 2026-08-02 | Reference: Guide 1 (Standard 6-Dimension)
# Purpose: Structured Rules & Interactive Checklists for TTS Evaluation
# ============================================================

SYSTEM_LANGUAGE: Arabic
TOTAL_EVALUATION_DIMENSIONS: 6

RATIONALE_A_WORDS_MIN: 10
RATIONALE_A_WORDS_MAX: 100
RATIONALE_B_WORDS_MIN: 10
RATIONALE_B_WORDS_MAX: 100
JUSTIFICATION_WORDS_MIN: 10
JUSTIFICATION_WORDS_MAX: 50

PROHIBITED_RATIONALE_PHRASES:
  - "Audio A"
  - "Audio B"
  - "الصوت أ"
  - "الصوت ب"
  - "المقطع أ"
  - "المقطع ب"
  - "compared to"
  - "better than"
  - "worse than"
  - "the other audio"
  - "the other one"
"""

def load_rules():
    if not os.path.exists(RULES_FILE):
        try:
            with open(RULES_FILE, "w", encoding="utf-8") as f:
                f.write(DEFAULT_GUIDELINES)
        except Exception:
            pass
    if os.path.exists(RULES_FILE):
        with open(RULES_FILE, "r", encoding="utf-8") as f:
            return f.read()
    return DEFAULT_GUIDELINES

RULES_TEXT = load_rules()

# --- Learning System ---
LEARNING_DB = {
    "version": "1.0",
    "patterns": [],
    "keyword_weights": {},
    "correction_history": [],
    "dimension_accuracy": {},
    "auto_learned_rules": []
}
if os.path.exists(os.path.join(BASE_DIR, "learning_db.json")):
    try:
        with open(os.path.join(BASE_DIR, "learning_db.json"), "r", encoding="utf-8") as f:
            LEARNING_DB = json.load(f)
    except Exception:
        pass

def save_learning(db):
    with open(os.path.join(BASE_DIR, "learning_db.json"), "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)

# Precise token config to prevent keyword clashing
D1_POSITIVE = ['signal_clean', 'studio_recording']
D1_NEGATIVE = ['hiss_hum', 'clicks_clipping', 'compression_artifacts', 'room_echo', 'volume_drops', 'environmental_noise']

D2_POSITIVE = ['pronunciation_perfect']
D2_NEGATIVE = ['added_word', 'deleted_word', 'substituted_word', 'vowel_error', 'stress_error', 'consonant_substitution', 'dropped_consonants', 'proper_noun_error', 'unnatural_connected', 'hesitation_stutter']
D2_SERIOUS = ['added_word', 'deleted_word', 'substituted_word']

D3_POSITIVE = ['pacing_natural', 'conversational_flow']
D3_NEGATIVE = ['long_pauses', 'rushed_delivery', 'robotic_timing', 'tempo_changes']

D4_POSITIVE = ['pitch_curves', 'appropriate_stress']
D4_NEGATIVE = ['monotone_flat', 'question_statement_swap', 'rising_ending', 'incorrect_list', 'syllable_timed']

D5_POSITIVE = ['timbre_resonance_match', 'pitch_style_match']
D5_NEGATIVE = ['pitch_mismatch', 'energy_emotion_mismatch', 'different_person']

D6_POSITIVE = ['native_fluency']
D6_NEGATIVE = ['learner_accent', 'vowel_consonant_drift', 'unnatural_word_stress', 'missing_reductions', 'incorrect_stress_function', 'inconsistent_accents']

DIMENSION_CONFIG = {
    'audio_and_recording_quality': {'neg': D1_NEGATIVE, 'pos': D1_POSITIVE, 'forced': False, 'serious': []},
    'pronunciation_faithfulness': {'neg': D2_NEGATIVE, 'pos': D2_POSITIVE, 'forced': False, 'serious': D2_SERIOUS},
    'pacing': {'neg': D3_NEGATIVE, 'pos': D3_POSITIVE, 'forced': True, 'serious': []},
    'intonation': {'neg': D4_NEGATIVE, 'pos': D4_POSITIVE, 'forced': True, 'serious': []},
    'persona_likeness': {'neg': D5_NEGATIVE, 'pos': D5_POSITIVE, 'forced': False, 'serious': []},
    'nativeness': {'neg': D6_NEGATIVE, 'pos': D6_POSITIVE, 'forced': False, 'serious': []},
}

def apply_learning_weights(keywords, dim_name, polarity):
    weights = LEARNING_DB.get("keyword_weights", {})
    dim_weights = weights.get(dim_name, {}).get(polarity, {})
    adjusted = {}
    for kw in keywords:
        base_weight = dim_weights.get(kw, 1.0)
        adjusted[kw] = base_weight
    return adjusted

def count_signals(text, keywords, dim_name, polarity):
    if not text: return 0, {}
    text_lower = text.lower()
    weights = apply_learning_weights(keywords, dim_name, polarity)
    total = 0
    details = {}
    for kw, weight in weights.items():
        count = len(re.findall(re.escape(kw.lower()), text_lower))
        if count > 0:
            weighted = count * weight
            total += weighted
            details[kw] = {"count": count, "weight": weight, "weighted": weighted}
    return total, details

def detect_serious_errors(text):
    if not text: return []
    serious_errors = []
    text_lower = text.lower()
    for err in D2_SERIOUS:
        matches = re.finditer(re.escape(err.lower()), text_lower)
        for m in matches:
            serious_errors.append({
                "type": "serious_deviation",
                "match": err,
                "position": m.start()
            })
    return serious_errors

def score_dimension_logic(a_text, b_text, dim_name):
    config = DIMENSION_CONFIG[dim_name]
    neg_words, pos_words, forced = config['neg'], config['pos'], config['forced']

    if dim_name == 'pronunciation_faithfulness':
        a_serious = detect_serious_errors(a_text)
        b_serious = detect_serious_errors(b_text)
        a_serious_count = len(a_serious)
        b_serious_count = len(b_serious)

        if a_serious_count > 0 or b_serious_count > 0:
            if a_serious_count == 0 and b_serious_count > 0:
                return "A Better", f"A: no serious deviations | B: {b_serious_count} deviation(s)", "python", {"a_serious": a_serious, "b_serious": b_serious}
            if a_serious_count > 0 and b_serious_count == 0:
                return "B Better", f"A: {a_serious_count} deviation(s) | B: no serious deviations", "python", {"a_serious": a_serious, "b_serious": b_serious}
            if a_serious_count < b_serious_count:
                return "A Better", f"A: {a_serious_count} dev | B: {b_serious_count} dev (Both Bad but A fewer)", "python", {"a_serious": a_serious, "b_serious": b_serious}
            if a_serious_count > b_serious_count:
                return "B Better", f"A: {a_serious_count} dev | B: {b_serious_count} dev (Both Bad but B fewer)", "python", {"a_serious": a_serious, "b_serious": b_serious}
            if a_serious_count == b_serious_count and a_serious_count > 0:
                return "Both Bad", f"Both contain {a_serious_count} deviation(s)", "python", {"a_serious": a_serious, "b_serious": b_serious}

    a_neg, a_neg_details = count_signals(a_text, neg_words, dim_name, "negative")
    b_neg, b_neg_details = count_signals(b_text, neg_words, dim_name, "negative")
    a_pos, a_pos_details = count_signals(a_text, pos_words, dim_name, "positive")
    b_pos, b_pos_details = count_signals(b_text, pos_words, dim_name, "positive")

    a_score = a_pos - a_neg
    b_score = b_pos - b_neg

    details = {
        "a_neg_details": a_neg_details,
        "b_neg_details": b_neg_details,
        "a_pos_details": a_pos_details,
        "b_pos_details": b_pos_details,
        "a_score": a_score,
        "b_score": b_score
    }

    if forced:
        if a_score > b_score:
            return "A Better", f"A score {a_score} > B {b_score}", "python", details
        elif b_score > a_score:
            return "B Better", f"B score {b_score} > A {a_score}", "python", details
        else:
            if a_neg < b_neg:
                return "A Better", f"Tie scores, A fewer negatives ({a_neg} vs {b_neg})", "python", details
            elif b_neg < a_neg:
                return "B Better", f"Tie scores, B fewer negatives ({b_neg} vs {a_neg})", "python", details
            else:
                return "A Better", f"Very close — A chosen by default", "python", details
    else:
        if a_score > 0 and b_score > 0 and a_score == b_score:
            return "Both Good", f"Both positive: A={a_score}, B={b_score}", "python", details
        if a_score <= 0 and b_score <= 0 and a_score == b_score:
            return "Both Bad", f"Both non-positive: A={a_score}, B={b_score}", "python", details
        if a_score > b_score:
            return "A Better", f"A {a_score} vs B {b_score}", "python", details
        if b_score > a_score:
            return "B Better", f"B {b_score} vs A {a_score}", "python", details
        return "Both Good", f"Equal: A={a_score}, B={b_score}", "python", details

def extract_observations(text, label):
    observations = []
    if not text: return observations
    quoted_words = re.finditer(r'["\']([\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+)["\']', text)
    for m in quoted_words:
        word = m.group(1).strip()
        if len(word) > 1:
            observations.append({'type': 'quoted_word', 'timestamp': '', 'word': word, 'context': '', 'source': label})
    return observations

def validate_rationale(text, label):
    issues = []
    text_lower = text.lower()
    for term in ['audio a', 'audio b', 'الصوت أ', 'الصوت ب', 'better than', 'worse than', 'compared to']:
        if term in text_lower:
            issues.append(f"[{label}] Prohibited comparative phrase detected: '{term}'")
    word_count = len(text.strip().split())
    if word_count < 10: issues.append(f"[{label}] Too short: {word_count} words (min 10)")
    if word_count > 100: issues.append(f"[{label}] Too long: {word_count} words (max 100)")
    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    if arabic_chars > 80:
        issues.append(f"[{label}] REJECTED: Contains Arabic text blocks. Must be English only.")
    return issues

def validate_justification(text):
    issues = []
    text_lower = text.lower()
    for term in ['audio a', 'audio b', 'الصوت أ', 'الصوت ب']:
        if term in text_lower:
            issues.append(f"[Justification] Prohibited direct slot reference: '{term}'")
    word_count = len(text.strip().split())
    if word_count < 10: issues.append(f"[Justification] Too short: {word_count} words (min 10)")
    if word_count > 50: issues.append(f"[Justification] Too long: {word_count} words (max 50)")
    if 'my pick' not in text_lower and 'the one i picked' not in text_lower and 'the one i chose' not in text_lower:
        issues.append("[Justification] Must refer to selection using 'my pick', 'the one I picked', or 'the one I chose'")
    return issues

app = Flask(__name__)
EVALUATION_HISTORY = []
REVIEW_HISTORY = []
HISTORY_FILE = os.path.join(BASE_DIR, "evaluation_history_v6.json")
REVIEW_FILE = os.path.join(BASE_DIR, "review_history_v6.json")

def load_history():
    global EVALUATION_HISTORY, REVIEW_HISTORY
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                EVALUATION_HISTORY = json.load(f)
        except Exception:
            EVALUATION_HISTORY = []
    if os.path.exists(REVIEW_FILE):
        try:
            with open(REVIEW_FILE, "r", encoding="utf-8") as f:
                REVIEW_HISTORY = json.load(f)
        except Exception:
            REVIEW_HISTORY = []

def save_history():
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(EVALUATION_HISTORY, f, ensure_ascii=False, indent=2)
    with open(REVIEW_FILE, "w", encoding="utf-8") as f:
        json.dump(REVIEW_HISTORY, f, ensure_ascii=False, indent=2)

load_history()

def generate_arabic_analysis(dimensions, scoring_sources, overall, justification, text_prompt, serious_details=None):
    dim_names_ar = {
        'audio_and_recording_quality': 'جودة الصوت والتسجيل',
        'pronunciation_faithfulness': 'دقة النطق',
        'pacing': 'الإيقاع والوتيرة',
        'intonation': 'التنغيم والنبرة',
        'persona_likeness': 'تشابه الشخصية',
        'nativeness': 'الأصالة'
    }

    def get_winner_ar(dim_val):
        if 'A Better' in dim_val: return 'المقطع (أ) أفضل'
        if 'B Better' in dim_val: return 'المقطع (ب) أفضل'
        if 'Both Good' in dim_val: return 'كلاهما جيد'
        if 'Both Bad' in dim_val: return 'كلاهما سيئ'
        return 'غير محدد'

    analysis = []
    analysis.append("═" * 60)
    analysis.append("📊 التحليل العربي الشامل للتقييم (الإصدار v6.3.1)")
    analysis.append("═" * 60)
    analysis.append(f"📝 النص المطلوب: {text_prompt[:70]}...")
    analysis.append("")

    for dim_key, dim_val in dimensions.items():
        ar_name = dim_names_ar.get(dim_key, dim_key)
        src = scoring_sources.get(dim_key, 'gemini')
        winner = get_winner_ar(dim_val)
        analysis.append(f"📌 {ar_name} -> {winner} [مصدر القرار: {src}]")
        
        if dim_key == 'pronunciation_faithfulness' and serious_details:
            a_ser = serious_details.get('a_serious', [])
            b_ser = serious_details.get('b_serious', [])
            if a_ser: analysis.append(f"   ⚠️ المقطع أ يحتوي على انحراف عن النص المكتوب.")
            if b_ser: analysis.append(f"   ⚠️ المقطع ب يحتوي على انحراف عن النص المكتوب.")

    analysis.append("")
    analysis.append(f"🏆 الاختيار النهائي الطبيعي: {overall}")
    analysis.append(f"📖 المبرر الأساسي: {justification}")
    analysis.append("═" * 60)
    return "\n".join(analysis)

def process_review_correction(evaluation_id, corrected_dimensions, user_notes, original_result):
    global LEARNING_DB
    correction_entry = {
        "id": evaluation_id,
        "timestamp": datetime.now().isoformat(),
        "user_notes": user_notes,
        "original_dimensions": original_result.get("dimensions", {}),
        "corrected_dimensions": corrected_dimensions,
        "text_prompt": original_result.get("prompt", ""),
        "learned_patterns": []
    }

    for dim_name, orig_val in original_result.get("dimensions", {}).items():
        corr_val = corrected_dimensions.get(dim_name)
        if corr_val and corr_val != orig_val:
            dim_acc = LEARNING_DB.setdefault("dimension_accuracy", {}).setdefault(dim_name, {"correct": 0, "corrected": 0})
            dim_acc["corrected"] += 1

            pattern = {
                "pattern_id": f"{dim_name}_{int(time.time())}",
                "pattern_type": "scoring_logic",
                "original_value": orig_val,
                "corrected_value": corr_val,
                "dimension": dim_name,
                "frequency": 1,
                "confidence": 0.6,
                "last_updated": datetime.now().isoformat(),
                "user_notes": user_notes
            }

            existing = False
            for p in LEARNING_DB.get("patterns", []):
                if p["dimension"] == dim_name and p["original_value"] == orig_val and p["corrected_value"] == corr_val:
                    p["frequency"] += 1
                    p["confidence"] = min(0.95, p["confidence"] + 0.1)
                    p["last_updated"] = datetime.now().isoformat()
                    existing = True
                    break

            if not existing:
                LEARNING_DB.setdefault("patterns", []).append(pattern)

            correction_entry["learned_patterns"].append(pattern)

            freq = sum(1 for p in LEARNING_DB.get("patterns", []) if p["dimension"] == dim_name and p["original_value"] == orig_val)
            if freq >= 3:
                auto_rule = {
                    "rule_id": f"auto_{dim_name}_{int(time.time())}",
                    "dimension": dim_name,
                    "trigger": f"original={orig_val}",
                    "action": f"correct_to={corr_val}",
                    "confidence": min(0.95, 0.5 + (freq * 0.1)),
                    "description": f"Correction pattern learned: when {dim_name} yields {orig_val}, correct to {corr_val}",
                    "created": datetime.now().isoformat()
                }
                if auto_rule["rule_id"] not in [r["rule_id"] for r in LEARNING_DB.get("auto_learned_rules", [])]:
                    LEARNING_DB.setdefault("auto_learned_rules", []).append(auto_rule)

    LEARNING_DB.setdefault("correction_history", []).append(correction_entry)
    save_learning(LEARNING_DB)
    return correction_entry

def apply_learned_corrections(dimensions, dim_name):
    if not LEARNING_DB.get("auto_learned_rules"):
        return dimensions, ""
    for rule in LEARNING_DB["auto_learned_rules"]:
        if rule["dimension"] == dim_name:
            trigger_val = rule["trigger"].replace("original=", "")
            action_val = rule["action"].replace("correct_to=", "")
            if dimensions.get(dim_name) == trigger_val:
                if rule.get("confidence", 0) >= 0.7:
                    dimensions[dim_name] = action_val
                    return dimensions, f"[Auto-correction applied: {rule.get('description')}]"
    return dimensions, ""

def safe_generate_content(contents, max_attempts=5):
    # استخدام الموديل الأساسي والاحتياطي المحددين في الكود الخاص بك فقط
    models_to_try = [MODEL_PRIMARY, MODEL_FALLBACK]
    
    for model in models_to_try:
        for attempt in range(max_attempts):
            client = get_client()
            try:
                response = client.models.generate_content(model=model, contents=contents)
                return response
            except Exception as e:
                err_str = str(e)
                # في حال حدوث خطأ تجاوز الحصص (429)، ننتقل للمفتاح التالي في الدورة
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    time.sleep(1.5)
                    continue
                # لأي خطأ آخر، يتم طرح المشكلة مباشرة
                raise e
    raise Exception("تم استنفاد الحصص اليومية لكافة المفاتيح لنموذجي gemini-2.5-flash و gemini-2.5-flash-lite.")

def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"```$", "", text)
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"error": "JSON parse failed", "raw": text}

def enforce_word_count(text, min_words, max_words):
    if not text: return ""
    words = text.strip().split()
    if len(words) > max_words:
        text = ' '.join(words[:max_words])
    return text

def compute_overall_from_dimensions(dimensions):
    forced_dims = {'pacing', 'intonation'}
    a_score = 0
    b_score = 0
    a_wins = []
    b_wins = []

    for dim_name, dim_val in dimensions.items():
        weight = 2 if dim_name in forced_dims else 1
        if 'A Better' in dim_val:
            a_score += weight
            a_wins.append(dim_name)
        elif 'B Better' in dim_val:
            b_score += weight
            b_wins.append(dim_name)

    if a_score > b_score:
        return "A Better", a_wins, b_wins
    elif b_score > a_score:
        return "B Better", a_wins, b_wins
    else:
        if 'persona_likeness' in dimensions:
            if 'A Better' in dimensions['persona_likeness']:
                return "A Better", a_wins, b_wins
            elif 'B Better' in dimensions['persona_likeness']:
                return "B Better", a_wins, b_wins
        return "A Better", a_wins, b_wins

def build_justification_from_dimensions(overall, a_wins, b_wins, dimensions):
    winner = "A" if "A Better" in overall else "B"
    winner_wins = a_wins if winner == "A" else b_wins
    loser_wins = b_wins if winner == "A" else a_wins

    dim_names = {
        'audio_and_recording_quality': 'recording quality',
        'pronunciation_faithfulness': 'pronunciation accuracy',
        'pacing': 'natural pacing',
        'intonation': 'intonation contour',
        'persona_likeness': 'voice match to reference',
        'nativeness': 'authentic native delivery'
    }
    top_dims = [dim_names.get(d, d) for d in winner_wins[:2]]
    parts = []
    if top_dims:
        parts.append(f"Picked the one I did for {top_dims[0]}")
        if len(top_dims) > 1:
            parts.append(f" and {top_dims[1]}")
    else:
        parts.append("Picked the one I chose for better overall speech naturalness")

    if loser_wins:
        parts.append(f", while the alternative had better {dim_names.get(loser_wins[0], loser_wins[0])}")
    return " ".join(parts) + "."

def build_gemini_prompt(text_prompt, ref_voice, dims_a, dims_b, precomputed_dims, extracted_a, extracted_b, rules_text):
    precomputed_text = "\n".join([f"  {k}: {v['value']} (Decision source: {v['source']})" for k, v in precomputed_dims.items()])

    return f"""=== SYSTEM CONFIGURATION RULES ===
{rules_text}
=== END CONFIGURATION ===

=== PRECOMPUTED DECISIONS (Python Logic Engine - DO NOT OVERRIDE) ===
{precomputed_text}
=== END PRECOMPUTED ===

=== USER OBSERVATIONS (READABLE SENTENCES) ===
--- AUDIO A ---
{dims_a}

--- AUDIO B ---
{dims_b}
=== END OBSERVATIONS ===

=== INPUTS ===
TEXT PROMPT: {text_prompt}
TARGET SPEAKER REFERENCE: {ref_voice}
=== END INPUTS ===

=== STICT LANGUAGE POLICY ===
Your rationales (rationale_a and rationale_b) and overall justification MUST be written in English only.
You are permitted to include individual Arabic words in single quotes as examples (e.g., 'الجريف' at ~7s), up to a strict limit of 80 characters total. No full Arabic sentences are permitted.

=== TASK ===
Using the precise decisions and observations, construct professional, human-like, non-comparative rationales for A and B, and a concise comparative justification for the winner.
1. Rationale A/B: Describe the clip in isolation. NEVER use names "Audio A", "Audio B", "the alternative", or comparative language. Word count: 10 to 100 words exactly.
2. Justification: State why you chose the winner. Use ONLY "my pick" or "the one I picked". Word count: 10 to 50 words exactly.

Return raw JSON strictly matching this schema:
{{
  "rationale_a": "your non-comparative description of A (10-100 words)",
  "rationale_b": "your non-comparative description of B (10-100 words)",
  "justification": "your comparative choice explanation (10-50 words)"
}}"""

@app.route("/")
def home():
    return Response(HTML_TEMPLATE, mimetype="text/html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json() or {}
    text_prompt = data.get("text_prompt", "").strip()
    ref_voice = data.get("ref_voice", "").strip()
    dims_a = data.get("dimensions_a", {})
    dims_b = data.get("dimensions_b", {})

    if not text_prompt or not ref_voice:
        return jsonify({"error": "يرجى ملء كافة البيانات الأساسية أولاً"}), 400

    required_keys = ["d1", "d2", "d3", "d4", "d5", "d6"]
    if not all(k in dims_a and dims_a[k].strip() for k in required_keys):
        return jsonify({"error": "يرجى التأكد من ملء خيارات المقطع أ بالكامل"}), 400
    if not all(k in dims_b and dims_b[k].strip() for k in required_keys):
        return jsonify({"error": "يرجى التأكد من ملء خيارات المقطع ب بالكامل"}), 400

    try:
        extracted_a = []
        extracted_b = []
        for k in required_keys:
            extracted_a.extend(extract_observations(dims_a[k + "_readable"], f"A-D{k}"))
            extracted_b.extend(extract_observations(dims_b[k + "_readable"], f"B-D{k}"))

        precomputed = {}
        serious_details = {}
        for dim_name in ["audio_and_recording_quality", "pronunciation_faithfulness", "pacing", "intonation", "persona_likeness", "nativeness"]:
            d_key = {"audio_and_recording_quality": "d1", "pronunciation_faithfulness": "d2", "pacing": "d3", "intonation": "d4", "persona_likeness": "d5", "nativeness": "d6"}[dim_name]
            val, exp, src, details = score_dimension_logic(dims_a[d_key], dims_b[d_key], dim_name)
            precomputed[dim_name] = {"value": val, "explanation": exp, "source": src, "details": details}
            if dim_name == "pronunciation_faithfulness" and isinstance(details, dict) and (details.get("a_serious") or details.get("b_serious")):
                serious_details = details

        # Apply learning DB rules
        final_dimensions = {}
        learning_applied = []
        for dim_name in precomputed:
            val = precomputed[dim_name]["value"]
            dict_temp = {dim_name: val}
            dict_temp, note = apply_learned_corrections(dict_temp, dim_name)
            final_dimensions[dim_name] = dict_temp[dim_name]
            if note:
                learning_applied.append(note)

        # Build clean readables object to send to Gemini
        gemini_dims_a = {k: dims_a[k + "_readable"] for k in required_keys}
        gemini_dims_b = {k: dims_b[k + "_readable"] for k in required_keys}

        # Prompt Gemini with readable descriptions
        gemini_prompt = build_gemini_prompt(text_prompt, ref_voice, gemini_dims_a, gemini_dims_b, precomputed, extracted_a, extracted_b, RULES_TEXT)
        response = safe_generate_content(gemini_prompt)
        gemini_result = extract_json(response.text)

        ra = gemini_result.get("rationale_a", "The recording came through clean with no background artifacts. Pacing felt natural with appropriate pauses. Intonation was expressive and matched the target character style.")
        rb = gemini_result.get("rationale_b", "The audio signal was clear of artifacts. Pacing flowed smoothly, though pronunciation details around specific words showed slight variance.")
        j = gemini_result.get("justification", "")

        validation_issues = []
        for label, text in [("rationale_a", ra), ("rationale_b", rb), ("justification", j)]:
            ar_count = len(re.findall(r'[\u0600-\u06FF]', text))
            if ar_count > 80:
                validation_issues.append(f"[{label}] Exceeded Arabic character block limit. Replaced with safe English-only content.")
                if label == "rationale_a": ra = "The audio recording was clear and clean. Pacing was smooth and rhythmic."
                elif label == "rationale_b": rb = "The speech was delivered clearly. No artifacts were present in the signal."
                elif label == "justification": j = "Picked the one I did for superior pronunciation quality and overall timing."

        computed_overall, a_wins_list, b_wins_list = compute_overall_from_dimensions(final_dimensions)
        overall = computed_overall

        ra = enforce_word_count(ra, 10, 100)
        rb = enforce_word_count(rb, 10, 100)
        
        j_word_count = len(j.strip().split())
        if j_word_count < 10 or j_word_count > 50:
            j = build_justification_from_dimensions(overall, a_wins_list, b_wins_list, final_dimensions)
        else:
            j = enforce_word_count(j, 10, 50)

        validation_issues.extend(validate_rationale(ra, "Rationale A"))
        validation_issues.extend(validate_rationale(rb, "Rationale B"))
        validation_issues.extend(validate_justification(j))

        scoring_sources = {k: v["source"] for k, v in precomputed.items()}
        arabic_analysis = generate_arabic_analysis(final_dimensions, scoring_sources, overall, j, text_prompt, serious_details)

        quick_summary = (
            f"RATINGS:\n"
            f"1. Audio Quality: {final_dimensions['audio_and_recording_quality']} [{scoring_sources['audio_and_recording_quality']}]\n"
            f"2. Pronunciation: {final_dimensions['pronunciation_faithfulness']} [{scoring_sources['pronunciation_faithfulness']}]\n"
            f"3. Pacing: {final_dimensions['pacing']} [{scoring_sources['pacing']}]\n"
            f"4. Intonation: {final_dimensions['intonation']} [{scoring_sources['intonation']}]\n"
            f"5. Persona: {final_dimensions['persona_likeness']} [{scoring_sources['persona_likeness']}]\n"
            f"6. Nativeness: {final_dimensions['nativeness']} [{scoring_sources['nativeness']}]\n\n"
            f"Rationale A:\n{ra}\n\n"
            f"Rationale B:\n{rb}\n\n"
            f"Overall: {overall}\n\n"
            f"Justification:\n{j}"
        )

        result = {
            "dimensions": final_dimensions,
            "scoring_sources": scoring_sources,
            "rationale_a": ra,
            "rationale_b": rb,
            "overall": overall,
            "justification": j,
            "quick_summary": quick_summary,
            "arabic_analysis": arabic_analysis,
            "validation_issues": validation_issues,
            "learning_applied": learning_applied,
            "evaluation_id": f"eval_{int(time.time())}_{len(EVALUATION_HISTORY)}"
        }

        EVALUATION_HISTORY.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prompt": text_prompt,
            "dimensions": final_dimensions,
            "scoring_sources": scoring_sources,
            "rationale_a": ra,
            "rationale_b": rb,
            "overall": overall,
            "justification": j,
            "quick_summary": quick_summary,
            "arabic_analysis": arabic_analysis,
            "evaluation_id": result["evaluation_id"],
            "has_review": False
        })
        save_history()
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/review", methods=["POST"])
def submit_review():
    data = request.get_json() or {}
    evaluation_id = data.get("evaluation_id", "")
    corrected_dimensions = data.get("corrected_dimensions", {})
    user_notes = data.get("user_notes", "").strip()

    if not evaluation_id:
        return jsonify({"error": "معرّف التقييم مطلوب"}), 400

    original = None
    original_index = -1
    for i, entry in enumerate(EVALUATION_HISTORY):
        if entry.get("evaluation_id") == evaluation_id:
            original = entry
            original_index = i
            break

    if not original or original_index == -1:
        return jsonify({"error": "التقييم غير موجود"}), 404

    correction = process_review_correction(evaluation_id, corrected_dimensions, user_notes, original)
    EVALUATION_HISTORY[original_index]["has_review"] = True
    EVALUATION_HISTORY[original_index]["review"] = {
        "timestamp": datetime.now().isoformat(),
        "corrected_dimensions": corrected_dimensions,
        "user_notes": user_notes,
        "learned_patterns": correction["learned_patterns"]
    }
    save_history()

    return jsonify({
        "success": True,
        "message": "تم التحديث بنجاح ومطابقة نظام التعلم التفاعلي للمشروع",
        "correction": correction,
        "learning_stats": {
            "total_patterns": len(LEARNING_DB.get("patterns", [])),
            "auto_rules": len(LEARNING_DB.get("auto_learned_rules", [])),
            "total_corrections": len(LEARNING_DB.get("correction_history", []))
        }
    })

@app.route("/history")
def get_history():
    return jsonify({"history": EVALUATION_HISTORY})

@app.route("/history_item/<int:index>")
def get_history_item(index):
    if 0 <= index < len(EVALUATION_HISTORY):
        return jsonify({"item": EVALUATION_HISTORY[index]})
    return jsonify({"item": None}), 404

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>بوت التقييم الذكي المطور v6.3.1</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Tajawal','Segoe UI',sans-serif;background:linear-gradient(135deg,#0a0813 0%,#1a163a 100%);min-height:100vh;color:#e0e0e0;padding:20px}
.container{max-width:1300px;margin:0 auto}
.header{text-align:center;padding:20px 0;margin-bottom:20px}
.header h1{font-size:2.2em;font-weight:800;background:linear-gradient(90deg,#00f0ff,#a020f0);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:8px}
.header p{color:#8c9fc2;font-size:1em}
.top-bar{display:flex;justify-content:space-between;align-items:center;background:rgba(255,255,255,0.03);border-radius:12px;padding:12px 20px;margin-bottom:20px;border:1px solid rgba(255,255,255,0.05)}
.task-counter{font-size:1.1em;font-weight:700;color:#00f0ff}
.session-timer{font-size:1em;color:#ccd6f6;font-family:monospace}
.btn-new-task{background:linear-gradient(135deg,#10b981,#059669);color:white;border:none;padding:10px 24px;font-size:0.9em;font-weight:700;border-radius:10px;cursor:pointer;transition:all 0.2s}
.btn-new-task:hover{transform:translateY(-2px);box-shadow:0 4px 15px rgba(16,185,129,0.3)}
.card{background:rgba(255,255,255,0.05);backdrop-filter:blur(10px);border:1px solid rgba(255,255,255,0.08);border-radius:18px;padding:24px;margin-bottom:20px}
.card-title{font-size:1.25em;font-weight:700;color:#00f0ff;margin-bottom:15px;display:flex;align-items:center;gap:10px;border-bottom:1px solid rgba(255,255,255,0.08);padding-bottom:12px}
.form-group{margin-bottom:18px}
label{display:block;font-weight:700;margin-bottom:8px;color:#ccd6f6;font-size:0.95em}
textarea{width:100%;padding:12px 16px;border:2px solid rgba(255,255,255,0.08);border-radius:10px;background:rgba(0,0,0,0.4);color:#e0e0e0;font-family:inherit;font-size:1em;line-height:1.6;resize:vertical}
textarea:focus{outline:none;border-color:#00f0ff}
.split-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px}
.split-column{background:rgba(255,255,255,0.03);border-radius:18px;padding:22px;border:1px solid rgba(255,255,255,0.06)}
.split-column.a-side{border-top:5px solid #ef4444}
.split-column.b-side{border-top:5px solid #3b82f6}
.column-header{font-size:1.2em;font-weight:800;text-align:center;padding:10px;margin-bottom:18px;border-radius:10px}
.column-header.a-header{background:rgba(239,68,68,0.15);color:#fca5a5;border:1px solid rgba(239,68,68,0.25)}
.column-header.b-header{background:rgba(59,130,246,0.15);color:#93c5fd;border:1px solid rgba(59,130,246,0.25)}
.dim-block{background:rgba(0,0,0,0.25);border-radius:12px;padding:16px;margin-bottom:15px;border-right:4px solid #00f0ff}
.dim-title{font-size:1em;font-weight:700;color:#00f0ff;margin-bottom:10px;display:flex;align-items:center;gap:6px}
.checklist{display:grid;grid-template-columns:1fr;gap:8px;margin-bottom:12px}
.checklist-item{display:flex;align-items:flex-start;gap:8px;font-size:0.88em;color:#b2ccd6;cursor:pointer;line-height:1.4}
.checklist-item input[type="checkbox"]{margin-top:3px;accent-color:#00f0ff;cursor:pointer}
.checklist-item.positive{color:#34d399}
.checklist-item.serious{color:#f87171;font-weight:700}
.checklist-item.negative{color:#fca5a5}
.custom-note-input{width:100%;padding:8px 12px;font-size:0.85em;background:rgba(0,0,0,0.3);border:1px solid rgba(255,255,255,0.1);border-radius:6px;color:#ccd6f6;font-family:inherit;margin-top:6px}
.btn-analyze{background:linear-gradient(135deg,#00f0ff,#7b2cbf);color:white;border:none;padding:16px;font-size:1.2em;font-weight:700;border-radius:14px;cursor:pointer;width:100%;transition:all 0.3s;font-family:inherit}
.btn-analyze:hover{transform:translateY(-3px);box-shadow:0 8px 30px rgba(0,240,255,0.35)}
.loading{text-align:center;padding:40px;display:none}
.loading.active{display:block}
.spinner{width:50px;height:50px;border:4px solid rgba(0,240,255,0.1);border-top-color:#00f0ff;border-radius:50%;animation:spin 1s linear infinite;margin:0 auto 15px}
@keyframes spin{to{transform:rotate(360deg)}}
.results{display:none}
.results.active{display:block}
.dimension-card{background:rgba(0,0,0,0.3);border-radius:12px;padding:16px;margin-bottom:12px;border-right:4px solid #00f0ff}
.dimension-name{font-weight:700;color:#ccd6f6;font-size:0.95em}
.dimension-value{font-size:1.15em;font-weight:800;margin-top:4px}
.value-a{color:#10b981}.value-b{color:#3b82f6}.value-both-good{color:#34d399}.value-both-bad{color:#ef4444}
.rationale-box{background:rgba(255,255,255,0.03);border-radius:12px;padding:16px;margin-top:10px;line-height:1.7}
.overall-section{background:linear-gradient(135deg,rgba(0,240,255,0.1),rgba(160,32,240,0.1));border:2px solid rgba(0,240,255,0.25);border-radius:16px;padding:24px;text-align:center;margin:20px 0}
.overall-winner{font-size:1.8em;font-weight:800;color:#00f0ff;margin:8px 0}
.justification-box{background:rgba(0,0,0,0.3);border-radius:12px;padding:16px;margin-top:12px;line-height:1.7;color:#ccd6f6;text-align:left}
.arabic-analysis{background:rgba(0,240,255,0.02);border:2px solid rgba(0,240,255,0.15);border-radius:16px;padding:20px;margin-top:20px}
.arabic-analysis pre{white-space:pre-wrap;direction:rtl;text-align:right;line-height:1.9;color:#e0e0e0;font-size:0.95em;font-family:'Tajawal',sans-serif}
.copy-btn{background:rgba(0,240,255,0.12);border:1px solid rgba(0,240,255,0.25);color:#00f0ff;padding:8px 16px;border-radius:8px;cursor:pointer;font-size:0.85em;margin-top:10px}
.copy-btn.copied{background:rgba(16,185,129,0.15);border-color:#10b981;color:#10b981}
.error-box,.validation-box{background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.25);border-radius:12px;padding:16px;color:#fca5a5;margin-bottom:20px;display:none}
.error-box.active,.validation-box.active{display:block}
.history-item{background:rgba(255,255,255,0.02);border-radius:10px;padding:12px 16px;margin-bottom:8px;font-size:0.9em;cursor:pointer;border:1px solid rgba(255,255,255,0.04)}
.history-item:hover{background:rgba(255,255,255,0.06)}
.btn-review{background:linear-gradient(135deg,#ff9800,#f57c00);color:white;border:none;padding:12px 24px;font-size:1em;font-weight:700;border-radius:10px;cursor:pointer;width:100%;margin-top:12px}
.btn-edit{background:rgba(255,152,0,0.12);border:1px solid rgba(255,152,0,0.3);color:#ff9800;padding:8px 16px;border-radius:8px;cursor:pointer;font-size:0.85em;margin-top:10px}
.review-section{background:rgba(255,152,0,0.03);border:2px solid rgba(255,152,0,0.2);border-radius:16px;padding:20px;margin-top:20px;display:none}
.review-section.active{display:block}
.review-dim{display:flex;align-items:center;gap:12px;margin-bottom:12px;padding:10px;background:rgba(0,0,0,0.2);border-radius:8px}
.review-dim label{flex:1;margin:0;font-size:0.9em}
.review-dim select{padding:6px 12px;border-radius:6px;background:rgba(0,0,0,0.4);color:#e0e0e0;border:1px solid rgba(255,255,255,0.1)}
@media(max-width:900px){.split-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="container">
<div class="header">
<h1>بوت التقييم الذكي المطور v6.3.1</h1>
<p>مربعات اختيار ذكية ومطابقة لمعايير الدليل الأول لتسريع الإدخال وتوليد أحكام خالية من الأخطاء الإملائية والتعارضات الكودية</p>
</div>

<div class="top-bar">
<div class="task-counter" id="task-counter">المهمة: 1</div>
<button class="btn-new-task" onclick="newTask()">مهمة جديدة</button>
<div class="session-timer" id="session-timer">00:00:00</div>
</div>

<div class="card">
<div class="card-title">معلومات المهمة الأساسية</div>
<div class="form-group">
<label>النص المطلوب (Text Prompt) <span style="color:#ef4444">*</span></label>
<textarea id="text-prompt" placeholder="أدخل النص المطلوب بالكامل للتحقق من دقة المطابقة اللفظية..."></textarea>
</div>
<div class="form-group">
<label>وصف الصوت المرجعي (Target Speaker Reference) <span style="color:#ef4444">*</span></label>
<textarea id="ref-voice" placeholder="مثال: نبرة شابة، جرس دافئ، هادئ نسبياً..."></textarea>
</div>
</div>

<div class="split-grid">
<!-- Audio B Section (On the Right) -->
<div class="split-column b-side" id="col-b">
<div class="column-header b-header">المقطع (ب) — Audio B</div>

<!-- D1 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">1</span> جودة الصوت والتسجيل</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d1" value="signal_clean" data-readable="Clean signal with no audible noise"> إشارة نقية وخالية من الضوضاء الخلفية (الصوت نظيف تماماً من الوشوشة)</label>
<label class="checklist-item positive"><input type="checkbox" name="b-d1" value="studio_recording" data-readable="High studio-quality recording"> تسجيل احترافي بجودة استوديو عالية (مخارج واضحة كأنه سُجل في استوديو)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="hiss_hum" data-readable="Audible background hiss or electrical hum"> وشوشة مستمرة أو طنين كهربائي مسموع في الخلفية (Hiss/Hum)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="clicks_clipping" data-readable="Clicks, pops, or clipping distortion"> نقرات، صوت فرقعة، أو تشويه عند ذروة الارتفاع (Clicks/Clipping)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="compression_artifacts" data-readable="Compression issues or underwater artifacts"> تشوهات ناتجة عن ضغط الملف أو صوت كأنه تحت الماء (Compression)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="room_echo" data-readable="Room echo or ambient reverb"> صدى صوت أو تردد ناتج عن صدى الغرفة الفارغة (Echo/Reverb)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="volume_drops" data-readable="Abrupt cuts or volume drops"> انقطاعات مفاجئة أو هبوط غير مبرر في مستوى الصوت</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d1" value="environmental_noise" data-readable="Subtle environmental noise"> ضوضاء بيئية خفيفة في الخلفية (خطوات، طيور، هواء)</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d1" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D2 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">2</span> دقة النطق</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d2" value="pronunciation_perfect" data-readable="Perfect pronunciation matching prompt text exactly"> نطق سليم ومطابق تماماً للنص المكتوب حرفياً</label>
<label class="checklist-item serious"><input type="checkbox" name="b-d2" value="added_word" data-readable="Added word(s) not present in text prompt"> 🔴 إضافة كلمة أو كلمات زائدة ليست في النص المكتوب</label>
<label class="checklist-item serious"><input type="checkbox" name="b-d2" value="deleted_word" data-readable="Deleted word(s) from text prompt"> 🔴 حذف كلمة أو كلمات من النص المطلوب</label>
<label class="checklist-item serious"><input type="checkbox" name="b-d2" value="substituted_word" data-readable="Substituted word(s) with different text"> 🔴 استبدال كلمة بكلمة أخرى مختلفة</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="vowel_error" data-readable="Vowel quality error"> خطأ في حركة حرف العلة أو تشكيل خاطئ (مثل فتحة بدل كسرة)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="stress_error" data-readable="Word stress or tone placement error"> خطأ في النبرة وموضع التشديد على الكلمة (Stress) يجعل نطقها غريباً</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="consonant_substitution" data-readable="Difficult consonant substitution"> نطق تقريبي لحرف ساكن صعب (مثل نطق الثاء كحرف السين)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="dropped_consonants" data-readable="Dropped or simplified final consonants/clusters"> حذف أو تسكين الحروف الأخيرة بشكل مفرط ومستمر</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="proper_noun_error" data-readable="Proper noun or loanword mispronounced"> نطق غير طبيعي لاسم علم أو كلمة دخيلة (مستعارة)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="unnatural_connected" data-readable="Unnatural connected speech"> غياب الوصل الطبيعي بين الكلمات (تقطيع ميكانيكي كأنها آلة)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d2" value="hesitation_stutter" data-readable="Hesitation, stutter, or swallowed sound"> تردد، تلعثم، إعادة نطق، أو ابتلاع للمقاطع اللفظية</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d2" placeholder="ملاحظات وتوقيتات...">
</div>

<!-- D3 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">3</span> الإيقاع والوتيرة (حسم ثنائي)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d3" value="pacing_natural" data-readable="Natural, organic rhythm and pause placement"> إيقاع ووتيرة طبيعية وعضوية ووقفات في أماكنها الصحيحة</label>
<label class="checklist-item positive"><input type="checkbox" name="b-d3" value="conversational_flow" data-readable="Smooth speech flow matching standard conversation"> تدفق طبيعي وسلس للكلام يحاكي المحادثة البشرية اليومية</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d3" value="long_pauses" data-readable="Unnatural long pause(s) mid-sentence"> وقفة أو وقفات طويلة غير مبررة في منتصف الجملة</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d3" value="rushed_delivery" data-readable="Rushed, crammed, or hurried delivery"> كلام سريع ومندفع بشكل مفرط كأنه محشور (Rushed)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d3" value="robotic_timing" data-readable="Robotic, metronomic timing"> توقيت آلي رتيب متساوي الأوزان الزمنية كدق الساعة (Metronomic)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d3" value="tempo_changes" data-readable="Sudden and unexplained tempo changes"> تغيير مفاجئ في وتيرة السرعة (تسارع مفرط يليه تباطؤ مفاجئ)</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d3" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D4 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">4</span> التنغيم والنبرة (حسم ثنائي)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d4" value="pitch_curves" data-readable="Human-like pitch curves and expressive contours"> منحنيات نبرة بشرية معبرة ومتنوعة الارتفاع والانخفاض</label>
<label class="checklist-item positive"><input type="checkbox" name="b-d4" value="appropriate_stress" data-readable="Appropriate stress and emphasis on key words"> تشديد صحيح ومعبر على الكلمات المحورية الهامة في الجملة</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d4" value="monotone_flat" data-readable="Flat, monotone delivery with no pitch variation"> أداء مسطح رتيب وممل دون أي تنوع أو تفاعل نغمي (Monotone)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d4" value="question_statement_swap" data-readable="Question delivered on a statement contour"> نطق سؤال بنبرة جملة خبرية عادية (لا يشعر المستمع بالاستفهام)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d4" value="rising_ending" data-readable="Rising statement ending"> ارتفاع غير طبيعي ومفاجئ للنبرة في نهاية جملة خبرية (كأنها سؤال)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d4" value="incorrect_list" data-readable="Incorrect list contour"> نبرة تعداد غير صحيحة (عدم خفض الصوت إيحاءً بالانتهاء عند الكلمة الأخيرة)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d4" value="syllable_timed" data-readable="Syllable-timed rhythm"> إعطاء وزن نغمي متساوٍ لكافة مقاطع الكلمات بشكل ميكانيكي آلي</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d4" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D5 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">5</span> تشابه الشخصية</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d5" value="timbre_resonance_match" data-readable="Timbre and voice resonance match reference closely"> خامة وجودة جرس الصوت ورنينه يطابقان المرجع الأصلي (Timbre)</label>
<label class="checklist-item positive"><input type="checkbox" name="b-d5" value="pitch_style_match" data-readable="Pitch range and overall style match closely"> حدة ودرجة الصوت الإجمالية والأسلوب يطابقان المرجع بوضوح</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d5" value="pitch_mismatch" data-readable="Pitch mismatch"> درجة الصوت مختلفة بوضوح عن المرجع (أكثر حدة أو غلظة بوضوح)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d5" value="energy_emotion_mismatch" data-readable="Energy or emotion mismatch"> اختلاف كبير في مستوى الطاقة والانفعال العاطفي مقارنة بالمرجع</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d5" value="different_person" data-readable="Sounds like a completely different person"> الصوت يبدو كأنه لشخص آخر تماماً عن المرجع</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d5" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D6 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#3b82f6">6</span> الأصالة (Nativeness)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="b-d6" value="native_fluency" data-readable="Perfect native fluency, grammar, and accent"> طلاقة تامة، صياغة سليمة، ولكنة أصيلة كمتحدث نشأ مع اللغة</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="learner_accent" data-readable="Learner-style foreign accent"> لكنة أجنبية خفيفة (كأنه شخص يتعلم اللغة حديثاً ويحاكي مخارجها)</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="vowel_consonant_drift" data-readable="Vowel and consonant drift"> انحراف بسيط ومستمر في مخارج بعض الحروف لتقترب من لغة أخرى</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="unnatural_word_stress" data-readable="Unnatural word stress or non-native phrasing"> تشديد غريب على الكلمات وتراكيب جمل غير مألوفة لدى الناطقين الأصليين</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="missing_reductions" data-readable="Missing casual speech reductions and linking"> ميزات الوصل الطبيعي والاختصارات الشائعة في الكلام غائبة</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="incorrect_stress_function" data-readable="Incorrect stress on function words"> نطق غريب أو تشديد غير مبرر لحروف الجر والروابط وأدوات التعريف</label>
<label class="checklist-item negative"><input type="checkbox" name="b-d6" value="inconsistent_accents" data-readable="Inconsistent regional accents mixed together"> خلط لكنات ولهجات إقليمية مختلفة في جملة واحدة بشكل غير طبيعي</label>
</div>
<input type="text" class="custom-note-input" id="note-b-d6" placeholder="ملاحظات وتوقيتات إضافية...">
</div>
</div>

<!-- Audio A Section (On the Left) -->
<div class="split-column a-side" id="col-a">
<div class="column-header a-header">المقطع (أ) — Audio A</div>

<!-- D1 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">1</span> جودة الصوت والتسجيل</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d1" value="signal_clean" data-readable="Clean signal with no audible noise"> إشارة نقية وخالية من الضوضاء الخلفية (الصوت نظيف تماماً من الوشوشة)</label>
<label class="checklist-item positive"><input type="checkbox" name="a-d1" value="studio_recording" data-readable="High studio-quality recording"> تسجيل احترافي بجودة استوديو عالية (مخارج واضحة كأنه سُجل في استوديو)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="hiss_hum" data-readable="Audible background hiss or electrical hum"> وشوشة مستمرة أو طنين كهربائي مسموع في الخلفية (Hiss/Hum)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="clicks_clipping" data-readable="Clicks, pops, or clipping distortion"> نقرات، صوت فرقعة، أو تشويه عند ذروة الارتفاع (Clicks/Clipping)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="compression_artifacts" data-readable="Compression issues or underwater artifacts"> تشوهات ناتجة عن ضغط الملف أو صوت كأنه تحت الماء (Compression)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="room_echo" data-readable="Room echo or ambient reverb"> صدى صوت أو تردد ناتج عن صدى الغرفة الفارغة (Echo/Reverb)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="volume_drops" data-readable="Abrupt cuts or volume drops"> انقطاعات مفاجئة أو هبوط غير مبرر في مستوى الصوت</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d1" value="environmental_noise" data-readable="Subtle environmental noise"> ضوضاء بيئية خفيفة في الخلفية (خطوات، طيور، هواء)</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d1" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D2 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">2</span> دقة النطق</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d2" value="pronunciation_perfect" data-readable="Perfect pronunciation matching prompt text exactly"> نطق سليم ومطابق تماماً للنص المكتوب حرفياً</label>
<label class="checklist-item serious"><input type="checkbox" name="a-d2" value="added_word" data-readable="Added word(s) not present in text prompt"> 🔴 إضافة كلمة أو كلمات زائدة ليست في النص المكتوب</label>
<label class="checklist-item serious"><input type="checkbox" name="a-d2" value="deleted_word" data-readable="Deleted word(s) from text prompt"> 🔴 حذف كلمة أو كلمات من النص المطلوب</label>
<label class="checklist-item serious"><input type="checkbox" name="a-d2" value="substituted_word" data-readable="Substituted word(s) with different text"> 🔴 استبدال كلمة بكلمة أخرى مختلفة</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="vowel_error" data-readable="Vowel quality error"> خطأ في حركة حرف العلة أو تشكيل خاطئ (مثل فتحة بدل كسرة)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="stress_error" data-readable="Word stress or tone placement error"> خطأ في النبرة وموضع التشديد على الكلمة (Stress) يجعل نطقها غريباً</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="consonant_substitution" data-readable="Difficult consonant substitution"> نطق تقريبي لحرف ساكن صعب (مثل نطق الثاء كحرف السين)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="dropped_consonants" data-readable="Dropped or simplified final consonants/clusters"> حذف أو تسكين الحروف الأخيرة بشكل مفرط ومستمر</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="proper_noun_error" data-readable="Proper noun or loanword mispronounced"> نطق غير طبيعي لاسم علم أو كلمة دخيلة (مستعارة)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="unnatural_connected" data-readable="Unnatural connected speech"> غياب الوصل الطبيعي بين الكلمات (تقطيع ميكانيكي كأنها آلة)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d2" value="hesitation_stutter" data-readable="Hesitation, stutter, or swallowed sound"> تردد، تلعثم، إعادة نطق، أو ابتلاع للمقاطع اللفظية</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d2" placeholder="ملاحظات وتوقيتات (مثال: 'الجريف' at 0:07)...">
</div>

<!-- D3 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">3</span> الإيقاع والوتيرة (حسم ثنائي)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d3" value="pacing_natural" data-readable="Natural, organic rhythm and pause placement"> إيقاع ووتيرة طبيعية وعضوية ووقفات في أماكنها الصحيحة</label>
<label class="checklist-item positive"><input type="checkbox" name="a-d3" value="conversational_flow" data-readable="Smooth speech flow matching standard conversation"> تدفق طبيعي وسلس للكلام يحاكي المحادثة البشرية اليومية</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d3" value="long_pauses" data-readable="Unnatural long pause(s) mid-sentence"> وقفة أو وقفات طويلة غير مبررة في منتصف الجملة</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d3" value="rushed_delivery" data-readable="Rushed, crammed, or hurried delivery"> كلام سريع ومندفع بشكل مفرط كأنه محشور (Rushed)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d3" value="robotic_timing" data-readable="Robotic, metronomic timing"> توقيت آلي رتيب متساوي الأوزان الزمنية كدق الساعة (Metronomic)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d3" value="tempo_changes" data-readable="Sudden and unexplained tempo changes"> تغيير مفاجئ في وتيرة السرعة (تسارع مفرط يليه تباطؤ مفاجئ)</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d3" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D4 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">4</span> التنغيم والنبرة (حسم ثنائي)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d4" value="pitch_curves" data-readable="Human-like pitch curves and expressive contours"> منحنيات نبرة بشرية معبرة ومتنوعة الارتفاع والانخفاض</label>
<label class="checklist-item positive"><input type="checkbox" name="a-d4" value="appropriate_stress" data-readable="Appropriate stress and emphasis on key words"> تشديد صحيح ومعبر على الكلمات المحورية الهامة في الجملة</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d4" value="monotone_flat" data-readable="Flat, monotone delivery with no pitch variation"> أداء مسطح رتيب وممل دون أي تنوع أو تفاعل نغمي (Monotone)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d4" value="question_statement_swap" data-readable="Question delivered on a statement contour"> نطق سؤال بنبرة جملة خبرية عادية (لا يشعر المستمع بالاستفهام)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d4" value="rising_ending" data-readable="Rising statement ending"> ارتفاع غير طبيعي ومفاجئ للنبرة في نهاية جملة خبرية (كأنها سؤال)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d4" value="incorrect_list" data-readable="Incorrect list contour"> نبرة تعداد غير صحيحة (عدم خفض الصوت إيحاءً بالانتهاء عند الكلمة الأخيرة)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d4" value="syllable_timed" data-readable="Syllable-timed rhythm"> إعطاء وزن نغمي متساوٍ لكافة مقاطع الكلمات بشكل ميكانيكي آلي</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d4" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D5 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">5</span> تشابه الشخصية</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d5" value="timbre_resonance_match" data-readable="Timbre and voice resonance match reference closely"> خامة وجودة جرس الصوت ورنينه يطابقان المرجع الأصلي (Timbre)</label>
<label class="checklist-item positive"><input type="checkbox" name="a-d5" value="pitch_style_match" data-readable="Pitch range and overall style match closely"> حدة ودرجة الصوت الإجمالية والأسلوب يطابقان المرجع بوضوح</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d5" value="pitch_mismatch" data-readable="Pitch mismatch"> درجة الصوت مختلفة بوضوح عن المرجع (أكثر حدة أو غلظة بوضوح)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d5" value="energy_emotion_mismatch" data-readable="Energy or emotion mismatch"> اختلاف كبير في مستوى الطاقة والانفعال العاطفي مقارنة بالمرجع</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d5" value="different_person" data-readable="Sounds like a completely different person"> الصوت يبدو كأنه لشخص آخر تماماً عن المرجع</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d5" placeholder="ملاحظات وتوقيتات إضافية...">
</div>

<!-- D6 -->
<div class="dim-block">
<div class="dim-title"><span style="color:#ef4444">6</span> الأصالة (Nativeness)</div>
<div class="checklist">
<label class="checklist-item positive"><input type="checkbox" name="a-d6" value="native_fluency" data-readable="Perfect native fluency, grammar, and accent"> طلاقة تامة، صياغة سليمة، ولكنة أصيلة كمتحدث نشأ مع اللغة</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="learner_accent" data-readable="Learner-style foreign accent"> لكنة أجنبية خفيفة (كأنه شخص يتعلم اللغة حديثاً ويحاكي مخارجها)</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="vowel_consonant_drift" data-readable="Vowel and consonant drift"> انحراف بسيط ومستمر في مخارج بعض الحروف لتقترب من لغة أخرى</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="unnatural_word_stress" data-readable="Unnatural word stress or non-native phrasing"> تشديد غريب على الكلمات وتراكيب جمل غير مألوفة لدى الناطقين الأصليين</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="missing_reductions" data-readable="Missing casual speech reductions and linking"> ميزات الوصل الطبيعي والاختصارات الشائعة في الكلام غائبة</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="incorrect_stress_function" data-readable="Incorrect stress on function words"> نطق غريب أو تشديد غير مبرر لحروف الجر والروابط وأدوات التعريف</label>
<label class="checklist-item negative"><input type="checkbox" name="a-d6" value="inconsistent_accents" data-readable="Inconsistent regional accents mixed together"> خلط لكنات ولهجات إقليمية مختلفة في جملة واحدة بشكل غير طبيعي</label>
</div>
<input type="text" class="custom-note-input" id="note-a-d6" placeholder="ملاحظات وتوقيتات إضافية...">
</div>
</div>
</div>

<button class="btn-analyze" id="analyze-btn" onclick="startAnalysis()">تحليل وتوليد التقييم</button>

<div class="loading" id="loading-section">
<div class="spinner"></div>
<p style="font-size:1.1em;color:#00f0ff">جاري المعالجة الحتمية واستدعاء الخوارزميات وصياغة التبريرات...</p>
</div>

<div class="error-box" id="error-box"><strong>خطأ:</strong> <span id="error-text"></span></div>
<div class="validation-box" id="validation-box">
<strong>ملاحظات مراجعة القيود اللغوية والكمية:</strong>
<ul id="validation-list" style="margin-top:8px;padding-right:20px"></ul>
</div>

<div class="results" id="results-section">
<div class="card">
<div class="card-title">مخرجات حكم محرك القواعد ومستويات التفضيل</div>
<div id="dimensions-container"></div>
</div>

<div class="card">
<div class="card-title">📊 التحليل الفني العربي الشامل للتقرير</div>
<div class="arabic-analysis">
<pre id="arabic-analysis-text"></pre>
<button class="copy-btn" onclick="copyText('arabic-analysis-text',this)">نسخ التحليل الفني</button>
</div>
</div>

<div class="card">
<div class="card-title">صياغة التبريرات المستقلة (Rationales) <span class="human-like-badge" style="background:rgba(0,240,255,0.15);color:#00f0ff">خالية من المقارنة</span></div>
<div class="rationale-box">
<strong style="color:#ef4444">Rationale A (Audio A Description):</strong>
<p id="rationale-a" style="margin-top:8px;white-space:pre-wrap;direction:ltr;text-align:left"></p>
<div class="word-count" id="wc-a" style="font-size:0.8em;color:#8c9fc2;margin-top:6px"></div>
<button class="copy-btn" onclick="copyText('rationale-a',this)">نسخ</button>
</div>
<div class="rationale-box" style="margin-top:15px">
<strong style="color:#3b82f6">Rationale B (Audio B Description):</strong>
<p id="rationale-b" style="margin-top:8px;white-space:pre-wrap;direction:ltr;text-align:left"></p>
<div class="word-count" id="wc-b" style="font-size:0.8em;color:#8c9fc2;margin-top:6px"></div>
<button class="copy-btn" onclick="copyText('rationale-b',this)">نسخ</button>
</div>
</div>

<div class="overall-section">
<div style="font-size:1.1em;color:#8c9fc2">التفضيل العام الموصى به</div>
<div class="overall-winner" id="overall-winner"></div>
<div class="justification-box">
<strong>Justification:</strong>
<p id="justification-text" style="margin-top:8px;white-space:pre-wrap;direction:ltr;text-align:left"></p>
<div class="word-count" id="wc-j" style="font-size:0.8em;color:#8c9fc2;margin-top:6px"></div>
<button class="copy-btn" onclick="copyText('justification-text',this)">نسخ</button>
</div>
</div>

<div class="review-section" id="review-section">
<div style="font-size:1.15em;font-weight:700;color:#ff9800;margin-bottom:10px">✏️ تعديل ومراجعة حكم البوت لتطوير نظام التعلم الذاتي</div>
<div id="review-dimensions"></div>
<div class="form-group" style="margin-top:12px">
<label>ملاحظات التعديل لتعديل أوزان المعالجة البرمجية تلقائياً:</label>
<textarea id="review-notes" placeholder="مثال: نطق المقطع ب ممتاز ولم يضف أي كلمة زائدة بعكس الحكم الحالي..."></textarea>
</div>
<button class="btn-review" onclick="submitReview()">حفظ التعديل وتدريب الخوارزمية</button>
<div class="learning-stats" id="learning-stats" style="margin-top:12px;color:#ff9800;font-size:0.9em;display:none"></div>
</div>

<div class="card">
<div class="card-title">الملخص الموحد المكتمل للنسخ الفوري</div>
<div class="rationale-box" id="quick-summary" style="font-family:monospace;font-size:0.9em;line-height:2;white-space:pre-wrap;direction:ltr;text-align:left"></div>
<button class="copy-btn" onclick="copyText('quick-summary',this)">نسخ الملخص بالكامل</button>
<button class="btn-edit" onclick="toggleReview()">فتح لوحة التعديل والتعلم الذاتي</button>
</div>
</div>

<div class="card" id="history-card">
<div class="card-title">سجل التقييمات السابقة</div>
<div id="history-list"></div>
</div>
</div>

<script>
var sessionStart = Date.now();
var currentEvaluationId = '';
var currentDimensions = {};

function updateTimer(){
var e=Date.now()-sessionStart;
var h=Math.floor(e/3600000);
var m=Math.floor((e%3600000)/60000);
var s=Math.floor((e%60000)/1000);
document.getElementById('session-timer').textContent=h.toString().padStart(2,'0')+':'+m.toString().padStart(2,'0')+':'+s.toString().padStart(2,'0');
}
setInterval(updateTimer,1000);updateTimer();

var taskCount = 1;
function newTask(){
taskCount++;
document.getElementById('task-counter').textContent='المهمة: '+taskCount;
['text-prompt','ref-voice','note-a-d1','note-a-d2','note-a-d3','note-a-d4','note-a-d5','note-a-d6',
 'note-b-d1','note-b-d2','note-b-d3','note-b-d4','note-b-d5','note-b-d6','review-notes'].forEach(function(id){
  var el = document.getElementById(id);
  if(el) el.value = '';
});
document.querySelectorAll('input[type="checkbox"]').forEach(function(cb){ cb.checked = false; });
document.getElementById('results-section').classList.remove('active');
document.getElementById('error-box').classList.remove('active');
document.getElementById('validation-box').classList.remove('active');
document.getElementById('review-section').classList.remove('active');
window.scrollTo({top:0,behavior:'smooth'});
}

function compileObservations(letter, dimNum, mode){
var cbs = document.querySelectorAll('input[name="'+letter+'-d'+dimNum+'"]:checked');
var list = [];
cbs.forEach(function(cb){
  if(mode === 'tokens') {
    list.push(cb.value);
  } else {
    list.push(cb.getAttribute('data-readable'));
  }
});
var custom = document.getElementById('note-'+letter+'-d'+dimNum).value.trim();
var baseText = list.join(", ");
if(custom){
  if(baseText) return baseText + ". Specific details: " + custom;
  return custom;
}
return baseText;
}

function countWords(t){if(!t)return 0;return t.trim().split(/\s+/).filter(function(w){return w.length>0}).length}

function startAnalysis(){
var prompt = document.getElementById('text-prompt').value.trim();
var refVoice = document.getElementById('ref-voice').value.trim();
if(!prompt || !refVoice){ alert('يرجى إدخال النص المرجعي ووصف المتحدث'); return; }

var dimsA = {
  d1: compileObservations('a', 1, 'tokens'),
  d1_readable: compileObservations('a', 1, 'readable'),
  d2: compileObservations('a', 2, 'tokens'),
  d2_readable: compileObservations('a', 2, 'readable'),
  d3: compileObservations('a', 3, 'tokens'),
  d3_readable: compileObservations('a', 3, 'readable'),
  d4: compileObservations('a', 4, 'tokens'),
  d4_readable: compileObservations('a', 4, 'readable'),
  d5: compileObservations('a', 5, 'tokens'),
  d5_readable: compileObservations('a', 5, 'readable'),
  d6: compileObservations('a', 6, 'tokens'),
  d6_readable: compileObservations('a', 6, 'readable')
};
var dimsB = {
  d1: compileObservations('b', 1, 'tokens'),
  d1_readable: compileObservations('b', 1, 'readable'),
  d2: compileObservations('b', 2, 'tokens'),
  d2_readable: compileObservations('b', 2, 'readable'),
  d3: compileObservations('b', 3, 'tokens'),
  d3_readable: compileObservations('b', 3, 'readable'),
  d4: compileObservations('b', 4, 'tokens'),
  d4_readable: compileObservations('b', 4, 'readable'),
  d5: compileObservations('b', 5, 'tokens'),
  d5_readable: compileObservations('b', 5, 'readable'),
  d6: compileObservations('b', 6, 'tokens'),
  d6_readable: compileObservations('b', 6, 'readable')
};

var btn = document.getElementById('analyze-btn');
btn.disabled = true;
document.getElementById('loading-section').classList.add('active');
document.getElementById('results-section').classList.remove('active');
document.getElementById('error-box').classList.remove('active');
document.getElementById('validation-box').classList.remove('active');

fetch('/analyze', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({text_prompt:prompt, ref_voice:refVoice, dimensions_a:dimsA, dimensions_b:dimsB})
})
.then(function(r){
  if(!r.ok) return r.json().then(function(e){throw new Error(e.error||'Server Error')});
  return r.json();
})
.then(function(data){
  document.getElementById('loading-section').classList.remove('active');
  btn.disabled = false;
  if(data.error){
    document.getElementById('error-text').textContent = data.error;
    document.getElementById('error-box').classList.add('active');
    return;
  }
  if(data.validation_issues && data.validation_issues.length > 0){
    var list = document.getElementById('validation-list');
    list.innerHTML = '';
    data.validation_issues.forEach(function(issue){ list.innerHTML += '<li>'+issue+'</li>'; });
    document.getElementById('validation-box').classList.add('active');
  }
  displayResults(data);
  loadHistory();
})
.catch(function(err){
  document.getElementById('loading-section').classList.remove('active');
  btn.disabled = false;
  document.getElementById('error-text').textContent = err.message;
  document.getElementById('error-box').classList.add('active');
});
}

function displayResults(data){
currentEvaluationId = data.evaluation_id || '';
currentDimensions = data.dimensions || {};

var dims = data.dimensions || {};
var sources = data.scoring_sources || {};
var container = document.getElementById('dimensions-container');
var html = '';
var dimMap = {
  'audio_and_recording_quality': '1. Audio & Recording Quality',
  'pronunciation_faithfulness': '2. Pronunciation Faithfulness',
  'pacing': '3. Pacing',
  'intonation': '4. Intonation',
  'persona_likeness': '5. Persona Likeness',
  'nativeness': '6. Nativeness'
};

for(var key in dimMap){
  var val = dims[key] || '-';
  var src = sources[key] || 'gemini';
  var css = '';
  if(val.indexOf('A Better') !== -1) css = 'value-a';
  else if(val.indexOf('B Better') !== -1) css = 'value-b';
  else if(val.indexOf('Both Good') !== -1) css = 'value-both-good';
  else if(val.indexOf('Both Bad') !== -1) css = 'value-both-bad';
  
  var srcText = src === 'python' ? 'محرك القواعد (حتمي)' : 'تحليل ذكي';
  html += '<div class="dimension-card"><div class="dimension-name">'+dimMap[key]+'</div><div class="dimension-value '+css+'">'+val+'</div><div style="font-size:0.7em;color:#8c9fc2;margin-top:4px">آلية اتخاذ القرار: '+srcText+'</div></div>';
}
container.innerHTML = html;

document.getElementById('rationale-a').textContent = data.rationale_a || '';
document.getElementById('rationale-b').textContent = data.rationale_b || '';
document.getElementById('overall-winner').textContent = data.overall || '';
document.getElementById('justification-text').textContent = data.justification || '';
document.getElementById('quick-summary').textContent = data.quick_summary || '';
document.getElementById('arabic-analysis-text').textContent = data.arabic_analysis || '';

updateWordCount(data.rationale_a || '', 'wc-a', 10, 100);
updateWordCount(data.rationale_b || '', 'wc-b', 10, 100);
updateWordCount(data.justification || '', 'wc-j', 10, 50);

var dimOptions = {
  'audio_and_recording_quality': ['A Better', 'B Better', 'Both Bad', 'Both Good'],
  'pronunciation_faithfulness': ['A Better', 'B Better', 'Both Bad', 'Both Good'],
  'pacing': ['A Better', 'B Better'],
  'intonation': ['A Better', 'B Better'],
  'persona_likeness': ['A Better', 'B Better', 'Both Bad', 'Both Good'],
  'nativeness': ['A Better', 'B Better', 'Both Bad', 'Both Good']
};
var dimNamesAr = {
  'audio_and_recording_quality': 'جودة الصوت',
  'pronunciation_faithfulness': 'دقة النطق',
  'pacing': 'الإيقاع',
  'intonation': 'التنغيم',
  'persona_likeness': 'تشابه الشخصية',
  'nativeness': 'الأصالة'
};

var reviewDiv = document.getElementById('review-dimensions');
reviewDiv.innerHTML = '';
for(var dkey in dimMap){
  var currentVal = dims[dkey] || '';
  var opts = dimOptions[dkey] || [];
  var sel = '<select id="review-'+dkey+'">';
  opts.forEach(function(o){ sel += '<option value="'+o+'"'+(o===currentVal?' selected':'')+'>'+o+'</option>'; });
  sel += '</select>';
  reviewDiv.innerHTML += '<div class="review-dim"><label>'+dimNamesAr[dkey]+'</label>'+sel+'</div>';
}

document.getElementById('results-section').classList.add('active');
}

function toggleReview(){
var r = document.getElementById('review-section');
r.classList.toggle('active');
if(r.classList.contains('active')) r.scrollIntoView({behavior:'smooth'});
}

function submitReview(){
if(!currentEvaluationId){alert('لا يوجد تقييم حالي للمراجعة');return}
var corrected = {};
var keys = ['audio_and_recording_quality','pronunciation_faithfulness','pacing','intonation','persona_likeness','nativeness'];
keys.forEach(function(k){
  var el = document.getElementById('review-'+k);
  if(el) corrected[k] = el.value;
});
var notes = document.getElementById('review-notes').value.trim();

fetch('/review', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({evaluation_id: currentEvaluationId, corrected_dimensions: corrected, user_notes: notes})
})
.then(function(r){return r.json()})
.then(function(data){
  if(data.success){
    alert('تم حفظ التصحيحات وتدريب النظام الذكي بنجاح');
    var s = document.getElementById('learning-stats');
    s.style.display = 'block';
    s.innerHTML = '<strong>إحصائيات التعلم الحالية:</strong><br>الأنماط المكتشفة: '+data.learning_stats.total_patterns+'<br>القواعد التلقائية: '+data.learning_stats.auto_rules+'<br>المراجعات المسجلة: '+data.learning_stats.total_corrections;
  } else {
    alert('خطأ: '+data.error);
  }
});
}

function updateWordCount(text,id,min,max){
var c=countWords(text);
var el=document.getElementById(id);
el.textContent=c+' كلمة (مطلوب '+min+'-'+max+')';
el.className='word-count '+(c>=min&&c<=max?'valid':'invalid');
}

function copyText(id,btn){
var t=document.getElementById(id).textContent;
navigator.clipboard.writeText(t).then(function(){
  btn.textContent='تم النسخ';
  btn.classList.add('copied');
  setTimeout(function(){btn.textContent='نسخ'; btn.classList.remove('copied');},2000);
});
}

function loadHistory(){
fetch('/history').then(function(r){return r.json()}).then(function(d){
  var list=document.getElementById('history-list');
  if(!d.history || d.history.length === 0){
    list.innerHTML = '<p style="color:#8c9fc2">سجل التقييمات فارغ حالياً</p>';
    return;
  }
  var html = '';
  var items = d.history.slice(-10).reverse();
  for(var i=0; i<items.length; i++){
    var item = items[i];
    var idx = d.history.length - 1 - i;
    var reviewBadge = item.has_review ? ' <span style="color:#ff9800;font-size:0.8em">(✓ مراجع)</span>' : '';
    html += '<div class="history-item" onclick="loadHistoryItem('+idx+')"><span style="color:#8c9fc2">'+item.time+'</span> — <strong style="color:#00f0ff">'+item.overall+'</strong>'+reviewBadge+' — <span>'+item.prompt.substring(0,60)+'...</span></div>';
  }
  list.innerHTML = html;
});
}

function loadHistoryItem(idx){
fetch('/history_item/'+idx).then(function(r){return r.json()}).then(function(d){
  if(d.item){ displayResults(d.item); window.scrollTo({top:0,behavior:'smooth'}); }
});
}

loadHistory();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("\n" + "="*70)
    print("  TTS Evaluation Bot (Token-Checklist Separated v6.3.1)")
    print("  Checklist-driven input with strict word count controls")
    print("="*70)
    print(f"[+] Static Rules loaded: {len(RULES_TEXT)} chars")
    print(f"[+] Local history entries: {len(EVALUATION_HISTORY)}")
    print(f"[+] Learning patterns: {len(LEARNING_DB.get('patterns', []))}")
    print(f"[+] API keys loaded: {len(API_KEYS)}")
    print("\n  Open: http://localhost:8080")
    print("="*70 + "\n")
    app.run(host="127.0.0.1", port=8080, debug=False, use_reloader=False)