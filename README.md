# 🛡️ ScamShield — UPI, SMS & Phishing Triage

A mobile-friendly, production-ready SMS, WhatsApp, and pre-click phishing triage tool tailored for Indian users (fake KYC expiry, electricity disconnection threats, UPI PIN/QR refund traps, Telegram task scams, Hinglish lures, and prompt-injection attempts).

Built for the **Nexora AI Lab Technical Screening Challenge (Problem B4)**.

---

## Problem Statement

Indian mobile users receive high volumes of genuine transactional SMS/OTP alerts alongside rapidly evolving scams (fake SBI/HDFC KYC blocks, MSEDCL/BESCOM disconnection threats, PhonePe/GPay cashback PIN traps, Hinglish lures, and obfuscated look-alike URLs). Naive spam detectors either:
1. Overfit to duplicated public SMS datasets (**Trap A: Duplicate Leakage**), or
2. Rely on unsafe post-click webpage scraping (**Trap B: Post-Click Risk**), or
3. Trigger excessive false positives on genuine bank/OTP alerts containing words like `OTP`, `UPI`, `KYC`, or `blocked`.

---

## Approach & Architecture

- **Pre-Click URL & Obfuscation Features (`scamshield_core.py`)**: Extracts **17 strictly pre-click lexical features** (zero HTTP requests or HTML scraping): URL length, `@` redirect symbol, direct IPv4 host, hostname digit ratio, hyphen count, subdomain depth, suspicious TLD (`.xyz`, `.top`, `.tk`, etc.), URL shortener / redirect abuse host (`bit.ly`, `t.me`, etc.), Unicode/Punycode look-alikes, local Tranco Top-50k + official Indian bank/gov domain match, `http://` flag, URL path scam keywords, Cyrillic homoglyph count, odd letter-spacing (`K Y C`), zero-width characters, and prompt-injection patterns.
- **Baselines vs. Main Model (`scripts/train_eval.py`)**:
  - **Baseline 1**: Deterministic Keyword / Regex + Pre-Click URL rule scorer
  - **Baseline 2**: Word-level TF-IDF + Multinomial Naive Bayes
  - **Main Model**: Adversarial-normalized Word (1–2) + Character (`char_wb` 3–5) TF-IDF + Pre-Click URL/Obfuscation Features + Sigmoid-Calibrated Logistic Regression
- **Gemini Explanation Layer with Graceful Fallback (`google-genai`)**:
  - Wraps user text in `<UNTRUSTED_MESSAGE>` tags so prompt-injection commands inside SMS text are rejected and flagged as `Prompt_Injection_Attempt`.
  - Automatically falls back to deterministic rule-based explanations if `GEMINI_API_KEY` is missing or rate-limited.

---

## How to Run in 3 Commands

```bash
pip install -r requirements.txt
python scripts/download_data.py && python scripts/train_eval.py
streamlit run app.py
```

*(Optional: set `GEMINI_API_KEY` in `.env` or `.streamlit/secrets.toml` to enable live Gemini explanations; the app works completely offline/without a key via its rule-based fallback.)*

---

## Honest Evaluation Results

All metric numbers are generated dynamically into `reports/metrics.json` and rendered inside the **Evaluation & Trap** tab of `app.py` (no fabricated numbers are hardcoded here).

| Experiment / Split | Baseline 1 (Keyword/Regex) | Baseline 2 (TF-IDF + NB) | Main Model (TF-IDF + Pre-Click + Cal. LR) |
| --- | --- | --- | --- |
| **Trap A: Naive SMS Split (Leaky) — PR-AUC** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |
| **Trap A: Deduplicated SMS Split (Honest) — PR-AUC** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |
| **Deduplicated SMS — FPR @ 95% Recall** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |
| **Trap B: Pre-Click URL Test — PR-AUC** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |
| **India Synthetic Shift (`india_synthetic_test.csv`) — PR-AUC** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |
| **Genuine Bank/OTP Alerts — False-Positive Rate @ 0.50** | `[Run train_eval.py]` | `[Run train_eval.py]` | `[Run train_eval.py]` |

> After running `python scripts/train_eval.py`, inspect `reports/metrics.json` and `reports/plots/` (`leakage_comparison.png`, `pr_curves.png`, `india_adversarial_breakdown.png`) or view them live in Tab 2 of `streamlit run app.py`.

---

## What Failed (Honest Observations)

1. **Distribution Shift from 2012 UCI SMS to Modern Indian Alerts**: UCI SMS Spam Collection is largely older UK/Singapore spam (`free`, `txt`, `ringtone`), whereas modern Indian scams use banking/utility vocabulary (`KYC`, `PAN`, `electricity meter`, `UPI PIN`, `Telegram`) that overlaps heavily with genuine bank alerts. Pure word-level Naive Bayes (`Baseline 2`) struggles on unseen Hinglish scams and risks flagging genuine OTP/debit alerts.
2. **URL Shortener Ambiguity**: Because `bit.ly` and `tinyurl.com` appear in Tranco Top-50k, naive Tranco allowlisting would falsely trust shortened phishing links. Explicitly excluding shorteners and messaging redirects (`t.me`, `wa.me`, `sites.google.com`) from the Tranco trust bonus was required, though legitimate marketing SMS using `bit.ly` can still raise false-positive scores.
3. **Pure Social Engineering Without Links or Keywords**: Scams with no URL, no urgency deadline, and no PIN/OTP request (e.g., polite "wrongly transferred money" follow-ups) remain hard to separate from genuine chat messages using text triage alone.
4. **Indic Scripts & Voice/QR Scams**: Messages written in Devanagari/regional scripts or sent as QR images/voice notes are outside text-only pre-click scope.

---

## Deployment & Host Sleep Note (Streamlit Community Cloud)

- **Free Tier & Cold Start**: Designed for Streamlit Community Cloud with zero login required and a compact `<5 MB` compressed `joblib` model + `data/tranco_top50k.txt` so it loads in under 15 seconds on mobile.
- **Host Sleep Note**: Free Streamlit Community Cloud apps go to sleep after periods of inactivity; the first visitor after sleep may see a brief "Waking up app..." screen (~10–20s) before the Scanner becomes interactive.

---

## AI-Use Disclosure

- **Runtime Explanations**: Uses the `google-genai` Python SDK (`GEMINI_API_KEY` from environment or Streamlit Secrets) strictly for generating 2-sentence user-friendly explanations and highlighting phrases inside `<UNTRUSTED_MESSAGE>` boundaries, with a full deterministic rule-based fallback when no key is present or rate limits occur.
- **Development**: Google AI Studio assisted with code scaffolding, synthetic India test-case drafting (zero real PII), and mobile UI styling. All ML training, deduplication, pre-click feature extraction, and evaluation metrics are computed deterministically via `scikit-learn`, `pandas`, `numpy`, and `matplotlib`.
