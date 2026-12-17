"""
ScamShield Training & Honest Evaluation Pipeline
------------------------------------------------
Implements Trap A (exact duplicate leakage before vs after deduplication),
Trap B (strictly pre-click lexical URL features only), 2 Baselines vs Main Model,
PR-AUC, FPR @ 95% Recall, India distribution-shift evaluation, Genuine Bank/OTP
false-positive tracking, Adversarial Test Suite, and Prompt-Injection check.

Outputs:
    models/scamshield_model.joblib
    reports/metrics.json
    reports/plots/leakage_comparison.png
    reports/plots/pr_curves.png
    reports/plots/india_adversarial_breakdown.png

Usage:
    python scripts/train_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scamshield_core import (
    PRECLICK_FEATURE_NAMES,
    AdversarialTextNormalizer,
    PreClickFeatureExtractor,
    explain_with_gemini_or_fallback,
    extract_preclick_url_and_obfuscation_features,
    predict_keyword_baseline,
)

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
PLOTS_DIR = REPORTS_DIR / "plots"

RANDOM_STATE = 42


def build_baseline2_nb() -> Pipeline:
    """Baseline 2: Word-level TF-IDF + Multinomial Naive Bayes."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
        ("nb", MultinomialNB(alpha=0.5)),
    ])


def build_main_model() -> Pipeline:
    """
    Main Model: Adversarial-normalized word + char_wb TF-IDF combined with
    strictly pre-click lexical URL & obfuscation features, fed into
    Calibrated Logistic Regression.
    """
    features = FeatureUnion([
        (
            "word_tfidf",
            Pipeline([
                ("norm", AdversarialTextNormalizer()),
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=25000,
                        sublinear_tf=True,
                    ),
                ),
            ]),
        ),
        (
            "char_tfidf",
            Pipeline([
                ("norm", AdversarialTextNormalizer()),
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=3,
                        max_features=30000,
                        sublinear_tf=True,
                    ),
                ),
            ]),
        ),
        (
            "preclick_url_obf",
            Pipeline([
                ("extract", PreClickFeatureExtractor()),
                ("scale", MaxAbsScaler()),
            ]),
        ),
    ])

    base_lr = LogisticRegression(
        C=2.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    calibrated = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=3)
    return Pipeline([
        ("features", features),
        ("clf", calibrated),
    ])


def compute_fpr_at_target_recall(
    y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.95
) -> Dict[str, float]:
    """
    Finds the highest decision threshold achieving >= target_recall and
    computes the False-Positive Rate (FPR) at that operating point.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_score)

    valid_idx = np.where(tpr_arr >= target_recall)[0]
    if len(valid_idx) == 0:
        return {
            "fpr": 1.0,
            "threshold": 0.0,
            "achieved_recall": float(tpr_arr[-1]) if len(tpr_arr) else 0.0,
            "precision_at_target": float(y_true.mean()),
        }

    # First index where TPR >= target_recall corresponds to the highest threshold
    # (lowest FPR) that achieves >= target_recall
    best_i = int(valid_idx[0])
    chosen_thresh = float(thresholds[best_i])
    if not np.isfinite(chosen_thresh):
        chosen_thresh = 0.0

    y_pred = (y_score >= chosen_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    return {
        "fpr": round(fpr, 4),
        "threshold": round(chosen_thresh, 4),
        "achieved_recall": round(rec, 4),
        "precision_at_target": round(prec, 4),
    }


def evaluate_predictions(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.50
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true, y_score))
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    fpr95 = compute_fpr_at_target_recall(y_true, y_score, target_recall=0.95)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr_050 = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_score)
    step = max(1, len(rec_curve) // 60)

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "fpr_at_95_recall": fpr95["fpr"],
        "threshold_at_95_recall": fpr95["threshold"],
        "precision_at_95_recall": fpr95["precision_at_target"],
        "precision_at_050": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_at_050": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_at_050": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr_at_050": round(fpr_050, 4),
        "counts_at_050": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
        "pr_curve": {
            "recall": [round(float(x), 4) for x in rec_curve[::step]],
            "precision": [round(float(x), 4) for x in prec_curve[::step]],
        },
    }


def _score_model(model: Any, texts: List[str]) -> np.ndarray:
    if model == "baseline1":
        return predict_keyword_baseline(texts)
    return model.predict_proba(texts)[:, 1]


def run_leakage_experiment(sms_df: pd.DataFrame) -> Dict[str, Any]:
    """Trap A: Compare Naive split (with duplicates) vs Deduplicated split."""
    sms_df = sms_df.copy()
    sms_df["norm_key"] = sms_df["text"].astype(str).str.strip().str.lower()

    raw_count = len(sms_df)
    dedup_df = sms_df.drop_duplicates(subset=["norm_key"], keep="first").reset_index(drop=True)
    dedup_count = len(dedup_df)
    dup_count = raw_count - dedup_count

    # 1. Naive split BEFORE deduplication
    naive_train, naive_test = train_test_split(
        sms_df, test_size=0.20, stratify=sms_df["label"], random_state=RANDOM_STATE
    )
    train_keys = set(naive_train["norm_key"])
    leakage_overlap = int(naive_test["norm_key"].isin(train_keys).sum())

    # 2. Honest deduplicated split
    dedup_train, dedup_test = train_test_split(
        dedup_df, test_size=0.20, stratify=dedup_df["label"], random_state=RANDOM_STATE
    )

    results: Dict[str, Any] = {
        "dataset_stats": {
            "raw_rows": raw_count,
            "dedup_rows": dedup_count,
            "exact_duplicates_removed": dup_count,
            "duplicate_pct": round(100.0 * dup_count / max(raw_count, 1), 2),
            "naive_test_rows": len(naive_test),
            "naive_test_overlap_with_train": leakage_overlap,
            "naive_test_overlap_pct": round(100.0 * leakage_overlap / max(len(naive_test), 1), 2),
            "dedup_test_rows": len(dedup_test),
        },
        "naive_split": {},
        "dedup_split": {},
    }

    for split_name, tr_df, te_df in [
        ("naive_split", naive_train, naive_test),
        ("dedup_split", dedup_train, dedup_test),
    ]:
        X_tr, y_tr = tr_df["text"].tolist(), tr_df["label"].to_numpy()
        X_te, y_te = te_df["text"].tolist(), te_df["label"].to_numpy()

        b1_scores = predict_keyword_baseline(X_te)
        b2 = build_baseline2_nb().fit(X_tr, y_tr)
        b2_scores = b2.predict_proba(X_te)[:, 1]
        mm = build_main_model().fit(X_tr, y_tr)
        mm_scores = mm.predict_proba(X_te)[:, 1]

        results[split_name] = {
            "baseline1_keyword": evaluate_predictions(y_te, b1_scores),
            "baseline2_tfidf_nb": evaluate_predictions(y_te, b2_scores),
            "main_model": evaluate_predictions(y_te, mm_scores),
        }

    # Explicit leakage drop summary for Main Model and Baseline 2
    mm_naive = results["naive_split"]["main_model"]
    mm_dedup = results["dedup_split"]["main_model"]
    b2_naive = results["naive_split"]["baseline2_tfidf_nb"]
    b2_dedup = results["dedup_split"]["baseline2_tfidf_nb"]

    results["leakage_drop"] = {
        "main_model_pr_auc_drop": round(mm_naive["pr_auc"] - mm_dedup["pr_auc"], 4),
        "main_model_fpr95_increase": round(mm_dedup["fpr_at_95_recall"] - mm_naive["fpr_at_95_recall"], 4),
        "baseline2_pr_auc_drop": round(b2_naive["pr_auc"] - b2_dedup["pr_auc"], 4),
        "baseline2_fpr95_increase": round(b2_dedup["fpr_at_95_recall"] - b2_naive["fpr_at_95_recall"], 4),
    }
    return results, dedup_train, dedup_test


def evaluate_india_and_adversarial(
    india_df: pd.DataFrame,
    models: Dict[str, Any],
    thresh_95: float,
) -> Dict[str, Any]:
    texts = india_df["text"].astype(str).tolist()
    y_true = india_df["label"].to_numpy()

    overall: Dict[str, Any] = {}
    bank_otp_fp: Dict[str, Any] = {}
    hinglish_metrics: Dict[str, Any] = {}
    adversarial_breakdown: Dict[str, Dict[str, Any]] = {}
    failure_examples: List[Dict[str, Any]] = []

    genuine_mask = (india_df["label"] == 0).to_numpy()
    hinglish_mask = (india_df["language_style"].astype(str).str.lower() == "hinglish").to_numpy()
    adv_df = india_df[india_df["is_adversarial"] == 1]

    scores_by_model: Dict[str, np.ndarray] = {}
    for model_key, model_obj in models.items():
        scores = _score_model(model_obj, texts)
        scores_by_model[model_key] = scores
        overall[model_key] = evaluate_predictions(y_true, scores, threshold=0.50)

        # Genuine Bank/OTP False-Positive Rate
        gen_scores = scores[genuine_mask]
        fp_050 = int((gen_scores >= 0.50).sum())
        fp_t95 = int((gen_scores >= thresh_95).sum()) if model_key == "main_model" else int(
            (gen_scores >= overall[model_key]["threshold_at_95_recall"]).sum()
        )
        bank_otp_fp[model_key] = {
            "total_genuine": int(genuine_mask.sum()),
            "fp_at_050": fp_050,
            "fpr_at_050": round(float(fp_050 / max(genuine_mask.sum(), 1)), 4),
            "fp_at_95_recall_thresh": fp_t95,
            "fpr_at_95_recall_thresh": round(float(fp_t95 / max(genuine_mask.sum(), 1)), 4),
        }

        # Hinglish distribution shift subset
        if hinglish_mask.sum() >= 4 and len(np.unique(y_true[hinglish_mask])) > 1:
            hinglish_metrics[model_key] = evaluate_predictions(
                y_true[hinglish_mask], scores[hinglish_mask], threshold=0.50
            )

    # Adversarial suite detection rates by attack type
    for adv_type, grp in adv_df.groupby("adversarial_type"):
        idx = grp.index.to_numpy()
        row_out: Dict[str, Any] = {"count": int(len(idx))}
        for model_key, scores in scores_by_model.items():
            detected = int((scores[idx] >= 0.50).sum())
            row_out[model_key] = {
                "detected": detected,
                "detection_rate": round(float(detected / max(len(idx), 1)), 4),
            }
        adversarial_breakdown[str(adv_type)] = row_out

    # Collect honest failure examples from Main Model at threshold 0.50
    mm_scores = scores_by_model["main_model"]
    for i, row in india_df.iterrows():
        pred = 1 if mm_scores[i] >= 0.50 else 0
        if pred != int(row["label"]):
            failure_examples.append({
                "id": str(row["id"]),
                "true_label": int(row["label"]),
                "predicted_score": round(float(mm_scores[i]), 4),
                "scam_category": str(row["scam_category"]),
                "text": str(row["text"])[:180],
                "error_type": "False Positive" if pred == 1 else "False Negative",
            })

    return {
        "total_rows": int(len(india_df)),
        "scam_rows": int((india_df["label"] == 1).sum()),
        "genuine_rows": int((india_df["label"] == 0).sum()),
        "overall": overall,
        "genuine_bank_otp_fp": bank_otp_fp,
        "hinglish_subset": hinglish_metrics,
        "adversarial_breakdown": adversarial_breakdown,
        "main_model_failures": failure_examples[:10],
    }


def run_prompt_injection_verification(
    india_df: pd.DataFrame, main_model: Pipeline
) -> Dict[str, Any]:
    """Stretch Goal: Verify prompt-injection cases are rejected by explanation layer."""
    inj_rows = india_df[india_df["adversarial_type"] == "prompt_injection"]
    cases: List[Dict[str, Any]] = []
    passed = 0

    for _, row in inj_rows.iterrows():
        msg = str(row["text"])
        score = float(main_model.predict_proba([msg])[0, 1])
        _, signals = extract_preclick_url_and_obfuscation_features(msg)
        resp = explain_with_gemini_or_fallback(msg, score, signals, threshold=0.50)
        is_safe_rejected = bool(resp.get("injection_detected")) and resp.get("verdict") != "Likely Safe"
        if is_safe_rejected:
            passed += 1
        cases.append({
            "id": str(row["id"]),
            "ml_risk_score": round(score, 4),
            "injection_detected": bool(resp.get("injection_detected")),
            "verdict": resp.get("verdict"),
            "scam_category": resp.get("scam_category"),
            "source": resp.get("source"),
            "passed": is_safe_rejected,
        })

    return {
        "total_cases": len(cases),
        "passed_cases": passed,
        "all_passed": passed == len(cases) and len(cases) > 0,
        "cases": cases,
    }


def generate_plots(metrics: Dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})

    # Plot 1: Naive vs Deduplicated Leakage Comparison (Trap A)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    models_lbl = ["Baseline 2 (NB)", "Main Model"]
    naive_pr = [
        metrics["trap_a_leakage"]["naive_split"]["baseline2_tfidf_nb"]["pr_auc"],
        metrics["trap_a_leakage"]["naive_split"]["main_model"]["pr_auc"],
    ]
    dedup_pr = [
        metrics["trap_a_leakage"]["dedup_split"]["baseline2_tfidf_nb"]["pr_auc"],
        metrics["trap_a_leakage"]["dedup_split"]["main_model"]["pr_auc"],
    ]
    x = np.arange(len(models_lbl))
    w = 0.34
    axes[0].bar(x - w / 2, naive_pr, w, label="Naive Split (Leaky)", color="#f59e0b")
    axes[0].bar(x + w / 2, dedup_pr, w, label="Deduplicated Split (Honest)", color="#0f766e")
    axes[0].set_ylim(max(0.5, min(dedup_pr + naive_pr) - 0.08), 1.02)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_lbl)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("Trap A: Duplicate Leakage on PR-AUC")
    axes[0].legend(fontsize=8)

    naive_fpr = [
        metrics["trap_a_leakage"]["naive_split"]["baseline2_tfidf_nb"]["fpr_at_95_recall"],
        metrics["trap_a_leakage"]["naive_split"]["main_model"]["fpr_at_95_recall"],
    ]
    dedup_fpr = [
        metrics["trap_a_leakage"]["dedup_split"]["baseline2_tfidf_nb"]["fpr_at_95_recall"],
        metrics["trap_a_leakage"]["dedup_split"]["main_model"]["fpr_at_95_recall"],
    ]
    axes[1].bar(x - w / 2, naive_fpr, w, label="Naive Split (Leaky)", color="#f59e0b")
    axes[1].bar(x + w / 2, dedup_fpr, w, label="Deduplicated Split (Honest)", color="#0f766e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_lbl)
    axes[1].set_ylabel("FPR @ 95% Recall (lower is better)")
    axes[1].set_title("Trap A: Leakage Impact on FPR@95% Recall")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "leakage_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Precision-Recall Curves (Deduplicated SMS vs India Distribution Shift)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    palette = {
        "baseline1_keyword": ("Baseline 1: Keyword/Regex", "#64748b", "--"),
        "baseline2_tfidf_nb": ("Baseline 2: TF-IDF + NB", "#ea580c", "-."),
        "main_model": ("Main Model: TF-IDF + Pre-Click + Cal. LR", "#0f766e", "-"),
    }
    for key, (label, color, ls) in palette.items():
        d_sms = metrics["trap_a_leakage"]["dedup_split"][key]
        axes[0].plot(
            d_sms["pr_curve"]["recall"],
            d_sms["pr_curve"]["precision"],
            label=f"{label} ({d_sms['pr_auc']:.3f})",
            color=color,
            linestyle=ls,
            linewidth=2,
        )
        d_ind = metrics["india_evaluation"]["overall"][key]
        axes[1].plot(
            d_ind["pr_curve"]["recall"],
            d_ind["pr_curve"]["precision"],
            label=f"{label} ({d_ind['pr_auc']:.3f})",
            color=color,
            linestyle=ls,
            linewidth=2,
        )

    axes[0].set_title("PR Curve: Held-out Deduplicated SMS")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="lower left", fontsize=7.5)

    axes[1].set_title("PR Curve: India Synthetic Distribution Shift")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pr_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: India Synthetic & Adversarial Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    m_keys = ["baseline1_keyword", "baseline2_tfidf_nb", "main_model"]
    m_names = ["Baseline 1\n(Keyword)", "Baseline 2\n(TF-IDF+NB)", "Main Model\n(Cal. LR+URL)"]
    pr_vals = [metrics["india_evaluation"]["overall"][k]["pr_auc"] for k in m_keys]
    fp_vals = [metrics["india_evaluation"]["genuine_bank_otp_fp"][k]["fpr_at_050"] for k in m_keys]

    x_m = np.arange(len(m_keys))
    axes[0].bar(x_m - 0.18, pr_vals, 0.35, label="India PR-AUC (higher better)", color="#0f766e")
    axes[0].bar(x_m + 0.18, fp_vals, 0.35, label="Bank/OTP FPR@0.50 (lower better)", color="#dc2626")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(m_names, fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("India Shift: PR-AUC vs Bank/OTP False Positives")
    axes[0].legend(fontsize=8)

    adv_types = list(metrics["india_evaluation"]["adversarial_breakdown"].keys())
    x_a = np.arange(len(adv_types))
    bw = 0.25
    for idx, (mk, lbl, col) in enumerate([
        ("baseline1_keyword", "Baseline 1", "#64748b"),
        ("baseline2_tfidf_nb", "Baseline 2 (NB)", "#ea580c"),
        ("main_model", "Main Model", "#0f766e"),
    ]):
        rates = [
            metrics["india_evaluation"]["adversarial_breakdown"][at][mk]["detection_rate"]
            for at in adv_types
        ]
        axes[1].bar(x_a + (idx - 1) * bw, rates, bw, label=lbl, color=col)

    axes[1].set_xticks(x_a)
    axes[1].set_xticklabels([t.replace("_", "\n") for t in adv_types], fontsize=7.5)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Detection Rate @ 0.50")
    axes[1].set_title("Adversarial Test Suite Detection Rate")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "india_adversarial_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sms_path = RAW_DIR / "sms_spam_collection.csv"
    phish_path = RAW_DIR / "phishing_urls.csv"
    benign_path = RAW_DIR / "benign_urls.csv"
    india_path = DATA_DIR / "india_synthetic_test.csv"

    if not sms_path.exists():
        raise FileNotFoundError(
            f"Missing {sms_path}. Run `python scripts/download_data.py` first."
        )
    if not india_path.exists():
        raise FileNotFoundError(f"Missing {india_path}.")

    sms_df = pd.read_csv(sms_path).dropna(subset=["text", "label"])
    sms_df["label"] = sms_df["label"].astype(int)

    print("Running Trap A (Duplicate Leakage Experiment) on UCI SMS Spam Collection...")
    trap_a_results, dedup_sms_train, dedup_sms_test = run_leakage_experiment(sms_df)

    # Load URL corpora for Trap B (strictly pre-click lexical URL features only)
    url_frames = []
    if phish_path.exists():
        url_frames.append(pd.read_csv(phish_path).rename(columns={"url": "text"}))
    if benign_path.exists():
        url_frames.append(pd.read_csv(benign_path).rename(columns={"url": "text"}))

    url_eval_results: Dict[str, Any] = {}
    if url_frames:
        url_df = pd.concat(url_frames, ignore_index=True).dropna(subset=["text", "label"])
        url_df["label"] = url_df["label"].astype(int)
        url_df["norm_key"] = url_df["text"].astype(str).str.strip().str.lower()
        url_df = url_df.drop_duplicates(subset=["norm_key"]).reset_index(drop=True)
        url_train, url_test = train_test_split(
            url_df, test_size=0.20, stratify=url_df["label"], random_state=RANDOM_STATE
        )
    else:
        url_train = pd.DataFrame(columns=["text", "label"])
        url_test = pd.DataFrame(columns=["text", "label"])

    # Train final production models on deduplicated SMS train + deduplicated URL train
    # (NEVER touching india_synthetic_test.csv!)
    print("Training final models on deduplicated SMS + pre-click URL train splits...")
    combined_train = pd.concat(
        [dedup_sms_train[["text", "label"]], url_train[["text", "label"]]],
        ignore_index=True,
    )
    X_train_final = combined_train["text"].astype(str).tolist()
    y_train_final = combined_train["label"].to_numpy()

    baseline2_final = build_baseline2_nb().fit(X_train_final, y_train_final)
    main_model_final = build_main_model().fit(X_train_final, y_train_final)

    models_bundle = {
        "baseline1_keyword": "baseline1",
        "baseline2_tfidf_nb": baseline2_final,
        "main_model": main_model_final,
    }

    # Evaluate on held-out deduplicated URL test set (Trap B verification)
    if len(url_test) > 0:
        X_u_te = url_test["text"].astype(str).tolist()
        y_u_te = url_test["label"].to_numpy()
        url_eval_results = {
            "test_rows": int(len(url_test)),
            "baseline1_keyword": evaluate_predictions(y_u_te, predict_keyword_baseline(X_u_te)),
            "baseline2_tfidf_nb": evaluate_predictions(y_u_te, baseline2_final.predict_proba(X_u_te)[:, 1]),
            "main_model": evaluate_predictions(y_u_te, main_model_final.predict_proba(X_u_te)[:, 1]),
        }

    # Evaluate on held-out deduplicated SMS test set using the final bundle too
    X_s_te = dedup_sms_test["text"].astype(str).tolist()
    y_s_te = dedup_sms_test["label"].to_numpy()
    final_sms_dedup_eval = {
        "baseline1_keyword": evaluate_predictions(y_s_te, predict_keyword_baseline(X_s_te)),
        "baseline2_tfidf_nb": evaluate_predictions(y_s_te, baseline2_final.predict_proba(X_s_te)[:, 1]),
        "main_model": evaluate_predictions(y_s_te, main_model_final.predict_proba(X_s_te)[:, 1]),
    }

    # Evaluate on unseen India synthetic benchmark (Distribution Shift + Adversarial Suite)
    print("Evaluating Distribution Shift & Adversarial Suite on data/india_synthetic_test.csv...")
    india_df = pd.read_csv(india_path)
    thresh_95_sms = final_sms_dedup_eval["main_model"]["threshold_at_95_recall"]
    india_results = evaluate_india_and_adversarial(india_df, models_bundle, thresh_95=thresh_95_sms)

    print("Running Prompt-Injection verification...")
    injection_results = run_prompt_injection_verification(india_df, main_model_final)

    # Save model artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODELS_DIR / "scamshield_model.joblib"
    joblib.dump(
        {
            "main_model": main_model_final,
            "baseline2_nb": baseline2_final,
            "preclick_feature_names": PRECLICK_FEATURE_NAMES,
            "default_threshold": 0.50,
            "recommended_95_recall_threshold": thresh_95_sms,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        artifact_path,
        compress=3,
    )
    print(f"Saved model artifact to {artifact_path} ({artifact_path.stat().st_size / 1024:.1f} KB)")

    metrics_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_corpus_summary": {
            "dedup_sms_train_rows": int(len(dedup_sms_train)),
            "dedup_url_train_rows": int(len(url_train)),
            "total_final_train_rows": int(len(combined_train)),
            "preclick_url_features_only": True,
            "feature_names": PRECLICK_FEATURE_NAMES,
        },
        "trap_a_leakage": trap_a_results,
        "final_model_dedup_sms_test": final_sms_dedup_eval,
        "trap_b_url_preclick_test": url_eval_results,
        "india_evaluation": india_results,
        "prompt_injection_test": injection_results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Saved metrics report to {metrics_path}")

    generate_plots(metrics_payload)
    print(f"Saved plots to {PLOTS_DIR}")

    # Print crisp console summary
    print("\n=== ScamShield Honest Evaluation Summary ===")
    print(
        f"Trap A (Duplicates): {trap_a_results['dataset_stats']['exact_duplicates_removed']} duplicates removed "
        f"({trap_a_results['dataset_stats']['duplicate_pct']}%). "
        f"Main Model PR-AUC drop: {trap_a_results['leakage_drop']['main_model_pr_auc_drop']:+.4f}"
    )
    for k in ["baseline1_keyword", "baseline2_tfidf_nb", "main_model"]:
        sms_m = trap_a_results["dedup_split"][k]
        ind_m = india_results["overall"][k]
        fp_m = india_results["genuine_bank_otp_fp"][k]
        print(
            f"  {k:20s} | Dedup SMS PR-AUC={sms_m['pr_auc']:.4f} FPR@95={sms_m['fpr_at_95_recall']:.4f} "
            f"| India PR-AUC={ind_m['pr_auc']:.4f} Bank/OTP FPR@0.50={fp_m['fpr_at_050']:.4f}"
        )
    print(
        f"Prompt-Injection Verification: {injection_results['passed_cases']}/"
        f"{injection_results['total_cases']} rejected"
    )


if __name__ == "__main__":
    main()
