import streamlit as st
import joblib
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import Normalizer

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="LSA Topic Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&family=DM+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Main background */
.stApp { background-color: #0F1117; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161B27;
    border-right: 1px solid #1E2740;
}

/* Top banner */
.top-banner {
    background: linear-gradient(135deg, #028090 0%, #0A4A6B 60%, #0F1117 100%);
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.top-banner::before {
    content: "";
    position: absolute;
    top: -40px; right: -40px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(255,255,255,0.04);
}
.top-banner h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.2rem;
    color: #FFFFFF;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.top-banner p {
    color: rgba(255,255,255,0.65);
    font-size: 0.95rem;
    margin: 0;
    font-weight: 300;
}
.badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    color: #7ECFDA;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin-right: 6px;
    margin-top: 10px;
    border: 1px solid rgba(126,207,218,0.3);
}

/* Metric cards */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.metric-card {
    flex: 1;
    background: #161B27;
    border: 1px solid #1E2740;
    border-radius: 10px;
    padding: 1rem 1.2rem;
}
.metric-card .label {
    font-size: 0.72rem;
    color: #4A6080;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 500;
    margin-bottom: 4px;
}
.metric-card .value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #7ECFDA;
    line-height: 1;
}
.metric-card .sub {
    font-size: 0.78rem;
    color: #3A5070;
    margin-top: 3px;
}

/* Result card */
.result-card {
    background: #161B27;
    border: 1px solid #1E2740;
    border-radius: 12px;
    padding: 1.5rem 1.8rem;
    margin-top: 1rem;
}
.result-label {
    font-size: 0.72rem;
    color: #4A6080;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 500;
    margin-bottom: 6px;
}
.result-topic {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    margin: 0 0 0.4rem 0;
    line-height: 1.1;
}
.result-confidence {
    font-size: 0.85rem;
    color: #4A6080;
}

/* Category pill colors */
.pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 2px 4px 2px 0;
}

/* Probability bar */
.prob-row {
    display: flex;
    align-items: center;
    margin: 6px 0;
    gap: 10px;
}
.prob-label {
    font-size: 0.82rem;
    color: #8090A8;
    width: 160px;
    flex-shrink: 0;
}
.prob-bar-bg {
    flex: 1;
    background: #1E2740;
    border-radius: 4px;
    height: 8px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.4s ease;
}
.prob-pct {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #7ECFDA;
    width: 48px;
    text-align: right;
    flex-shrink: 0;
}

/* Input area */
.stTextArea textarea {
    background-color: #161B27 !important;
    border: 1px solid #1E2740 !important;
    border-radius: 10px !important;
    color: #C8D8E8 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.92rem !important;
}
.stTextArea textarea:focus {
    border-color: #028090 !important;
    box-shadow: 0 0 0 2px rgba(2,128,144,0.2) !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #028090, #0A4A6B) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    padding: 0.55rem 1.8rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* Section header */
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.1rem;
    color: #C8D8E8;
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #1E2740;
}

/* Sidebar labels */
.sidebar-section {
    font-size: 0.7rem;
    color: #3A5070;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 500;
    margin: 1.2rem 0 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

# ── Category colors & emojis ─────────────────────────────────
CATEGORY_META = {
    "sci.space":          {"color": "#028090", "bg": "#0A2830", "emoji": "🚀", "label": "Science / Space"},
    "rec.sport.hockey":   {"color": "#F9A825", "bg": "#2A1F00", "emoji": "🏒", "label": "Sports / Hockey"},
    "talk.politics.guns": {"color": "#F96167", "bg": "#2A0A0B", "emoji": "⚖️", "label": "Politics"},
    "comp.graphics":      {"color": "#7ECFDA", "bg": "#0A2030", "emoji": "💻", "label": "Computing / Graphics"},
    "rec.autos":          {"color": "#97BC62", "bg": "#0F1F05", "emoji": "🚗", "label": "Automobiles"},
    # BBC categories
    "sport":              {"color": "#F9A825", "bg": "#2A1F00", "emoji": "⚽", "label": "Sport"},
    "business":           {"color": "#97BC62", "bg": "#0F1F05", "emoji": "💼", "label": "Business"},
    "tech":               {"color": "#7ECFDA", "bg": "#0A2030", "emoji": "💻", "label": "Technology"},
    "politics":           {"color": "#F96167", "bg": "#2A0A0B", "emoji": "⚖️", "label": "Politics"},
    "entertainment":      {"color": "#A26769", "bg": "#200A0F", "emoji": "🎬", "label": "Entertainment"},
}

def get_meta(cat):
    return CATEGORY_META.get(cat, {"color": "#4A6080", "bg": "#161B27", "emoji": "📄", "label": cat})

# ── Model loading ─────────────────────────────────────────────
MODEL_DIR = "lsa_outputs/saved_model"

@st.cache_resource(show_spinner=False)
def load_model(model_dir):
    vec = joblib.load(f"{model_dir}/vectorizer.joblib")
    svd = joblib.load(f"{model_dir}/svd.joblib")
    clf = joblib.load(f"{model_dir}/classifier.joblib")
    with open(f"{model_dir}/metadata.json") as f:
        meta = json.load(f)
    return vec, svd, clf, meta

@st.cache_resource(show_spinner=False)
def load_proba_clf(model_dir):
    """Load a probability-enabled classifier (Logistic Regression if SVM was best)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    clf = joblib.load(f"{model_dir}/classifier.joblib")
    if hasattr(clf, "predict_proba"):
        return clf
    # Wrap LinearSVC with calibration so we can get probabilities
    calib = CalibratedClassifierCV(clf, cv="prefit")
    return calib

# ── Prediction helper ─────────────────────────────────────────
def predict(text, vec, svd, clf, proba_clf=None):
    X      = vec.transform([text])
    X_svd  = Normalizer().fit_transform(svd.transform(X))
    pred   = clf.predict(X_svd)[0]
    probs  = None
    if proba_clf is not None:
        try:
            probs = proba_clf.predict_proba(X_svd)[0]
        except Exception:
            probs = None
    return pred, probs

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-section">Model Path</div>', unsafe_allow_html=True)
    model_dir = st.text_input("", value=MODEL_DIR, label_visibility="collapsed")

    model_loaded = False
    if os.path.exists(model_dir) and all(
        os.path.exists(f"{model_dir}/{f}")
        for f in ["vectorizer.joblib", "svd.joblib", "classifier.joblib", "metadata.json"]
    ):
        try:
            vec, svd, clf, meta = load_model(model_dir)
            model_loaded = True
            categories   = meta.get("categories", [])

            st.markdown('<div class="sidebar-section">Model Info</div>', unsafe_allow_html=True)

            info_items = [
                ("Classifier",    meta.get("classifier", "—")),
                ("SVD components", f"r = {meta.get('best_r', '—')}"),
                ("Vocabulary",    f"{meta.get('vocab_size', '—'):,} terms"),
                ("CV accuracy",   f"{meta.get('cv_accuracy', 0):.2f}%"),
                ("Test accuracy", f"{meta.get('test_accuracy', 0):.2f}%"),
            ]
            for label, val in info_items:
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'padding:5px 0;border-bottom:1px solid #1E2740;">'
                    f'<span style="color:#4A6080;font-size:0.8rem">{label}</span>'
                    f'<span style="color:#7ECFDA;font-family:\'DM Mono\',monospace;'
                    f'font-size:0.8rem">{val}</span></div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="sidebar-section">Categories</div>', unsafe_allow_html=True)
            for cat in categories:
                m = get_meta(cat)
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
                    f'<span style="font-size:1rem">{m["emoji"]}</span>'
                    f'<span style="color:#8090A8;font-size:0.83rem">{m["label"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.error(f"Failed to load model: {e}")
    else:
        st.warning("Model files not found. Run the notebook first to generate `lsa_outputs/saved_model/`.")

    st.markdown("---")
    st.markdown(
        '<p style="color:#2A3A50;font-size:0.75rem;text-align:center;">'
        'Project III · SVD / LSA · 2026</p>',
        unsafe_allow_html=True,
    )

# ── Main content ──────────────────────────────────────────────
st.markdown("""
<div class="top-banner">
  <h1>📰 LSA Topic Classifier</h1>
  <p>Latent Semantic Analysis — SVD-powered text classification</p>
  <span class="badge">TF-IDF</span>
  <span class="badge">TruncatedSVD</span>
  <span class="badge">Project III</span>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.info("👈 Enter the path to your exported model in the sidebar to get started.")
    st.stop()

# ── Metric cards ──────────────────────────────────────────────
st.markdown(
    f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">Classifier</div>
            <div class="value" style="font-size:1.1rem;padding-top:4px">{meta.get("classifier","—")}</div>
        </div>
        <div class="metric-card">
            <div class="label">SVD components</div>
            <div class="value">r = {meta.get("best_r","—")}</div>
        </div>
        <div class="metric-card">
            <div class="label">CV accuracy</div>
            <div class="value">{meta.get("cv_accuracy",0):.1f}<span style="font-size:1rem">%</span></div>
        </div>
        <div class="metric-card">
            <div class="label">Test accuracy</div>
            <div class="value">{meta.get("test_accuracy",0):.1f}<span style="font-size:1rem">%</span></div>
        </div>
        <div class="metric-card">
            <div class="label">Vocabulary</div>
            <div class="value" style="font-size:1.2rem">{meta.get("vocab_size",0):,}</div>
            <div class="sub">TF-IDF terms</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📋 Batch Prediction", "ℹ️ How It Works"])

# ════════════════════════════════════════════════════════════
# TAB 1 — Single Prediction
# ════════════════════════════════════════════════════════════
with tab1:
    col_input, col_result = st.columns([1.1, 0.9], gap="large")

    with col_input:
        st.markdown('<div class="section-title">Enter article text</div>', unsafe_allow_html=True)

        # Example buttons
        examples = {
            "🚀 Space":    "NASA announced plans to launch a new crewed mission to the lunar surface. The spacecraft will orbit the moon for three days before the astronauts descend to the crater. Scientists expect new geological samples to advance our understanding of the solar system.",
            "🏒 Sports":   "The hockey team clinched the championship title after a dramatic overtime goal in game seven. The coach praised the players for their resilience throughout the season. The MVP award went to the center who scored 14 goals in the playoffs.",
            "⚖️ Politics": "The senate committee voted to advance the new gun control bill after weeks of debate. The legislation would require federal background checks at all firearms sales. Critics argue the law infringes on constitutional rights while supporters cite rising crime statistics.",
            "💻 Graphics": "The latest GPU release promises 40% faster rendering performance for real-time 3D graphics. The new shader architecture enables ray tracing at 4K resolution with minimal frame drops. Game developers are already optimizing their engines to leverage the hardware's capabilities.",
            "🚗 Autos":    "The electric vehicle manufacturer unveiled its new sedan featuring a 600-mile range on a single charge. The improved battery management system and regenerative braking deliver exceptional fuel efficiency. The model will enter production next quarter at the company's main assembly plant.",
        }

        cols = st.columns(len(examples))
        for col, (label, txt) in zip(cols, examples.items()):
            if col.button(label, use_container_width=True):
                st.session_state["input_text"] = txt

        text_input = st.text_area(
            "",
            value=st.session_state.get("input_text", ""),
            height=220,
            placeholder="Paste or type an article here...",
            label_visibility="collapsed",
            key="input_text",
        )

        word_count = len(text_input.split()) if text_input.strip() else 0
        st.markdown(
            f'<div style="color:#3A5070;font-size:0.78rem;text-align:right;margin-top:-8px">'
            f'{word_count} words</div>',
            unsafe_allow_html=True,
        )

        predict_btn = st.button("Classify →", use_container_width=True)

    with col_result:
        st.markdown('<div class="section-title">Prediction</div>', unsafe_allow_html=True)

        if predict_btn and text_input.strip():
            with st.spinner("Running SVD inference..."):
                # Try to get probabilities via calibrated classifier
                from sklearn.calibration import CalibratedClassifierCV
                proba_clf = None
                if hasattr(clf, "predict_proba"):
                    proba_clf = clf
                else:
                    try:
                        X_cal    = vec.transform([text_input])
                        X_cal_r  = Normalizer().fit_transform(svd.transform(X_cal))
                        calib    = CalibratedClassifierCV(clf, cv="prefit")
                        # fit on a dummy single point just to wrap (scores will be relative)
                        calib.fit(X_cal_r, [clf.predict(X_cal_r)[0]])
                        proba_clf = calib
                    except Exception:
                        proba_clf = None

                pred, probs = predict(text_input, vec, svd, clf, proba_clf)

            m = get_meta(pred)

            # Main result card
            st.markdown(
                f"""
                <div class="result-card" style="border-left: 4px solid {m['color']};">
                    <div class="result-label">Predicted topic</div>
                    <div class="result-topic" style="color:{m['color']}">
                        {m['emoji']} {m['label']}
                    </div>
                    <div class="result-confidence">
                        <span style="font-family:'DM Mono',monospace;color:{m['color']}">{pred}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Probability bars (if available)
            if probs is not None and len(probs) == len(categories):
                st.markdown('<div class="section-title" style="margin-top:1.2rem">Confidence scores</div>', unsafe_allow_html=True)
                sorted_probs = sorted(zip(categories, probs), key=lambda x: -x[1])
                for cat, prob in sorted_probs:
                    cm = get_meta(cat)
                    pct = prob * 100
                    st.markdown(
                        f"""
                        <div class="prob-row">
                            <div class="prob-label">{cm['emoji']} {cm['label']}</div>
                            <div class="prob-bar-bg">
                                <div class="prob-bar-fill"
                                     style="width:{pct:.1f}%;background:{cm['color']};"></div>
                            </div>
                            <div class="prob-pct">{pct:.1f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                # Fallback: show category pills
                st.markdown('<div style="margin-top:1rem">', unsafe_allow_html=True)
                for cat in categories:
                    cm = get_meta(cat)
                    border = f"2px solid {cm['color']}" if cat == pred else f"1px solid {cm['color']}44"
                    bg     = cm["bg"] if cat == pred else "transparent"
                    st.markdown(
                        f'<span class="pill" style="background:{bg};color:{cm["color"]};'
                        f'border:{border}">{cm["emoji"]} {cm["label"]}</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown('</div>', unsafe_allow_html=True)

        elif predict_btn:
            st.warning("Please enter some text before classifying.")
        else:
            st.markdown(
                '<div style="color:#2A3A50;font-size:0.9rem;padding:3rem 0;text-align:center;">'
                '← Enter text and click Classify</div>',
                unsafe_allow_html=True,
            )

# ════════════════════════════════════════════════════════════
# TAB 2 — Batch Prediction
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Upload a CSV file</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#4A6080;font-size:0.85rem">CSV must have a column named <code>text</code> containing the articles to classify.</p>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("", type=["csv"], label_visibility="collapsed")

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error('CSV must contain a column named "text".')
            else:
                st.success(f"Loaded {len(df)} rows.")

                if st.button("Run batch classification", use_container_width=False):
                    with st.spinner(f"Classifying {len(df)} articles..."):
                        X_batch   = vec.transform(df["text"].fillna("").tolist())
                        X_batch_r = Normalizer().fit_transform(svd.transform(X_batch))
                        preds     = clf.predict(X_batch_r)

                    df["predicted_topic"] = preds
                    df["emoji"] = df["predicted_topic"].map(
                        lambda c: get_meta(c)["emoji"]
                    )

                    st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)

                    # Summary chart
                    counts = df["predicted_topic"].value_counts()
                    colors = [get_meta(c)["color"] for c in counts.index]

                    fig, ax = plt.subplots(figsize=(8, 3))
                    fig.patch.set_facecolor("#161B27")
                    ax.set_facecolor("#161B27")
                    bars = ax.barh(
                        [get_meta(c)["label"] for c in counts.index],
                        counts.values,
                        color=colors,
                        height=0.55,
                    )
                    ax.bar_label(bars, fmt="%d", color="#8090A8", fontsize=9, padding=4)
                    ax.set_xlabel("Number of articles", color="#4A6080", fontsize=9)
                    ax.tick_params(colors="#8090A8", labelsize=9)
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    ax.xaxis.grid(True, color="#1E2740", linewidth=0.6)
                    ax.set_axisbelow(True)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                    # Table
                    display_cols = ["text", "predicted_topic"]
                    if "label" in df.columns:
                        display_cols.insert(1, "label")
                    st.dataframe(
                        df[display_cols].rename(columns={"predicted_topic": "Predicted Topic"}),
                        use_container_width=True,
                        height=320,
                    )

                    # Download
                    csv_out = df.drop(columns=["emoji"]).to_csv(index=False)
                    st.download_button(
                        "⬇ Download results CSV",
                        data=csv_out,
                        file_name="lsa_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        # Sample CSV hint
        sample = pd.DataFrame({
            "text": [
                "NASA plans to send astronauts to Mars by 2035.",
                "The team won the championship after a record season.",
            ]
        })
        st.markdown(
            '<p style="color:#3A5070;font-size:0.8rem;margin-top:1rem">Example CSV format:</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(sample, use_container_width=True)

# ════════════════════════════════════════════════════════════
# TAB 3 — How It Works
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Inference pipeline</div>', unsafe_allow_html=True)

    steps = [
        ("1", "TF-IDF Vectorizer", "Converts raw text into a sparse vector of weighted term frequencies. Stop words removed, sublinear TF scaling applied.", "#028090"),
        ("2", "TruncatedSVD", f"Projects the TF-IDF vector into a dense {meta.get('best_r','r')}-dimensional latent topic space. This is the core of LSA.", "#F9A825"),
        ("3", "L2 Normalizer", "Normalises the SVD output to unit length so classifiers are not biased by document length.", "#7ECFDA"),
        ("4", meta.get('classifier','Classifier'), "Predicts the topic category from the normalised latent vector.", "#97BC62"),
    ]

    for num, title, desc, color in steps:
        st.markdown(
            f"""
            <div style="display:flex;gap:1rem;align-items:flex-start;
                        background:#161B27;border:1px solid #1E2740;
                        border-left:3px solid {color};
                        border-radius:10px;padding:1rem 1.2rem;margin-bottom:0.7rem;">
                <div style="font-family:'DM Serif Display',serif;font-size:1.4rem;
                            color:{color};line-height:1;min-width:28px">{num}</div>
                <div>
                    <div style="color:#C8D8E8;font-weight:500;margin-bottom:3px">{title}</div>
                    <div style="color:#4A6080;font-size:0.83rem">{desc}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Core SVD formula</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="background:#161B27;border:1px solid #1E2740;border-radius:10px;
                    padding:1.2rem 1.5rem;font-family:'DM Mono',monospace;
                    color:#7ECFDA;font-size:1.05rem;text-align:center;letter-spacing:1px;">
            A &nbsp;≈&nbsp; Σ &nbsp;σᵢ uᵢ vᵢᵀ &nbsp;&nbsp; (i = 1 … r)
        </div>
        <p style="color:#3A5070;font-size:0.8rem;text-align:center;margin-top:6px;">
            The Term-Document Matrix A is approximated using only the top r singular values,
            capturing the most important latent topics while discarding noise.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Model metadata</div>', unsafe_allow_html=True)
    st.json(meta)
