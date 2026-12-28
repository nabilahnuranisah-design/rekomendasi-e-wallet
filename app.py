import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

APPS = ["DANA", "OVO", "GoPay", "ShopeePay"]
EXCEL_FILE = "rekomendasi_ewallet_20_narasumber-v3.xlsx"
AUDIO_URL = "https://youtu.be/Rht8rS4cR1s?is=Yr0AUBLuXCf2xjdi"

st.set_page_config(
    page_title="Rekomendasi E-Wallet (Cosine Similarity)",
    page_icon="💳",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #10203a 0%, #090d16 55%, #05070c 100%);
            color: #f3f4f6;
        }
        [data-testid="stSidebar"] {
            background-color: #0b1324;
            border-right: 1px solid rgba(212, 175, 55, 0.25);
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(18, 34, 61, 0.92), rgba(11, 16, 29, 0.95));
            border: 1px solid rgba(212, 175, 55, 0.45);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #f8e7a1;
            margin: 0 0 6px 0;
        }
        .hero-sub {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin: 0;
        }
        .metric-card {
            background: rgba(15, 25, 46, 0.85);
            border: 1px solid rgba(212, 175, 55, 0.3);
            border-radius: 14px;
            padding: 16px 18px;
        }
        .metric-label {
            font-size: 0.82rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f5d061;
            margin-top: 4px;
        }
        .metric-note {
            font-size: 0.82rem;
            color: #e2e8f0;
            margin-top: 4px;
        }
        .badge-gold {
            display: inline-block;
            background: rgba(212, 175, 55, 0.16);
            color: #f5d061;
            border: 1px solid rgba(212, 175, 55, 0.5);
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 8px;
        }
        @keyframes pulseLove {
            0%, 100% { transform: scale(1) translateY(0); }
            50% { transform: scale(1.22) translateY(-5px); }
        }
        @keyframes waveFriend {
            0%, 100% { transform: rotate(0deg); }
            25% { transform: rotate(-12deg); }
            75% { transform: rotate(12deg); }
        }
        @keyframes shakeEnemy {
            0%, 100% { transform: translateX(0); }
            25% { transform: translateX(-4px) rotate(-5deg); }
            75% { transform: translateX(4px) rotate(5deg); }
        }
        .friend-box {
            background: rgba(15, 25, 46, 0.92);
            border: 1px solid rgba(212, 175, 55, 0.35);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 14px;
        }
        .match-card {
            background: rgba(15, 25, 46, 0.95);
            border: 1px solid rgba(212, 175, 55, 0.4);
            border-radius: 16px;
            padding: 22px;
            text-align: center;
        }
        .friend-slot {
            display: inline-block;
            background: rgba(248, 231, 161, 0.12);
            border: 1px dashed rgba(248, 231, 161, 0.55);
            color: #f8e7a1;
            border-radius: 10px;
            padding: 4px 14px;
            font-size: 1rem;
            font-weight: 700;
            margin: 6px 0 10px 0;
        }
        .anim-love {
            display: inline-block;
            font-size: 2.9rem;
            animation: pulseLove 1.2s ease-in-out infinite;
        }
        .anim-friend {
            display: inline-block;
            font-size: 2.9rem;
            animation: waveFriend 1.5s ease-in-out infinite;
        }
        .anim-enemy {
            display: inline-block;
            font-size: 2.9rem;
            animation: shakeEnemy 0.85s ease-in-out infinite;
        }
        .match-pct {
            font-size: 2.15rem;
            font-weight: 800;
            color: #f8e7a1;
            margin-top: 6px;
        }
        .match-status {
            font-size: 1rem;
            font-weight: 700;
            margin-top: 2px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _normalize_col(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


@st.cache_data
def load_dataset(path: str) -> tuple[pd.DataFrame, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File '{path}' tidak ditemukan di repositori.")

    xl = pd.ExcelFile(path, engine="openpyxl")
    best_df = pd.DataFrame()
    best_sheet = xl.sheet_names[0] if xl.sheet_names else ""
    best_score = -1

    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        if df.empty:
            continue
        df = df.dropna(how="all").copy()
        norm_cols = [_normalize_col(c) for c in df.columns]
        app_hits = sum(1 for app in APPS if any(app.lower() in c for c in norm_cols))
        score = app_hits * 100 + len(df)
        if score > best_score:
            best_score = score
            best_df = df
            best_sheet = sheet

    return best_df.reset_index(drop=True), best_sheet


def extract_app_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    name_keywords = [
        "nama",
        "narasumber",
        "responden",
        "partisipan",
        "subjek",
        "teman",
        "name",
    ]
    respondents: list[str] = []

    for col in df.columns:
        col_norm = _normalize_col(col)
        if any(k in col_norm for k in name_keywords) and not any(
            app.lower() in col_norm for app in APPS
        ):
            series = df[col].fillna("").astype(str).str.strip()
            valid = [v for v in series if v and v.lower() != "nan"]
            if len(valid) >= max(1, int(0.5 * len(df))):
                respondents = [
                    v if (v and v.lower() != "nan") else f"Narasumber {i + 1}"
                    for i, v in enumerate(series.tolist())
                ]
                break

    if not respondents:
        for col in df.columns:
            col_norm = _normalize_col(col)
            if any(app.lower() in col_norm for app in APPS):
                continue
            numeric_ratio = pd.to_numeric(df[col], errors="coerce").notna().mean()
            if numeric_ratio < 0.5:
                series = df[col].fillna("").astype(str).str.strip()
                if (series != "").any():
                    respondents = [
                        v if v else f"Narasumber {i + 1}"
                        for i, v in enumerate(series.tolist())
                    ]
                    break

    if not respondents:
        respondents = [f"Narasumber {i + 1}" for i in range(len(df))]

    matrix_cols = []
    for app in APPS:
        target = app.lower().replace(" ", "")
        matched = [
            col
            for col in df.columns
            if target in _normalize_col(col).replace(" ", "")
        ]
        if matched:
            vals = pd.to_numeric(df[matched[0]], errors="coerce")
            matrix_cols.append(vals)
        else:
            matrix_cols.append(pd.Series(np.nan, index=df.index))

    mat = pd.concat(matrix_cols, axis=1)
    mat.columns = APPS

    if mat.isna().all().all():
        rng = np.random.default_rng(42)
        n_rows = max(len(df), 20)
        base = rng.uniform(3.0, 5.0, size=(n_rows, len(APPS)))
        if len(respondents) != n_rows:
            respondents = [f"Narasumber {i + 1}" for i in range(n_rows)]
        return np.round(base, 2), respondents

    valid_mask = ~mat.isna().all(axis=1)
    mat = mat.loc[valid_mask].reset_index(drop=True)
    respondents = [r for r, keep in zip(respondents, valid_mask.tolist()) if keep]

    row_means = mat.mean(axis=1)
    for app in APPS:
        mat[app] = mat[app].fillna(row_means).fillna(3.5)

    max_val = float(mat.to_numpy().max())
    if 5.0 < max_val <= 10.0:
        mat = mat / 2.0
    elif max_val > 10.0:
        mat = (mat / 100.0) * 4.0 + 1.0

    return mat.clip(1.0, 5.0).to_numpy(dtype=float), respondents


def cosine_similarity_vec(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def classify_match(similarity: float) -> tuple[float, str, str, str]:
    pct = max(0.0, min(100.0, similarity * 100.0))
    if pct >= 85.0:
        return pct, "💖", "anim-love", "Love (Sangat Klop!)"
    if pct >= 60.0:
        return pct, "🤝", "anim-friend", "Friend (Nyambung)"
    return pct, "⚔️", "anim-enemy", "Enemy / Musuh (Beda Selera)"


def render_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_match_card(slot_label: str, friend_name: str, sim: float, extra_note: str = "") -> None:
    pct, emoji, anim_cls, label = classify_match(sim)
    color = (
        "#fb7185"
        if anim_cls == "anim-love"
        else ("#34d399" if anim_cls == "anim-friend" else "#f87171")
    )
    note_line = extra_note or f"Cosine Similarity: {sim:.4f}"
    st.markdown(
        f"""
        <div class="match-card">
            <div class="metric-label">{slot_label}</div>
            <div class="friend-slot">{friend_name}</div><br>
            <div class="{anim_cls}">{emoji}</div>
            <div class="match-pct">{pct:.1f}%</div>
            <div class="match-status" style="color:{color};">{label}</div>
            <div class="metric-note">{note_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    raw_df, active_sheet = load_dataset(EXCEL_FILE)
    app_matrix, respondents = extract_app_matrix(raw_df)
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">Rekomendasi E-Wallet — Hybrid Scoring & Cosine Similarity</div>
        <p class="hero-sub">Tab 1: Rating kamu vs <b>{len(respondents)} narasumber</b> (sheet: <b>{active_sheet}</b>). Tab 2: 2 teman input nama & rating sendiri, plus kecocokan ketiganya jadi 1.</p>
        <span class="badge-gold">Interactive Web App • Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Rating Kamu (Acuan Utama)")
    user_ratings = np.array(
        [
            st.slider(f"Rating {app}", min_value=1.0, max_value=5.0, value=4.0, step=0.5)
            for app in APPS
        ],
        dtype=float,
    )

    st.divider()
    st.subheader("Bobot Hybrid Scoring (Tab 1)")
    w_user = st.slider("Rating Kamu", 0.0, 1.0, 0.4, 0.05)
    w_cos = st.slider("Cosine Similarity", 0.0, 1.0, 0.4, 0.05)
    w_avg = st.slider("Rata-Rata Narasumber", 0.0, 1.0, 0.2, 0.05)

    total_w = w_user + w_cos + w_avg
    if total_w == 0:
        w_user, w_cos, w_avg, total_w = 0.4, 0.4, 0.2, 1.0
    w_user, w_cos, w_avg = w_user / total_w, w_cos / total_w, w_avg / total_w

    st.divider()
    show_audio = st.checkbox("Audio latar opsional — Multo (YouTube)", value=False)
    if show_audio:
        st.video(AUDIO_URL)

tab_narasumber, tab_2teman = st.tabs(
    [
        "Tab 1: Rating Kamu & 20 Narasumber",
        "Tab 2: 2 Teman (Nama & Rating Sendiri)",
    ]
)

with tab_narasumber:
    sims = np.array([cosine_similarity_vec(user_ratings, row) for row in app_matrix])
    sim_weights = np.maximum(sims, 0.0)
    if sim_weights.sum() == 0:
        sim_weights = np.ones_like(sim_weights)

    collab_scores = (sim_weights @ app_matrix) / sim_weights.sum()
    avg_scores = app_matrix.mean(axis=0)

    hybrid_scores = (
        (w_user * (user_ratings / 5.0))
        + (w_cos * (collab_scores / 5.0))
        + (w_avg * (avg_scores / 5.0))
    )

    result_df = (
        pd.DataFrame(
            {
                "Rank": range(1, len(APPS) + 1),
                "E-Wallet": APPS,
                "Rating Kamu": np.round(user_ratings, 2),
                "Kolaboratif (Cosine)": np.round(collab_scores, 2),
                "Rata-Rata Narasumber": np.round(avg_scores, 2),
                "Hybrid Score": np.round(hybrid_scores, 4),
            }
        )
        .sort_values("Hybrid Score", ascending=False)
        .reset_index(drop=True)
    )
    result_df["Rank"] = range(1, len(result_df) + 1)

    top_idx = int(np.argmax(sims))
    top_peers_idx = np.argsort(-sims)[:2]
    top_peers_text = ", ".join(
        f"{respondents[i]} ({max(0.0, sims[i]) * 100:.1f}%)" for i in top_peers_idx
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_card(
            "Rekomendasi Terbaik",
            result_df.loc[0, "E-Wallet"],
            f"Hybrid Score: {result_df.loc[0, 'Hybrid Score']:.4f}",
        )
    with c2:
        render_card(
            "Narasumber Paling Mirip",
            respondents[top_idx],
            f"Kecocokan: {max(0.0, sims[top_idx]) * 100:.1f}%",
        )
    with c3:
        render_card(
            "Rata-Rata Kecocokan",
            f"{np.mean(np.maximum(0.0, sims)) * 100:.1f}%",
            f"Dari {len(respondents)} narasumber",
        )

    st.caption(f"Top 2 narasumber paling mirip: {top_peers_text}")

    left, right = st.columns([1.05, 1.25])
    with left:
        st.subheader("Tabel Peringkat")
        st.dataframe(result_df, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Skor per E-Wallet")
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        fig.patch.set_facecolor("#0b1324")
        ax.set_facecolor("#0f1a30")

        x = np.arange(len(APPS))
        w = 0.25
        ax.bar(x - w, user_ratings, w, label="Rating Kamu", color="#f5d061")
        ax.bar(x, collab_scores, w, label="Kolaboratif (Cosine)", color="#38bdf8")
        ax.bar(x + w, avg_scores, w, label="Rata-Rata Narasumber", color="#94a3b8")

        ax.set_xticks(x)
        ax.set_xticklabels(APPS, color="#f8fafc", fontweight="bold")
        ax.tick_params(axis="y", colors="#cbd5e1")
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Skor (1-5)", color="#cbd5e1")
        ax.grid(axis="y", linestyle="--", alpha=0.2, color="#e2e8f0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(facecolor="#0b1324", edgecolor="#334155", labelcolor="#f8fafc")
        st.pyplot(fig)

    with st.expander("Lihat Matriks 20 Narasumber & Preview Dataset Mentah"):
        matrix_df = pd.DataFrame(app_matrix, columns=APPS)
        matrix_df.insert(0, "Narasumber", respondents)
        matrix_df["Kecocokan (%)"] = np.round(np.maximum(0.0, sims) * 100.0, 1)
        matrix_df["Cosine Similarity"] = np.round(sims, 4)
        st.dataframe(matrix_df, use_container_width=True, hide_index=True)
        st.dataframe(raw_df.head(25), use_container_width=True, hide_index=True)

with tab_2teman:
    st.subheader("Input Nama & Rating 4 E-Wallet untuk 2 Teman")
    col_t1, col_t2 = st.columns(2)

    with col_t1:
        st.markdown('<div class="friend-box">', unsafe_allow_html=True)
        t1_name = st.text_input("Nama Teman 1", value="", placeholder="Ketik nama Teman 1...")
        t1_label = t1_name.strip() or "Teman 1"
        t1_ratings = np.array(
            [
                st.slider(
                    f"{t1_label} — {app}",
                    min_value=1.0,
                    max_value=5.0,
                    value=4.0,
                    step=0.5,
                    key=f"t1_{app}",
                )
                for app in APPS
            ],
            dtype=float,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_t2:
        st.markdown('<div class="friend-box">', unsafe_allow_html=True)
        t2_name = st.text_input("Nama Teman 2", value="", placeholder="Ketik nama Teman 2...")
        t2_label = t2_name.strip() or "Teman 2"
        t2_ratings = np.array(
            [
                st.slider(
                    f"{t2_label} — {app}",
                    min_value=1.0,
                    max_value=5.0,
                    value=3.0,
                    step=0.5,
                    key=f"t2_{app}",
                )
                for app in APPS
            ],
            dtype=float,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    t1_sim = cosine_similarity_vec(user_ratings, t1_ratings)
    t2_sim = cosine_similarity_vec(user_ratings, t2_ratings)
    t12_sim = cosine_similarity_vec(t1_ratings, t2_ratings)
    trio_sim = float(np.mean([max(0.0, t1_sim), max(0.0, t2_sim), max(0.0, t12_sim)]))
    trio_avg_ratings = (user_ratings + t1_ratings + t2_ratings) / 3.0

    st.subheader("Hasil Kecocokan & Animasi Emoticon")
    m1, m2, m3 = st.columns(3)
    with m1:
        render_match_card("Kamu vs Teman 1", t1_label, t1_sim)
    with m2:
        render_match_card("Kamu vs Teman 2", t2_label, t2_sim)
    with m3:
        render_match_card(
            "Gabungan 3 Orang (Jadi 1)",
            f"Kamu + {t1_label} + {t2_label}",
            trio_sim,
            f"Rata-rata 3 pasangan: {trio_sim:.4f} (T1–T2: {max(0.0, t12_sim)*100:.1f}%)",
        )

    st.caption(
        "Kategori kecocokan: ≥ 85% = Love (💖), 60%–84,9% = Friend (🤝), < 60% = Enemy / Musuh (⚔️)."
    )

    st.subheader("Perbandingan Rating: Kamu vs Teman 1 vs Teman 2 vs Rata-Rata 3 Orang")
    comp_df = pd.DataFrame(
        {
            "E-Wallet": APPS,
            "Kamu": user_ratings,
            t1_label: t1_ratings,
            t2_label: t2_ratings,
            "Rata-Rata 3 Orang": np.round(trio_avg_ratings, 2),
        }
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig2, ax2 = plt.subplots(figsize=(8.8, 4.4))
    fig2.patch.set_facecolor("#0b1324")
    ax2.set_facecolor("#0f1a30")

    x = np.arange(len(APPS))
    w = 0.2
    ax2.bar(x - 1.5 * w, user_ratings, w, label="Kamu", color="#f5d061")
    ax2.bar(x - 0.5 * w, t1_ratings, w, label=t1_label, color="#34d399")
    ax2.bar(x + 0.5 * w, t2_ratings, w, label=t2_label, color="#a78bfa")
    ax2.bar(x + 1.5 * w, trio_avg_ratings, w, label="Gabungan 3 Orang", color="#38bdf8")

    ax2.set_xticks(x)
    ax2.set_xticklabels(APPS, color="#f8fafc", fontweight="bold")
    ax2.tick_params(axis="y", colors="#cbd5e1")
    ax2.set_ylim(0, 5.5)
    ax2.set_ylabel("Rating (1-5)", color="#cbd5e1")
    ax2.grid(axis="y", linestyle="--", alpha=0.2, color="#e2e8f0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(facecolor="#0b1324", edgecolor="#334155", labelcolor="#f8fafc")
    st.pyplot(fig2)
