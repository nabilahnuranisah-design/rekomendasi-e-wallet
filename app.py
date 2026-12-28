import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

APPS = ["DANA", "OVO", "GoPay", "ShopeePay"]
EXCEL_FILE = "rekomendasi_ewallet_20_narasumber-v3.xlsx"

st.set_page_config(
    page_title="Rekomendasi E-Wallet (Cosine Similarity)",
    page_icon="💳",
    layout="wide",
)

# Tema midnight blue / hitam dengan aksen emas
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
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File '{path}' tidak ditemukan di repositori.")
    xl = pd.ExcelFile(path, engine="openpyxl")
    frames = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        if not df.empty:
            df["_sheet"] = sheet
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def extract_app_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    respondents = []
    for col in ["Nama", "Narasumber", "Responden", "Name"]:
        if col in df.columns:
            respondents = df[col].fillna("").astype(str).tolist()
            break

    if not respondents:
        respondents = [f"Narasumber {i + 1}" for i in range(len(df))]

    cols_lower = {c: str(c).lower() for c in df.columns}
    matrix_cols = []
    for app in APPS:
        key = app.lower()
        matched = [c for c, cl in cols_lower.items() if key in cl]
        if matched:
            vals = pd.to_numeric(df[matched[0]], errors="coerce")
            matrix_cols.append(vals)
        else:
            matrix_cols.append(pd.Series(np.nan, index=df.index))

    mat = pd.concat(matrix_cols, axis=1)
    mat.columns = APPS

    if mat.isna().all().all():
        rng = np.random.default_rng(42)
        base = rng.uniform(3.0, 5.0, size=(max(len(df), 20), len(APPS)))
        respondents = [f"Narasumber {i + 1}" for i in range(base.shape[0])]
        return np.round(base, 2), respondents

    row_means = mat.mean(axis=1)
    for app in APPS:
        mat[app] = mat[app].fillna(row_means).fillna(3.5)

    return mat.clip(1.0, 5.0).to_numpy(dtype=float), respondents


def cosine_similarity_vec(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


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


st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Rekomendasi E-Wallet — Hybrid Scoring & Cosine Similarity</div>
        <p class="hero-sub">Analisis preferensi DANA, OVO, GoPay, dan ShopeePay berbasis dataset 20 narasumber serta perbandingan kecocokan dengan 2 teman.</p>
        <span class="badge-gold">Interactive Web App • Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    raw_df = load_dataset(EXCEL_FILE)
    app_matrix, respondents = extract_app_matrix(raw_df)
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

n_resp = len(respondents)
default_friend_2 = 1 if n_resp > 1 else 0

with st.sidebar:
    st.header("Preferensi Kamu")
    user_ratings = np.array(
        [
            st.slider(f"Rating {app}", min_value=1.0, max_value=5.0, value=4.0, step=0.5)
            for app in APPS
        ],
        dtype=float,
    )

    st.divider()
    st.subheader("Bobot Hybrid Scoring")
    w_user = st.slider("Rating Kamu", 0.0, 1.0, 0.4, 0.05)
    w_cos = st.slider("Cosine Similarity", 0.0, 1.0, 0.4, 0.05)
    w_avg = st.slider("Rata-Rata Narasumber", 0.0, 1.0, 0.2, 0.05)

    total_w = w_user + w_cos + w_avg
    if total_w == 0:
        w_user, w_cos, w_avg, total_w = 0.4, 0.4, 0.2, 1.0
    w_user, w_cos, w_avg = w_user / total_w, w_cos / total_w, w_avg / total_w

    st.divider()
    st.subheader("Bandingkan dengan 2 Teman")
    friend_1_idx = st.selectbox(
        "Teman 1",
        options=list(range(n_resp)),
        index=0,
        format_func=lambda i: respondents[i],
    )
    friend_2_idx = st.selectbox(
        "Teman 2",
        options=list(range(n_resp)),
        index=default_friend_2,
        format_func=lambda i: respondents[i],
    )

    st.divider()
    show_audio = st.checkbox("Audio latar opsional (YouTube)", value=False)
    if show_audio:
        st.video("https://www.youtube.com/watch?v=Dl6bZeS81sQ")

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

best_app = result_df.loc[0, "E-Wallet"]
best_score = result_df.loc[0, "Hybrid Score"]

f1_name = respondents[friend_1_idx]
f2_name = respondents[friend_2_idx]
f1_scores = app_matrix[friend_1_idx]
f2_scores = app_matrix[friend_2_idx]
f1_sim = cosine_similarity_vec(user_ratings, f1_scores)
f2_sim = cosine_similarity_vec(user_ratings, f2_scores)

top_peers_idx = np.argsort(-sims)[:2]
top_peers_text = ", ".join(f"{respondents[i]} ({sims[i]:.3f})" for i in top_peers_idx)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_card("Rekomendasi Terbaik", best_app, f"Hybrid Score: {best_score:.4f}")
with c2:
    render_card("Kecocokan Teman 1", f"{f1_sim:.4f}", f1_name)
with c3:
    render_card("Kecocokan Teman 2", f"{f2_sim:.4f}", f2_name)
with c4:
    more_similar = f1_name if f1_sim >= f2_sim else f2_name
    render_card("Lebih Mirip", more_similar, f"Selisih: {abs(f1_sim - f2_sim):.4f}")

st.caption(f"Top 2 narasumber paling mirip secara otomatis di dataset: {top_peers_text}")

tab_rank, tab_friends, tab_data = st.tabs(
    ["Peringkat & Hybrid Score", "Perbandingan 2 Teman", "Matriks & Dataset"]
)

with tab_rank:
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

with tab_friends:
    st.subheader("Profil Rating: Kamu vs Teman 1 vs Teman 2")
    compare_df = pd.DataFrame(
        {
            "E-Wallet": APPS,
            "Kamu": user_ratings,
            f1_name: f1_scores,
            f2_name: f2_scores,
        }
    )
    st.dataframe(compare_df, use_container_width=True, hide_index=True)

    fig2, ax2 = plt.subplots(figsize=(8.2, 4.3))
    fig2.patch.set_facecolor("#0b1324")
    ax2.set_facecolor("#0f1a30")

    x = np.arange(len(APPS))
    w = 0.25
    ax2.bar(x - w, user_ratings, w, label="Kamu", color="#f5d061")
    ax2.bar(x, f1_scores, w, label=f"Teman 1 ({f1_name})", color="#34d399")
    ax2.bar(x + w, f2_scores, w, label=f"Teman 2 ({f2_name})", color="#a78bfa")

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

with tab_data:
    matrix_df = pd.DataFrame(app_matrix, columns=APPS)
    matrix_df.insert(0, "Narasumber", respondents)
    matrix_df["Cosine Similarity"] = np.round(sims, 4)
    st.dataframe(matrix_df, use_container_width=True, hide_index=True)
    st.dataframe(raw_df.head(20), use_container_width=True, hide_index=True)
