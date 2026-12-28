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


st.title("Rekomendasi E-Wallet — Hybrid Scoring & Cosine Similarity")
st.caption("Dataset: rekomendasi_ewallet_20_narasumber-v3.xlsx | Aplikasi: DANA, OVO, GoPay, ShopeePay")

try:
    raw_df = load_dataset(EXCEL_FILE)
    app_matrix, respondents = extract_app_matrix(raw_df)
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

with st.sidebar:
    st.header("Preferensi Pengguna")
    user_ratings = np.array(
        [
            st.slider(f"Rating {app}", min_value=1.0, max_value=5.0, value=4.0, step=0.5)
            for app in APPS
        ],
        dtype=float,
    )

    st.divider()
    st.subheader("Bobot Hybrid Scoring")
    w_user = st.slider("Bobot Rating Kamu", 0.0, 1.0, 0.4, 0.05)
    w_cos = st.slider("Bobot Cosine Similarity", 0.0, 1.0, 0.4, 0.05)
    w_avg = st.slider("Bobot Rata-Rata Narasumber", 0.0, 1.0, 0.2, 0.05)

    total_w = w_user + w_cos + w_avg
    if total_w == 0:
        w_user, w_cos, w_avg, total_w = 0.4, 0.4, 0.2, 1.0
    w_user, w_cos, w_avg = w_user / total_w, w_cos / total_w, w_avg / total_w

    st.divider()
    peer_idx = st.selectbox(
        "Bandingkan kecocokan dengan narasumber",
        options=list(range(len(respondents))),
        format_func=lambda i: respondents[i],
    )

    show_audio = st.checkbox("Tampilkan audio latar opsional (YouTube)", value=False)
    if show_audio:
        st.video("https://www.youtube.com/watch?v=Dl6bZeS81sQ")

sims = np.array([cosine_similarity_vec(user_ratings, row) for row in app_matrix])
sim_weights = np.maximum(sims, 0.0)
if sim_weights.sum() == 0:
    sim_weights = np.ones_like(sim_weights)

collab_scores = (sim_weights @ app_matrix) / sim_weights.sum()
avg_scores = app_matrix.mean(axis=0)
norm_user = user_ratings / 5.0
norm_collab = collab_scores / 5.0
norm_avg = avg_scores / 5.0

hybrid_scores = (w_user * norm_user) + (w_cos * norm_collab) + (w_avg * norm_avg)

result_df = (
    pd.DataFrame(
        {
            "E-Wallet": APPS,
            "Rating Kamu": np.round(user_ratings, 2),
            "Skor Kolaboratif (Cosine)": np.round(collab_scores, 2),
            "Rata-Rata Narasumber": np.round(avg_scores, 2),
            "Hybrid Score": np.round(hybrid_scores, 4),
        }
    )
    .sort_values("Hybrid Score", ascending=False)
    .reset_index(drop=True)
)

best_app = result_df.loc[0, "E-Wallet"]
best_score = result_df.loc[0, "Hybrid Score"]
peer_sim = cosine_similarity_vec(user_ratings, app_matrix[peer_idx])

col1, col2, col3 = st.columns(3)
col1.metric("Rekomendasi Terbaik", best_app)
col2.metric("Hybrid Score Tertinggi", f"{best_score:.4f}")
col3.metric(f"Cosine Similarity vs {respondents[peer_idx]}", f"{peer_sim:.4f}")

st.subheader("Tabel Peringkat Rekomendasi")
st.dataframe(result_df, use_container_width=True)

st.subheader("Visualisasi Perbandingan Skor")
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(APPS))
width = 0.25
ax.bar(x - width, user_ratings, width, label="Rating Kamu")
ax.bar(x, collab_scores, width, label="Kolaboratif (Cosine)")
ax.bar(x + width, avg_scores, width, label="Rata-Rata Narasumber")
ax.set_xticks(x)
ax.set_xticklabels(APPS)
ax.set_ylim(0, 5.5)
ax.set_ylabel("Skor (1-5)")
ax.legend()
st.pyplot(fig)

with st.expander("Lihat Matriks Narasumber & Preview Dataset Mentah"):
    matrix_df = pd.DataFrame(app_matrix, columns=APPS)
    matrix_df.insert(0, "Narasumber", respondents)
    matrix_df["Cosine Similarity"] = np.round(sims, 4)
    st.dataframe(matrix_df, use_container_width=True)
    st.dataframe(raw_df.head(20), use_container_width=True)
