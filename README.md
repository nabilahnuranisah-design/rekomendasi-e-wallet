!pip -q install gradio openpyxl matplotlib

import os
import re
import glob
import time
import tempfile
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt

APPS = ["DANA", "OVO", "GoPay", "ShopeePay"]

YT_SONGS = {
    "Nonaktif (Mute)": None,
    "About You (The 1975) - Instrumental": "https://youtu.be/Dl6bZeS81sQ?is=a_FQuz3Y_oB3yF46",
}

def extract_yt_id(url_or_id):
    if not url_or_id:
        return None
    s = str(url_or_id).strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    m = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})", s)
    return m.group(1) if m else None

def find_excel_file():
    candidates = [
        "rekomendasi_ewallet_20_narasumber-v3.xlsx",
        "/content/rekomendasi_ewallet_20_narasumber-v3.xlsx",
        "/content/rekomendasi_ewallet_20_narasumber_v3.xlsx",
        "/content/drive/MyDrive/rekomendasi_ewallet_20_narasumber-v3.xlsx",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    patterns = [
        "/content/*narasumber*v3*.xlsx",
        "/content/drive/MyDrive/*narasumber*v3*.xlsx",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        "File 'rekomendasi_ewallet_20_narasumber-v3.xlsx' belum ditemukan. "
        "Upload dulu ke panel Files (ikon folder di kiri) atau simpan di MyDrive."
    )

def load_data():
    path = find_excel_file()
    xls = pd.ExcelFile(path)
    sheets = xls.sheet_names

    target_sheet = "Cosine_Nabilah"
    if target_sheet not in sheets:
        if "Cosine_Simulasi" in sheets:
            target_sheet = "Cosine_Simulasi"
        else:
            target_sheet = sheets[0]
        print(f"Warning: 'Cosine_Nabilah' not found. Defaulting to sheet '{target_sheet}' instead.")

    df_cos = pd.read_excel(path, sheet_name=target_sheet)
    narasumber = df_cos.iloc[6:26, [0, 1, 2, 3, 4, 5]].copy()
    narasumber.columns = ["No", "Narasumber", "DANA", "OVO", "GoPay", "ShopeePay"]
    narasumber["No"] = pd.to_numeric(narasumber["No"], errors="coerce")
    narasumber = narasumber.dropna(subset=["No"]).copy()
    for col in APPS:
        narasumber[col] = pd.to_numeric(narasumber[col], errors="coerce").fillna(0.0)

    raw_summary = {}
    try:
        df_raw = pd.read_excel(path, sheet_name="Data_Asli_20")
        raw = df_raw.iloc[2:, [1, 2, 3]].copy()
        raw.columns = ["Aplikasi", "Rating", "Label"]
        raw["Rating"] = pd.to_numeric(raw["Rating"], errors="coerce")
        for app in APPS:
            sub = raw[raw["Aplikasi"] == app]
            top_aspect = sub["Label"].mode().iloc[0] if not sub.empty else "-"
            avg_r = sub["Rating"].mean() if not sub.empty else np.nan
            raw_summary[app] = (avg_r, top_aspect)
    except Exception:
        for app in APPS:
            raw_summary[app] = (np.nan, "-")

    return narasumber.reset_index(drop=True), raw_summary, os.path.basename(path)

NARA_DF, RAW_SUMMARY, LOADED_FILENAME = load_data()

def cosine_vec(a, b):
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)

def compute_narasumber_similarity(user_vec):
    mat = NARA_DF[APPS].to_numpy(dtype=float)
    u = np.asarray(user_vec, dtype=float)
    norm_u = np.linalg.norm(u)
    norm_m = np.linalg.norm(mat, axis=1)
    denom = norm_u * norm_m
    sims = np.where(denom == 0, 0.0, (mat @ u) / np.where(denom == 0, 1.0, denom))

    res = NARA_DF.copy()
    res["Cosine"] = np.round(sims, 4)
    res = res.sort_values("Cosine", ascending=False).reset_index(drop=True)
    return res, sims

def build_score_chart_png(score_df, nama_user, best_app):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(7.6, 3.7), dpi=150)
    bg_card = "#0F172A"
    fig.patch.set_facecolor(bg_card)
    ax.set_facecolor(bg_card)

    ordered = score_df.iloc[::-1].reset_index(drop=True)
    colors = ["#EAB308" if app == best_app else "#334155" for app in ordered["E-Wallet"]]
    edges = ["#FEF08A" if app == best_app else "#64748B" for app in ordered["E-Wallet"]]

    bars = ax.barh(
        ordered["E-Wallet"],
        ordered["Skor_Rekomendasi"],
        color=colors,
        edgecolor=edges,
        linewidth=1.1,
        height=0.55,
    )
    ax.set_xlim(0, 5.7)
    ax.set_xlabel("Skor Rekomendasi Berbobot (Skala 1–5)", color="#E2E8F0", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Perbandingan Skor E-Wallet • {nama_user or 'Pengguna'}",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.tick_params(axis="y", colors="#F8FAFC", labelsize=10.5)
    ax.tick_params(axis="x", colors="#CBD5E1", labelsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.22, color="#94A3B8")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["bottom", "left"]:
        ax.spines[s].set_color("#475569")

    for bar, val, app in zip(bars, ordered["Skor_Rekomendasi"], ordered["E-Wallet"]):
        txt_color = "#FDE047" if app == best_app else "#E2E8F0"
        ax.text(
            val + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            color=txt_color,
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=150, facecolor=bg_card, bbox_inches="tight")
    plt.close(fig)
    return tmp.name

def compare_with_top_nara(user_vec, top_row):
    rows = []
    exact_apps = []
    close_apps = []
    for i, app in enumerate(APPS):
        u = int(user_vec[i])
        n = int(top_row[app])
        diff = abs(u - n)
        if diff == 0:
            exact_apps.append(f"{app} ({u})")
            status = "Sama persis"
        elif diff == 1:
            close_apps.append(f"{app} ({u} vs {n})")
            status = "Selisih 1"
        else:
            status = f"Selisih {diff}"
        rows.append([app, u, n, status])

    df_match = pd.DataFrame(
        rows, columns=["E-Wallet", "Rating_Kamu", f"Rating_{top_row['Narasumber']}", "Status"]
    )
    return exact_apps, close_apps, df_match

def recommend_ewallet(nama_user, dana, ovo, gopay, shopeepay):
    nama_clean = (nama_user or "Pengguna").strip()
    user_vec = np.array([dana, ovo, gopay, shopeepay], dtype=float)
    mat = NARA_DF[APPS].to_numpy(dtype=float)

    res_nara, sims = compute_narasumber_similarity(user_vec)

    weights = sims[:, None]
    if weights.sum() == 0:
        cosine_scores = mat.mean(axis=0)
    else:
        cosine_scores = (mat * weights).sum(axis=0) / weights.sum()

    raw_means = np.array([
        RAW_SUMMARY[a][0] if pd.notna(RAW_SUMMARY[a][0]) else np.nan
        for a in APPS
    ], dtype=float)
    fallback_mean = np.nanmean(raw_means) if not np.all(np.isnan(raw_means)) else 3.0
    norm_review = np.where(np.isnan(raw_means), fallback_mean, raw_means)

    final_scores = (0.55 * user_vec) + (0.35 * cosine_scores) + (0.10 * norm_review)
    rating_boost = np.where(user_vec == 5, 0.08, 0.0)

    max_rating = user_vec.max()
    dana_idx, spay_idx = APPS.index("DANA"), APPS.index("ShopeePay")
    tie_breaker = np.zeros(len(APPS), dtype=float)
    if user_vec[dana_idx] == max_rating and user_vec[spay_idx] == max_rating:
        tie_breaker[spay_idx] += 0.04

    sort_scores = final_scores + rating_boost + tie_breaker

    score_df = pd.DataFrame({
        "E-Wallet": APPS,
        "Rating_Kamu": user_vec.astype(int),
        "Skor_Rekomendasi": np.round(final_scores, 3),
        "Rata2_Ulasan": [round(RAW_SUMMARY[a][0], 2) if pd.notna(RAW_SUMMARY[a][0]) else None for a in APPS],
        "Aspek_Dominan": [RAW_SUMMARY[a][1] for a in APPS],
        "_sort": sort_scores,
    }).sort_values("_sort", ascending=False).drop(columns=["_sort"]).reset_index(drop=True)

    best_app = score_df.loc[0, "E-Wallet"]
    best_score = float(score_df.loc[0, "Skor_Rekomendasi"])
    top_row = res_nara.iloc[0]
    top_nara = top_row["Narasumber"]
    top_sim = float(top_row["Cosine"])

    chart_path = build_score_chart_png(score_df, nama_clean, best_app)
    exact_apps, close_apps, match_df = compare_with_top_nara(user_vec, top_row)

    kpi_html = f"""
    <div class="kpi-grid">
      <div class="kpi-card gold-border">
        <div class="kpi-label">REKOMENDASI UTAMA</div>
        <div class="kpi-value gold-text">{best_app}</div>
        <div class="kpi-sub">Untuk {nama_clean}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">SKOR BERBOBOT</div>
        <div class="kpi-value">{best_score:.3f}</div>
        <div class="kpi-sub">Rating + Cosine + Ulasan</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">NARASUMBER MIRIP</div>
        <div class="kpi-value">{top_nara}</div>
        <div class="kpi-sub">Cocok {top_sim*100:.1f}% ({top_sim:.4f})</div>
      </div>
    </div>
    """

    exact_txt = f"Sama persis di: <b>{', '.join(exact_apps)}</b>" if exact_apps else "Belum ada angka yang sama persis"
    close_txt = f" • Selisih 1 di: <b>{', '.join(close_apps)}</b>" if close_apps else ""

    match_html = f"""
    <div class="ornament-note">
      <span class="pill">✦ Kecocokan Profil</span>
      <span class="pill">✦ Sumber: {LOADED_FILENAME}</span>
      <span class="pill">✦ Aspek {best_app}: {RAW_SUMMARY[best_app][1]}</span>
      <p>
        Rating <b>{nama_clean}</b> paling mirip dengan <b>{top_nara}</b> ({top_sim*100:.1f}%).<br>
        {exact_txt}{close_txt}.
      </p>
    </div>
    """

    top5_cols = ["Narasumber", "Cosine", "DANA", "OVO", "GoPay", "ShopeePay"]
    return kpi_html, chart_path, match_html, match_df, score_df, res_nara[top5_cols].head(5)

def reset_profile():
    return "Nabilah", 5, 4, 3, 5

def build_friends_chart_png(n1, v1, n2, v2, pct):
    plt.ioff()
    fig, ax = plt.subplots(figsize=(7.6, 3.5), dpi=150)
    bg_card = "#0F172A"
    fig.patch.set_facecolor(bg_card)
    ax.set_facecolor(bg_card)

    x = np.arange(len(APPS))
    w = 0.35
    b1 = ax.bar(x - w/2, v1, width=w, label=n1, color="#EAB308", edgecolor="#FEF08A")
    b2 = ax.bar(x + w/2, v2, width=w, label=n2, color="#38BDF8", edgecolor="#BAE6FD")

    ax.set_ylim(0, 5.9)
    ax.set_xticks(x)
    ax.set_xticklabels(APPS, color="#F8FAFC", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Rating (1–5)", color="#E2E8F0", fontsize=10)
    ax.set_title(
        f"Perbandingan Rating: {n1} vs {n2} (Kecocokan {pct:.1f}%)",
        color="#F8FAFC",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.tick_params(axis="y", colors="#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.22, color="#94A3B8")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["bottom", "left"]:
        ax.spines[s].set_color("#475569")

    leg = ax.legend(facecolor="#162033", edgecolor="#475569")
    for text in leg.get_texts():
        text.set_color("#F8FAFC")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                h + 0.12,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color="#F8FAFC",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.tight_layout()
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(tmp.name, dpi=150, facecolor=bg_card, bbox_inches="tight")
    plt.close(fig)
    return tmp.name

def compare_two_friends(n1, d1, o1, g1, s1, n2, d2, o2, g2, s2):
    name1 = (n1 or "Teman 1").strip()
    name2 = (n2 or "Teman 2").strip()
    v1 = [d1, o1, g1, s1]
    v2 = [d2, o2, g2, s2]

    sim = cosine_vec(v1, v2)
    pct = sim * 100

    res1, _ = compute_narasumber_similarity(v1)
    res2, _ = compute_narasumber_similarity(v2)
    top1 = f"{res1.loc[0, 'Narasumber']} ({res1.loc[0, 'Cosine']*100:.1f}%)"
    top2 = f"{res2.loc[0, 'Narasumber']} ({res2.loc[0, 'Cosine']*100:.1f}%)"

    if pct >= 95:
        label_match = "Sangat Cocok (Selera Hampir Identik)"
    elif pct >= 80:
        label_match = "Cocok (Pola Preferensi Searah)"
    else:
        label_match = "Cukup Berbeda"

    kpi_html = f"""
    <div class="kpi-grid">
      <div class="kpi-card gold-border">
        <div class="kpi-label">KECOCOKAN ANTAR-TEMAN</div>
        <div class="kpi-value gold-text">{pct:.1f}%</div>
        <div class="kpi-sub">Cosine: {sim:.4f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">STATUS</div>
        <div class="kpi-value" style="font-size:16px;">{label_match}</div>
        <div class="kpi-sub">{name1} vs {name2}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MIRIP NARASUMBER</div>
        <div class="kpi-value" style="font-size:14px;">{name1}: {top1}</div>
        <div class="kpi-sub">{name2}: {top2}</div>
      </div>
    </div>
    """

    rows = []
    exact = []
    for app, a, b in zip(APPS, v1, v2):
        diff = abs(int(a) - int(b))
        if diff == 0:
            exact.append(app)
            status = "Sama persis"
        else:
            status = f"Selisih {diff}"
        rows.append([app, int(a), int(b), status])

    df_comp = pd.DataFrame(rows, columns=["E-Wallet", f"Rating_{name1}", f"Rating_{name2}", "Status"]
    )
    chart_path = build_friends_chart_png(name1, v1, name2, v2, pct)

    note_txt = (
        f"Sama persis di: <b>{', '.join(exact)}</b>."
        if exact else "Tidak ada rating yang angkanya sama persis, namun arah polanya diukur oleh Cosine Similarity."
    )
    note_html = f"""
    <div class="ornament-note">
      <span class="pill">✦ Vector vs Vector</span>
      <p><b>{name1}</b> dan <b>{name2}</b> memiliki kecocokan <b>{pct:.1f}%</b>. {note_txt}</p>
    </div>
    """
    return kpi_html, chart_path, note_html, df_comp

def render_yt_player(song_choice, auto_play=True):
    raw = YT_SONGS.get(song_choice)
    vid = extract_yt_id(raw)
    if not vid:
        return ""
    ap = 1 if auto_play else 0
    nonce = int(time.time())
    return (
        f'<div style="border-radius:12px;overflow:hidden;border:1px solid rgba(234,179,8,0.35);">'
        f'<iframe width="100%" height="190" style="border:0;display:block;" '
        f'src="https://www.youtube.com/embed/{vid}?autoplay={ap}&rel=0&t={nonce}" '
        f'allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" '
        f'allowfullscreen></iframe>'
        f'</div>'
    )

CUSTOM_CSS = """
:root {
  --bg-main: #060A13;
  --bg-card: #0F172A;
  --bg-soft: #162033;
  --gold: #EAB308;
  --gold-soft: #FDE047;
  --text-main: #F8FAFC;
  --text-muted: #CBD5E1;
  --border-subtle: rgba(234, 179, 8, 0.35);
}

body, .gradio-container, gradio-app {
  background: radial-gradient(circle at top right, #132238 0%, #060A13 55%) !important;
  color: var(--text-main) !important;
}

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding-top: 16px !important;
}

.hero-banner {
  background: linear-gradient(135deg, #0D1629 0%, #17253D 65%, #1E293B 100%);
  border: 1px solid var(--border-subtle);
  border-radius: 18px;
  padding: 22px 26px;
  margin-bottom: 14px;
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45);
}
.hero-badge {
  display: inline-block;
  font-size: 11px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--gold-soft);
  background: rgba(234, 179, 8, 0.14);
  border: 1px solid rgba(234, 179, 8, 0.45);
  padding: 4px 10px;
  border-radius: 999px;
  margin-bottom: 8px;
}
.hero-banner h1 { margin: 0 0 6px 0; font-size: 26px; color: #FFFFFF !important; }
.hero-banner p { margin: 0; color: var(--text-muted) !important; font-size: 14px; }
.gold-text { color: var(--gold-soft) !important; }

.panel-card {
  background: var(--bg-card) !important;
  border: 1px solid rgba(148, 163, 184, 0.22) !important;
  border-radius: 16px !important;
  padding: 16px !important;
}

label, .gr-prose, .gr-prose p, .gr-prose h3, button {
  color: var(--text-main) !important;
}
button[role="tab"] {
  background: #0F172A !important;
  color: #CBD5E1 !important;
  border-radius: 10px 10px 0 0 !important;
}
button[role="tab"][aria-selected="true"] {
  background: #1E293B !important;
  color: #FDE047 !important;
  border-bottom: 2px solid #EAB308 !important;
}

input[type="text"], textarea {
  background: var(--bg-soft) !important;
  color: #FFFFFF !important;
  -webkit-text-fill-color: #FFFFFF !important;
  border: 1px solid rgba(234, 179, 8, 0.45) !important;
  border-radius: 10px !important;
}
input[type="range"] { accent-color: var(--gold) !important; }

.panel-card label span,
.panel-card [data-testid="block-label"],
.panel-card [data-testid="block-label"] span {
  background: #0F172A !important;
  color: #F8FAFC !important;
  -webkit-text-fill-color: #F8FAFC !important;
  opacity: 1 !important;
}

button.primary, .gr-button-primary {
  background: linear-gradient(135deg, #CA8A04, #FACC15) !important;
  color: #090D16 !important;
  -webkit-text-fill-color: #090D16 !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 12px !important;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 12px;
}
.kpi-card {
  background: var(--bg-soft);
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 14px;
  padding: 12px 14px;
}
.kpi-card.gold-border { border-color: var(--gold); }
.kpi-label { font-size: 11px; color: #94A3B8; letter-spacing: 0.06em; }
.kpi-value { font-size: 20px; font-weight: 800; color: #FFFFFF; margin-top: 2px; }
.kpi-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }

.ornament-note {
  background: rgba(15, 23, 42, 0.85);
  border-left: 3px solid var(--gold);
  border-radius: 12px;
  padding: 12px 14px;
  margin-top: 10px;
}
.ornament-note p { margin: 8px 0 0 0; font-size: 13px; color: var(--text-muted) !important; }
.pill {
  display: inline-block;
  font-size: 11.5px;
  color: var(--gold-soft);
  background: rgba(234, 179, 8, 0.12);
  border: 1px solid rgba(234, 179, 8, 0.35);
  border-radius: 999px;
  padding: 3px 10px;
  margin-right: 6px;
  margin-bottom: 4px;
}

table, thead, tbody, tr, th, td {
  background: #0F172A !important;
  color: #F8FAFC !important;
  -webkit-text-fill-color: #F8FAFC !important;
  border-color: rgba(148, 163, 184, 0.25) !important;
}
th { background: #1E293B !important; color: #FDE047 !important; -webkit-text-fill-color: #FDE047 !important; }

.footer-ornament {
  margin-top: 16px;
  text-align: center;
  font-size: 12px;
  color: #94A3B8;
  border-top: 1px dashed rgba(234, 179, 8, 0.3);
  padding-top: 12px;
}

@media (prefers-color-scheme: light) {
  body, .gradio-container, gradio-app {
    background: #F4F6FA !important;
    color: #0F172A !important;
  }
  .hero-banner {
    background: linear-gradient(135deg, #FFFFFF 0%, #EEF2F7 100%);
    border: 1px solid #CBD5E1;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
  }
  .hero-badge {
    background: #F1F5F9;
    border-color: #94A3B8;
    color: #334155;
  }
  .hero-banner h1 { color: #0F172A !important; }
  .hero-banner p { color: #475569 !important; }
  .gold-text { color: #92400E !important; background: transparent !important; }

  .panel-card {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
  }
  label, .gr-prose, .gr-prose p, .gr-prose h3, button {
    color: #0F172A !important;
    background: transparent !important;
  }
  button[role="tab"] {
    background: #E2E8F0 !important;
    color: #334155 !important;
  }
  button[role="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    color: #0F172A !important;
    border-bottom: 2px solid #B45309 !important;
  }

  input[type="text"], textarea {
    background: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    border: 1px solid #94A3B8 !important;
  }
  .panel-card label span,
  .panel-card [data-testid="block-label"],
  .panel-card [data-testid="block-label"] span {
    background: transparent !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
  }

  .kpi-card {
    background: #F8FAFC;
    border-color: #CBD5E1;
  }
  .kpi-card.gold-border { border-color: #B45309; }
  .kpi-label { color: #475569; background: transparent !important; }
  .kpi-value { color: #0F172A; background: transparent !important; }
  .kpi-sub { color: #475569; background: transparent !important; }

  .ornament-note {
    background: #F8FAFC;
    border-left-color: #B45309;
  }
  .ornament-note p { color: #334155 !important; background: transparent !important; }
  .pill {
    background: #E2E8F0;
    border-color: #94A3B8;
    color: #0F172A;
  }

  table, thead, tbody, tr, th, td {
    background: #FFFFFF !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    border-color: #CBD5E1 !important;
  }
  th {
    background: #E2E8F0 !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
  }
  .footer-ornament { color: #475569; border-top-color: #CBD5E1; }
}
"""

with gr.Blocks(title="Rekomendasi E-Wallet • Cosine Similarity", css=CUSTOM_CSS) as demo:
    gr.HTML("""
    <div class="hero-banner">
      <div class="hero-badge">✦ Sistem Pendukung Keputusan • Data Analytics</div>
      <h1>Rekomendasi <span class="gold-text">E-Wallet</span> Berbasis Preferensi</h1>
      <p>Cosine Similarity • Rekomendasi Narasumber &amp; Uji Kecocokan Antar-Teman</p>
    </div>
    """)

    with gr.Accordion("♪ Musik Latar (YouTube)", open=False):
        song_picker = gr.Dropdown(
            choices=list(YT_SONGS.keys()),
            value="Nonaktif (Mute)",
            label="Pilih Lagu",
        )
        btn_play_about_you = gr.Button("▶ Putar About You (Instrumental)", variant="secondary")
        yt_player_out = gr.HTML(value="")

    with gr.Tabs():
        with gr.Tab("1. Rekomendasi & Kecocokan Narasumber"):
            with gr.Row():
                with gr.Column(scale=1, elem_classes=["panel-card"]):
                    gr.Markdown("### Input Preferensi Kamu")
                    nama_input = gr.Textbox(label="Nama Pengguna", value="Nabilah")
                    dana_s = gr.Slider(1, 5, value=5, step=1, label="Rating DANA")
                    ovo_s = gr.Slider(1, 5, value=4, step=1, label="Rating OVO")
                    gopay_s = gr.Slider(1, 5, value=3, step=1, label="Rating GoPay")
                    shopeepay_s = gr.Slider(1, 5, value=5, step=1, label="Rating ShopeePay")
                    with gr.Row():
                        btn_hitung = gr.Button("Hitung Rekomendasi", variant="primary")
                        btn_reset = gr.Button("Reset Nabilah", variant="secondary")

                with gr.Column(scale=2, elem_classes=["panel-card"]):
                    gr.Markdown("### Ringkasan & Grafik")
                    kpi_out = gr.HTML()
                    chart_out = gr.Image(label="Grafik Skor Rekomendasi", type="filepath", interactive=False)
                    match_out = gr.HTML()

            with gr.Row():
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### Rating Kamu vs Narasumber Paling Mirip")
                    match_table = gr.Dataframe(interactive=False, wrap=True)
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### Peringkat E-Wallet & Konteks Ulasan")
                    score_table = gr.Dataframe(interactive=False, wrap=True)
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### Top 5 Narasumber Paling Mirip")
                    nara_table = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("2. Kecocokan 2 Teman"):
            with gr.Row():
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### Profil Teman 1")
                    n1_in = gr.Textbox(label="Nama Teman 1", value="Nabilah")
                    d1_s = gr.Slider(1, 5, value=5, step=1, label="DANA (Teman 1)")
                    o1_s = gr.Slider(1, 5, value=4, step=1, label="OVO (Teman 1)")
                    g1_s = gr.Slider(1, 5, value=3, step=1, label="GoPay (Teman 1)")
                    s1_s = gr.Slider(1, 5, value=5, step=1, label="ShopeePay (Teman 1)")

                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### Profil Teman 2")
                    n2_in = gr.Textbox(label="Nama Teman 2", value="Teman Kamu")
                    d2_s = gr.Slider(1, 5, value=4, step=1, label="DANA (Teman 2)")
                    o2_s = gr.Slider(1, 5, value=3, step=1, label="OVO (Teman 2)")
                    g2_s = gr.Slider(1, 5, value=2, step=1, label="GoPay (Teman 2)")
                    s2_s = gr.Slider(1, 5, value=4, step=1, label="ShopeePay (Teman 2)")

            btn_teman = gr.Button("Cek Kecocokan 2 Teman", variant="primary")

            with gr.Row():
                with gr.Column(scale=2, elem_classes=["panel-card"]):
                    f_kpi = gr.HTML()
                    f_chart = gr.Image(label="Grafik Perbandingan 2 Teman", type="filepath", interactive=False)
                    f_note = gr.HTML()
                with gr.Column(scale=1, elem_classes=["panel-card"]):
                    gr.Markdown("### Selisih per E-Wallet")
                    f_table = gr.Dataframe(interactive=False, wrap=True)

    gr.HTML("""
    <div class="footer-ornament">
      ✦ Cosine Similarity Demo • Midnight &amp; Gold Edition • File aktif: v3 ✦
    </div>
    """)

    def on_song_change(choice):
        return render_yt_player(choice, auto_play=(choice != "Nonaktif (Mute)"))

    def play_about_you():
        label = "About You (The 1975) - Instrumental"
        return label, render_yt_player(label, auto_play=True)

    song_picker.change(on_song_change, inputs=song_picker, outputs=yt_player_out)
    btn_play_about_you.click(play_about_you, outputs=[song_picker, yt_player_out])

    t1_inputs = [nama_input, dana_s, ovo_s, gopay_s, shopeepay_s]
    t1_outputs = [kpi_out, chart_out, match_out, match_table, score_table, nara_table]
    btn_hitung.click(recommend_ewallet, inputs=t1_inputs, outputs=t1_outputs)
    btn_reset.click(reset_profile, outputs=t1_inputs).then(recommend_ewallet, inputs=t1_inputs, outputs=t1_outputs)

    t2_inputs = [n1_in, d1_s, o1_s, g1_s, s1_s, n2_in, d2_s, o2_s, g2_s, s2_s]
    t2_outputs = [f_kpi, f_chart, f_note, f_table]
    btn_teman.click(compare_two_friends, inputs=t2_inputs, outputs=t2_outputs)

    demo.load(recommend_ewallet, inputs=t1_inputs, outputs=t1_outputs)
    demo.load(compare_two_friends, inputs=t2_inputs, outputs=t2_outputs)

demo.launch(share=True, debug=True, show_error=True)
