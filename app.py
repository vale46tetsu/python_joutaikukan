
# -*- coding: utf-8 -*-
"""
Platonov型ピリオダイゼーション × 状態空間モデル 可視化ツール（週次）
- Streamlit 単一ファイル実装（matplotlibのみ使用）
- MVP: 年サイクル雛形生成 / 段階テンプレ / 週次編集 / 状態更新 / 可視化 / CSV出力
"""

from __future__ import annotations

import io
import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ==============================
# 定数・既定値
# ==============================

PHASES_ORDER = ["開始", "基礎", "専門", "最高成績準備", "最大発揮", "維持", "漸減", "終了"]

DEFAULTS = {
    "total_weeks": 16,
    "year_type": "通常年",  # ["Olympic", "Worlds", "通常年"]
    "cycles_count": 4,     # 通常年は 4–7 を想定（UIで変更可）
    "phase_weeks": {"開始": 2, "基礎": 4, "専門": 4, "最高成績準備": 2, "最大発揮": 2, "維持": 1, "漸減": 1, "終了": 0},
    "matches": [{"week": 12, "importance": 1.0}],
    # モデル係数（手触り優先）
    "phi_F": 0.86,
    "phi_D": 0.50,
    "b_F": 0.4,
    "b_D": 0.8,
    "alpha": 0.1,
    "beta": 2.0,
    "gamma": 0.2,
    "c0": 50.0,
    "cF": 1.2,
    "cD": 1.8,
    "taper_enable": True,
    "taper_rate": 0.3,
    "taper_k_weeks": 2,
    "w_acute": 1,
    "w_chronic": 4,
    "sess_default": 6,
    "sess_maxprep": 11,
    "var_coef": 0.1,
    "variation_seed": 42,
}

# フェーズ毎の基準 vol/int/sess（雛形用）
PHASE_BASE = {
    "開始": {"vol": 60.0, "int": 3.0, "sess": 6},
    "基礎": {"vol": 80.0, "int": 4.0, "sess": 6},
    "専門": {"vol": 70.0, "int": 6.0, "sess": 7},
    "最高成績準備": {"vol": 55.0, "int": 7.0, "sess": 11},  # 10-12 推奨
    "最大発揮": {"vol": 70.0, "int": 7.0, "sess": 8},        # 初期高→逓減（後で補正）
    "維持": {"vol": 40.0, "int": 6.0, "sess": 6},
    "漸減": {"vol": 30.0, "int": 4.0, "sess": 5},
    "終了": {"vol": 20.0, "int": 3.0, "sess": 4},
}

# ==============================
# ユーティリティ
# ==============================

def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))

def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b not in (0.0, 0) else float("nan")

def _normalized_counts(base: Dict[str, int], total: int) -> Dict[str, int]:
    """比率を保ちながら合計が total になるよう整数週数を再配分"""
    if total <= 0:
        return {k: 0 for k in PHASES_ORDER}
    base_vec = np.array([max(0, int(base.get(p, 0))) for p in PHASES_ORDER], dtype=float)
    if base_vec.sum() <= 0:
        # すべて0なら均等割
        base_vec = np.ones_like(base_vec)
    ratio = base_vec / base_vec.sum()
    raw = ratio * total
    # 最大誤差1週以内になるよう四捨五入＋端数調整
    counts = np.floor(raw).astype(int)
    remain = total - counts.sum()
    if remain > 0:
        # 端数の大きい順に+1
        frac = raw - np.floor(raw)
        idx = np.argsort(-frac)[:remain]
        counts[idx] += 1
    return {p: int(c) for p, c in zip(PHASES_ORDER, counts)}

# ==============================
# 雛形生成
# ==============================

def make_year_plan(
    total_weeks: int,
    cycles_count: int,
    phase_weeks_total: Dict[str, int],
    var_coef: float = 0.0,
    sess_default: int = 6,
    sess_maxprep: int = 11,
    variation_seed: int = 42,
) -> pd.DataFrame:
    """
    年タイプとサイクル数に基づき、各サイクルでフェーズ配分を比例配分して週次雛形を作る。
    - 各サイクルは均等な長さ（端数は後方サイクルに加算）
    - フェーズ順は固定（PHASES_ORDER）
    - var_coef に応じて vol/int に微小変動（単調性回避）
    """
    total_weeks = int(total_weeks)
    cycles_count = max(1, int(cycles_count))
    rs = np.random.RandomState(variation_seed)

    # 各サイクルの長さを均等割
    base_len = total_weeks // cycles_count
    lengths = [base_len] * cycles_count
    for i in range(total_weeks - base_len * cycles_count):
        lengths[-(i + 1)] += 1  # 後ろから端数を配る

    records = []
    week_num = 1

    # 総フェーズ比から、各サイクル内のフェーズ配分を比例配分
    for cycle_idx, cyc_len in enumerate(lengths, start=1):
        alloc = _normalized_counts(phase_weeks_total, cyc_len)

        for phase in PHASES_ORDER:
            n_weeks = int(alloc.get(phase, 0))
            if n_weeks <= 0:
                continue

            # 基準値
            base = PHASE_BASE.get(phase, {"vol": 50.0, "int": 5.0, "sess": sess_default})
            base_vol = float(base["vol"])
            base_int = float(base["int"])
            base_sess = int(base.get("sess", sess_default))

            # 「最大発揮」フェーズは初期高→逓減の傾斜を付与
            if phase == "最大発揮" and n_weeks > 1:
                start_vol = base_vol * 1.1
                end_vol = base_vol * 0.8
                vol_series = np.linspace(start_vol, end_vol, n_weeks)
            else:
                vol_series = np.full(n_weeks, base_vol, dtype=float)

            # 週ごとに記録作成
            for i in range(n_weeks):
                vol = float(vol_series[i])
                intensity = float(base_int)
                sess = int(base_sess if phase != "最高成績準備" else max(sess_maxprep, base_sess))

                # 刺激の多様性（微小変動）
                if var_coef > 0.0:
                    vol *= (1.0 + var_coef * (rs.rand() - 0.5) * 2.0)
                    intensity *= (1.0 + 0.5 * var_coef * (rs.rand() - 0.5) * 2.0)

                records.append({
                    "week": week_num,
                    "cycle": cycle_idx,
                    "phase": phase,
                    "vol": round(max(0.0, vol), 3),
                    "int": round(_clamp(intensity, 1.0, 10.0), 3),
                    "sess": int(max(1, sess)),
                    "match_flag": 0,
                    "match_importance": 0.0,
                })
                week_num += 1

    df = pd.DataFrame(records)
    return df

# ==============================
# 計算ロジック
# ==============================

def compute_load(df: pd.DataFrame, alpha: float, beta: float, delta: float, sess_baseline: int) -> pd.DataFrame:
    """load = vol * (1 + alpha * int^beta) * (1 + delta * (sess - baseline))"""
    out = df.copy()
    int_term = (1.0 + alpha * np.power(out["int"].astype(float), beta))
    sess_term = (1.0 + delta * (out["sess"].astype(float) - float(sess_baseline)))
    out["load"] = out["vol"].astype(float) * int_term * sess_term
    return out

def apply_taper(
    df: pd.DataFrame,
    enable: bool,
    taper_rate: float,
    k_weeks: int,
) -> pd.DataFrame:
    """
    試合直前 k 週の vol を (1 - τ) 倍。
    loadは再計算される前提（本関数では vol のみ変更）。
    """
    out = df.copy()
    if not enable or k_weeks <= 0 or taper_rate <= 0:
        return out

    match_weeks = sorted(out.loc[out["match_flag"] == 1, "week"].tolist())
    if not match_weeks:
        return out

    match_weeks = [int(w) for w in match_weeks]
    k_weeks = int(k_weeks)
    rate = _clamp(taper_rate, 0.0, 0.9)

    for mw in match_weeks:
        start = max(1, mw - k_weeks)
        end = mw - 1
        mask = (out["week"] >= start) & (out["week"] <= end)
        out.loc[mask, "vol"] = out.loc[mask, "vol"] * (1.0 - rate)

    return out

def compute_state_series(
    df: pd.DataFrame,
    phi_F: float,
    phi_D: float,
    b_F: float,
    b_D: float,
    gamma: float,
    c0: float,
    cF: float,
    cD: float,
) -> pd.DataFrame:
    """一次元前進更新で F, D, y を算出"""
    out = df.copy()
    n = len(out)
    F = np.zeros(n, dtype=float)
    D = np.zeros(n, dtype=float)
    y = np.zeros(n, dtype=float)

    for t in range(n):
        if t == 0:
            F_prev, D_prev = 0.0, 0.0
        else:
            F_prev, D_prev = F[t-1], D[t-1]

        load_t = float(out.iloc[t]["load"] if "load" in out.columns else 0.0)
        int_t = float(out.iloc[t]["int"])

        F[t] = phi_F * F_prev + b_F * load_t
        D[t] = phi_D * D_prev + b_D * load_t * (1.0 + gamma * int_t)
        y[t] = c0 + cF * F[t] - cD * D[t]

    out["F"] = F
    out["D"] = D
    out["y"] = y
    return out

def compute_acwr(df: pd.DataFrame, w_acute: int, w_chronic: int) -> pd.DataFrame:
    out = df.copy()
    w_a = max(1, int(w_acute))
    w_c = max(w_a, int(w_chronic))  # 慢性は急性以上に
    out["acute"] = out["load"].rolling(window=w_a, min_periods=1).mean()
    out["chronic"] = out["load"].rolling(window=w_c, min_periods=1).mean()
    out["acwr"] = out.apply(lambda r: _safe_div(r["acute"], r["chronic"]) if r["chronic"] > 0 else float("nan"), axis=1)
    return out

# ==============================
# 可視化
# ==============================

def plot_timeseries(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["week"], df["F"], label="Fitness (F)")
    ax.plot(df["week"], df["D"], label="Fatigue (D)")
    ax.plot(df["week"], df["y"], label="準備度 (y)")

    # 試合週のマーカー
    match_weeks = df.loc[df["match_flag"] == 1, "week"].tolist()
    match_y = df.loc[df["match_flag"] == 1, "y"].tolist()
    if match_weeks:
        ax.scatter(match_weeks, match_y, marker="*", s=120, label="試合週")

    ax.set_xlabel("週")
    ax.set_ylabel("スコア")
    ax.set_title("F / D / 準備度 (y) 時系列")
    ax.legend()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    return fig

def plot_acwr(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df["week"], df["acwr"], label="ACWR")
    # 危険域の線（例：1.5）※色指定はしない（デフォルト）
    ax.axhline(1.5, linestyle="--", linewidth=1.0)
    ax.set_xlabel("週")
    ax.set_ylabel("ACWR")
    ax.set_title("ACWR 時系列")
    ax.legend()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    return fig

# ==============================
# CSV I/O
# ==============================

REQUIRED_COLS = ["week", "phase", "vol", "int", "sess", "match_flag", "match_importance"]

def export_csv(df: pd.DataFrame) -> bytes:
    cols = list(dict.fromkeys(REQUIRED_COLS + ["load", "F", "D", "y", "acwr"]))
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")

# ==============================
# UI
# ==============================

def sidebar_controls():
    st.sidebar.header("設定")
    year_type = st.sidebar.selectbox("年タイプ", ["Olympic", "Worlds", "通常年"], index=2)

    # 年タイプに応じたデフォのサイクル数
    if year_type == "Olympic":
        default_cycles = 2
    elif year_type == "Worlds":
        default_cycles = 3
    else:
        default_cycles = DEFAULTS["cycles_count"]

    total_weeks = st.sidebar.number_input("総週数", min_value=4, max_value=104, value=DEFAULTS["total_weeks"], step=1)
    cycles_count = st.sidebar.slider("サイクル数（年内）", min_value=1, max_value=8, value=default_cycles, step=1)

    st.sidebar.subheader("段階（フェーズ）週数の目安")
    cols = st.sidebar.columns(2)
    phase_weeks = {}
    defaults = DEFAULTS["phase_weeks"].copy()
    for idx, ph in enumerate(PHASES_ORDER):
        col = cols[idx % 2]
        phase_weeks[ph] = col.number_input(f"{ph}", min_value=0, max_value=total_weeks, value=int(defaults.get(ph, 0)), step=1)

    st.sidebar.subheader("モデル係数")
    phi_F = st.sidebar.slider("φ_F（Fの減衰）", 0.0, 1.0, float(DEFAULTS["phi_F"]))
    phi_D = st.sidebar.slider("φ_D（Dの減衰）", 0.0, 1.0, float(DEFAULTS["phi_D"]))
    b_F = st.sidebar.number_input("b_F（Fへの感度）", 0.0, 10.0, float(DEFAULTS["b_F"]), step=0.1)
    b_D = st.sidebar.number_input("b_D（Dへの感度）", 0.0, 10.0, float(DEFAULTS["b_D"]), step=0.1)
    alpha = st.sidebar.number_input("α（強度指数の重み）", 0.0, 10.0, float(DEFAULTS["alpha"]), step=0.05)
    beta = st.sidebar.number_input("β（強度の凸感度）", 0.0, 10.0, float(DEFAULTS["beta"]), step=0.1)
    gamma = st.sidebar.number_input("γ（強度の疲労寄与）", 0.0, 10.0, float(DEFAULTS["gamma"]), step=0.05)
    c0 = st.sidebar.number_input("c0（定数項）", -1000.0, 1000.0, float(DEFAULTS["c0"]), step=1.0)
    cF = st.sidebar.number_input("cF（Fの寄与）", 0.0, 10.0, float(DEFAULTS["cF"]), step=0.1)
    cD = st.sidebar.number_input("cD（Dの寄与）", 0.0, 10.0, float(DEFAULTS["cD"]), step=0.1)

    st.sidebar.subheader("テーパ / 多様性")
    taper_enable = st.sidebar.checkbox("テーパを適用（試合直前の量を下げる）", value=DEFAULTS["taper_enable"])
    taper_rate = st.sidebar.slider("テーパ率 τ", 0.0, 0.9, float(DEFAULTS["taper_rate"]))
    taper_k = st.sidebar.slider("直前 k 週", 0, 6, int(DEFAULTS["taper_k_weeks"]))
    var_coef = st.sidebar.slider("刺激多様性（0〜0.5）", 0.0, 0.5, float(DEFAULTS["var_coef"]))
    variation_seed = st.sidebar.number_input("多様性シード", min_value=0, max_value=10_000, value=int(DEFAULTS["variation_seed"]), step=1)

    st.sidebar.subheader("ACWR 設定")
    w_acute = st.sidebar.slider("急性（週）", 1, 4, int(DEFAULTS["w_acute"]))
    w_chronic = st.sidebar.slider("慢性（週）", 2, 12, int(DEFAULTS["w_chronic"]))

    st.sidebar.subheader("セッション/週")
    sess_default = st.sidebar.slider("基準セッション/週", 1, 14, int(DEFAULTS["sess_default"]))
    sess_maxprep = st.sidebar.slider("最高成績準備のセッション/週", 6, 14, int(DEFAULTS["sess_maxprep"]))

    params = dict(
        year_type=year_type,
        total_weeks=int(total_weeks),
        cycles_count=int(cycles_count),
        phase_weeks=phase_weeks,
        phi_F=float(phi_F),
        phi_D=float(phi_D),
        b_F=float(b_F),
        b_D=float(b_D),
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        c0=float(c0),
        cF=float(cF),
        cD=float(cD),
        taper_enable=bool(taper_enable),
        taper_rate=float(taper_rate),
        taper_k=int(taper_k),
        var_coef=float(var_coef),
        variation_seed=int(variation_seed),
        w_acute=int(w_acute),
        w_chronic=int(w_chronic),
        sess_default=int(sess_default),
        sess_maxprep=int(sess_maxprep),
    )
    return params

def main():
    st.set_page_config(page_title="Platonov × 状態空間モデル", layout="wide")
    st.title("Platonov型ピリオダイゼーション × 状態空間モデル（週次MVP）")

    st.markdown(
        "左のサイドバーで**年タイプ・サイクル数・フェーズ週数・モデル係数**を設定し、"
        "「雛形を生成」→ 表を編集 → 「計算する」で **F / D / y / ACWR** を表示します。"
    )

    params = sidebar_controls()

    # 初期〜基礎段階でシングルサイクル警告
    if params["cycles_count"] == 1 and (params["phase_weeks"].get("開始", 0) > 0 or params["phase_weeks"].get("基礎", 0) > 0):
        st.warning("⚠ 初期〜基礎段階での **単一サイクル**運用は推奨されません。サイクル数を増やすか、配分を見直してください。")

    # 雛形生成
    st.subheader("1) 雛形の生成")
    col1, col2 = st.columns([1, 2])
    with col1:
        gen = st.button("雛形を生成", type="primary", use_container_width=True)
        uploaded = st.file_uploader("CSVインポート（任意）", type=["csv"], help="列: week, phase, vol, int, sess, match_flag, match_importance")

    # セッション状態に保存
    if "df_plan" not in st.session_state:
        st.session_state["df_plan"] = make_year_plan(
            total_weeks=params["total_weeks"],
            cycles_count=params["cycles_count"],
            phase_weeks_total=_normalized_counts(params["phase_weeks"], params["total_weeks"]),
            var_coef=params["var_coef"],
            sess_default=params["sess_default"],
            sess_maxprep=params["sess_maxprep"],
            variation_seed=params["variation_seed"],
        )

    # 生成ボタンで置き換え
    if gen:
        st.session_state["df_plan"] = make_year_plan(
            total_weeks=params["total_weeks"],
            cycles_count=params["cycles_count"],
            phase_weeks_total=_normalized_counts(params["phase_weeks"], params["total_weeks"]),
            var_coef=params["var_coef"],
            sess_default=params["sess_default"],
            sess_maxprep=params["sess_maxprep"],
            variation_seed=params["variation_seed"],
        )

    # CSVインポート
    if uploaded is not None:
        try:
            imp = pd.read_csv(uploaded)
            missing = [c for c in REQUIRED_COLS if c not in imp.columns]
            if missing:
                st.error(f"CSV列が足りません: {missing}")
            else:
                # week順に並び替え、型を整える
                imp = imp.sort_values("week").reset_index(drop=True)
                for c in ["week", "sess", "match_flag"]:
                    imp[c] = imp[c].astype(int)
                for c in ["vol", "int", "match_importance"]:
                    imp[c] = imp[c].astype(float)
                st.session_state["df_plan"] = imp[REQUIRED_COLS].copy()
                st.success("CSVを読み込みました。")
        except Exception as e:
            st.exception(e)

    df_plan = st.session_state["df_plan"].copy()

    with col2:
        st.write("雛形は表で直接編集できます。`match_flag` を 1 にすると試合週、`match_importance` は 0.0〜1.0。")
    edited = st.data_editor(
        df_plan,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "phase": st.column_config.SelectboxColumn("phase", options=PHASES_ORDER),
            "match_flag": st.column_config.NumberColumn("match_flag", min_value=0, max_value=1, step=1),
            "match_importance": st.column_config.NumberColumn("match_importance", min_value=0.0, max_value=1.0, step=0.01),
            "int": st.column_config.NumberColumn("int", min_value=1.0, max_value=10.0, step=0.1),
            "sess": st.column_config.NumberColumn("sess", min_value=1, max_value=21, step=1),
            "vol": st.column_config.NumberColumn("vol", min_value=0.0, step=1.0),
        },
        key="editor_df_plan",
    )

    st.subheader("2) 計算と可視化")
    calc = st.button("計算する", type="primary", use_container_width=True)

    # 結果表示領域
    if "df_result" not in st.session_state:
        st.session_state["df_result"] = None

    if calc:
        df = edited.copy()

        # テーパ適用（volのみ）
        df_tapered = apply_taper(
            df, enable=params["taper_enable"], taper_rate=params["taper_rate"], k_weeks=params["taper_k"]
        )

        # 負荷計算 → 状態更新 → ACWR
        df_loaded = compute_load(
            df_tapered, alpha=params["alpha"], beta=params["beta"], delta=0.02, sess_baseline=DEFAULTS["sess_default"]
        )
        df_state = compute_state_series(
            df_loaded,
            phi_F=params["phi_F"], phi_D=params["phi_D"],
            b_F=params["b_F"], b_D=params["b_D"],
            gamma=params["gamma"],
            c0=params["c0"], cF=params["cF"], cD=params["cD"],
        )
        df_res = compute_acwr(df_state, w_acute=params["w_acute"], w_chronic=params["w_chronic"])
        st.session_state["df_result"] = df_res

    df_res = st.session_state.get("df_result", None)

    if df_res is not None and len(df_res) > 0:
        # 可視化
        fig1 = plot_timeseries(df_res)
        fig2 = plot_acwr(df_res)

        g1, g2 = st.columns(2)
        with g1:
            st.pyplot(fig1, clear_figure=True)
        with g2:
            st.pyplot(fig2, clear_figure=True)

        # 試合週の準備度一覧
        st.subheader("試合週の準備度一覧")
        matches_df = df_res.loc[df_res["match_flag"] == 1, ["week", "phase", "y", "match_importance"]].copy()
        matches_df = matches_df.rename(columns={"y": "準備度y", "match_importance": "重要度"})
        if len(matches_df) == 0:
            st.info("試合週が設定されていません。`match_flag` を 1 にしてください。")
        else:
            st.dataframe(matches_df, use_container_width=True)

        # CSV出力
        st.subheader("CSVダウンロード")
        csv_bytes = export_csv(df_res)
        st.download_button("結果CSVをダウンロード", data=csv_bytes, file_name="periodization_result.csv", mime="text/csv")
    else:
        st.info("「計算する」を押すと、グラフと試合週一覧、CSVダウンロードが表示されます。")

if __name__ == "__main__":
    main()
