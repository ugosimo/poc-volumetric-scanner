import os
import json
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials
import plotly.graph_objects as go

SPREADSHEET_ID = "1Mc56hYRsXnFRIISyWmhR1BUhdNt4Shw6Vla6A8g0ct4"
OUTPUT_HTML_PATH = "docs/index.html"


def get_gspread_client():
    creds_json = os.environ.get("GOOGLE_CREDENTIALS_JSON")
    if not creds_json:
        raise ValueError("Secret GOOGLE_CREDENTIALS_JSON non trovato nelle variabili d'ambiente.")
    creds_dict = json.loads(creds_json)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    return gspread.authorize(creds)


def parse_float(val, default=0.0):
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).replace(",", ".").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return default


def parse_int(val, default=0):
    return int(round(parse_float(val, default)))


def download_clean_history(ticker, start_date):
    df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df["Volume"] = df["Volume"].fillna(0.0)
    return df


def find_dynamic_anchor(df):
    """
    Individua il punto di ancoraggio strutturale secondo il metodo live:
    - Se il titolo è in drawdown <= -10% dai massimi: ancora al PICCO MASSIMO da cui è partita la discesa.
    - Altrimenti (trend rialzista / vicino ai massimi): ancora al MINIMO PRINCIPALE della gamba rialzista.
    Garantisce comunque almeno 25 sedute per una lettura volumetrica significativa.
    """
    if len(df) <= 30:
        return df.index[0], "CICLO_COMPLETO"

    close_last = float(df["Close"].iloc[-1])
    search_df = df.iloc[:-15] if len(df) > 40 else df

    max_idx = search_df["High"].idxmax()
    max_price = float(search_df.loc[max_idx, "High"])
    drawdown_from_max = ((close_last - max_price) / max_price) * 100.0 if max_price > 0 else 0.0

    if drawdown_from_max <= -10.0:
        return max_idx, "DISCESA_DA_MAX"

    min_idx = search_df["Low"].idxmin()
    return min_idx, "GAMBA_DA_MIN"


def compute_volume_profile(df, num_bins=24):
    """Calcola POC, Value Area (70%), fasce LVN (<15%) e volumi rialzisti/ribassisti per bin."""
    if df.empty or len(df) < 5:
        return None

    low_min = float(df["Low"].min())
    high_max = float(df["High"].max())
    if high_max <= low_min:
        return None

    bin_edges = np.linspace(low_min, high_max, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_height = float(bin_edges[1] - bin_edges[0])
    bin_volumes = np.zeros(num_bins)
    up_volumes = np.zeros(num_bins)
    down_volumes = np.zeros(num_bins)

    opens = df["Open"].values
    lows = df["Low"].values
    highs = df["High"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    for o, l, h, c, v in zip(opens, lows, highs, closes, vols):
        if v <= 0:
            continue
        is_up = c >= o
        if h == l:
            idx = np.clip(np.digitize(c, bin_edges) - 1, 0, num_bins - 1)
            bin_volumes[idx] += v
            if is_up:
                up_volumes[idx] += v
            else:
                down_volumes[idx] += v
        else:
            overlapping = np.where((bin_edges[1:] >= l) & (bin_edges[:-1] <= h))[0]
            if len(overlapping) > 0:
                share = v / len(overlapping)
                bin_volumes[overlapping] += share
                if is_up:
                    up_volumes[overlapping] += share
                else:
                    down_volumes[overlapping] += share

    total_vol = bin_volumes.sum()
    if total_vol == 0:
        for o, l, h, c in zip(opens, lows, highs, closes):
            is_up = c >= o
            overlapping = np.where((bin_edges[1:] >= l) & (bin_edges[:-1] <= h))[0]
            if len(overlapping) > 0:
                share = 1.0 / len(overlapping)
                bin_volumes[overlapping] += share
                if is_up:
                    up_volumes[overlapping] += share
                else:
                    down_volumes[overlapping] += share
        total_vol = bin_volumes.sum()

    poc_idx = int(np.argmax(bin_volumes))
    poc_price = float(bin_centers[poc_idx])
    poc_vol = float(bin_volumes[poc_idx])

    # Value Area 70%
    va_vol = poc_vol
    left, right = poc_idx, poc_idx
    target_va = total_vol * 0.70
    while va_vol < target_va and (left > 0 or right < num_bins - 1):
        vol_left = bin_volumes[left - 1] if left > 0 else -1
        vol_right = bin_volumes[right + 1] if right < num_bins - 1 else -1
        if vol_left >= vol_right and left > 0:
            left -= 1
            va_vol += bin_volumes[left]
        elif right < num_bins - 1:
            right += 1
            va_vol += bin_volumes[right]
        else:
            break

    # LVN (< 15% del volume del POC)
    lvn_threshold = poc_vol * 0.15
    lvn_levels = [
        float(bin_centers[i])
        for i in range(num_bins)
        if bin_volumes[i] < lvn_threshold
    ]

    return {
        "poc": poc_price,
        "poc_idx": poc_idx,
        "val": float(bin_edges[left]),
        "vah": float(bin_edges[right + 1]),
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "bin_height": bin_height,
        "bin_volumes": bin_volumes,
        "up_volumes": up_volumes,
        "down_volumes": down_volumes,
        "lvn_threshold": lvn_threshold,
        "lvn_levels": lvn_levels,
    }


def compute_developing_poc(df_leg, num_bins=32):
    """Calcola la traiettoria giorno per giorno del POC dall'ancoraggio fino a oggi (linea tratteggiata nel video)."""
    if len(df_leg) < 5:
        return pd.Series(dtype=float)

    low_min = float(df_leg["Low"].min())
    high_max = float(df_leg["High"].max())
    if high_max <= low_min:
        return pd.Series(float(df_leg["Close"].iloc[-1]), index=df_leg.index)

    bin_edges = np.linspace(low_min, high_max, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    cum_vols = np.zeros(num_bins)
    dev_poc = []

    for l, h, c, v in zip(df_leg["Low"].values, df_leg["High"].values, df_leg["Close"].values, df_leg["Volume"].values):
        w = v if v > 0 else 1.0
        if h == l:
            idx = np.clip(np.digitize(c, bin_edges) - 1, 0, num_bins - 1)
            cum_vols[idx] += w
        else:
            overlapping = np.where((bin_edges[1:] >= l) & (bin_edges[:-1] <= h))[0]
            if len(overlapping) > 0:
                cum_vols[overlapping] += w / len(overlapping)
        dev_poc.append(float(bin_centers[int(np.argmax(cum_vols))]))

    return pd.Series(dev_poc, index=df_leg.index)


def compute_avwap(df):
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"]
    if vol.sum() == 0:
        return typical_price.expanding().mean()
    cum_pv = (typical_price * vol).cumsum()
    cum_v = vol.cumsum().replace(0, np.nan)
    return (cum_pv / cum_v).ffill()


def compute_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()


def get_macro_regime():
    try:
        vix_df = download_clean_history("^VIX", (datetime.date.today() - datetime.timedelta(days=15)).isoformat())
        vix3m_df = download_clean_history("^VIX3M", (datetime.date.today() - datetime.timedelta(days=15)).isoformat())
        if not vix_df.empty and not vix3m_df.empty:
            vix = float(vix_df["Close"].iloc[-1])
            vix3m = float(vix3m_df["Close"].iloc[-1])
            ratio = vix / vix3m if vix3m > 0 else 1.0
            if ratio > 1.05:
                return f"PANICO/BACKWARDATION (VIX/VIX3M={ratio:.2f})", ratio
            elif ratio >= 0.95:
                return f"CAUTELA (VIX/VIX3M={ratio:.2f})", ratio
            else:
                return f"FAVOREVOLE (VIX/VIX3M={ratio:.2f})", ratio
    except Exception as e:
        print(f"Errore calcolo regime macro: {e}")
    return "CAUTELA (VIX/VIX3M=N/D)", 1.00


def add_overlay_volume_profile(fig, vp_visual, x_start, x_end, max_width_ratio=0.32):
    """Disegna l'istogramma Fixed Range Volume Profile esattamente dalla data di ancoraggio verso destra."""
    if not vp_visual or vp_visual["bin_volumes"].max() <= 0:
        return

    max_vol = float(vp_visual["bin_volumes"].max())
    total_span = x_end - x_start
    half_h = vp_visual["bin_height"] * 0.43

    for i in range(len(vp_visual["bin_centers"])):
        tot_v = vp_visual["bin_volumes"][i]
        if tot_v <= 0:
            continue
        yc = vp_visual["bin_centers"][i]
        up_v = vp_visual["up_volumes"][i]
        dn_v = vp_visual["down_volumes"][i]
        is_poc = (i == vp_visual["poc_idx"])

        up_span = total_span * max_width_ratio * (up_v / max_vol)
        dn_span = total_span * max_width_ratio * (dn_v / max_vol)

        up_color = "rgba(56, 189, 248, 0.78)" if is_poc else "rgba(6, 182, 212, 0.40)"
        dn_color = "rgba(244, 63, 94, 0.78)" if is_poc else "rgba(236, 72, 153, 0.40)"

        if up_v > 0:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y",
                x0=x_start,
                x1=x_start + up_span,
                y0=yc - half_h,
                y1=yc + half_h,
                fillcolor=up_color,
                line=dict(width=0),
                layer="below",
            )

        if dn_v > 0:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y",
                x0=x_start + up_span,
                x1=x_start + up_span + dn_span,
                y0=yc - half_h,
                y1=yc + half_h,
                fillcolor=dn_color,
                line=dict(width=0),
                layer="below",
            )


def build_html_report(charts_data, timestamp_str, macro_label):
    os.makedirs(os.path.dirname(OUTPUT_HTML_PATH), exist_ok=True)
    html_blocks = []

    for item in charts_data:
        df_full = item["df"]
        anchor_date = item["anchor_date"]
        anchor_type = item["anchor_type"]
        df_leg = df_full.loc[anchor_date:].copy()

        # Mostra sul grafico l'intera gamba ancorata + un piccolo contesto pre-ancoraggio (max 25 barre)
        anchor_pos = df_full.index.get_loc(anchor_date)
        view_start_pos = max(0, anchor_pos - 20)
        df_view = df_full.iloc[view_start_pos:].copy()

        vp_vis_leg = compute_volume_profile(df_leg, num_bins=38)
        dev_poc_series = compute_developing_poc(df_leg, num_bins=32)
        avwap_leg = compute_avwap(df_leg)

        x_first = df_view.index[0]
        x_last = df_view.index[-1]
        span_days = max(10, (x_last - x_first).days)
        x_right_pad = x_last + pd.Timedelta(days=int(span_days * 0.11))

        # Calibrazione asse Y pulita sulle candele della gamba visibile
        y_low = float(df_view["Low"].min()) * 0.96
        y_high = float(df_view["High"].max()) * 1.04

        fig = go.Figure()

        # 1. Linea verticale sottile di ancoraggio (inizio Fixed Range Volume Profile)
        fig.add_shape(
            type="line",
            x0=anchor_date,
            x1=anchor_date,
            y0=y_low,
            y1=y_high,
            line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
        )

        # 2. Istogramma Fixed Range Volume Profile ancorato esattamente ad anchor_date
        add_overlay_volume_profile(fig, vp_vis_leg, anchor_date, x_last, max_width_ratio=0.34)

        # 3. Candele giapponesi stile TradingView
        fig.add_trace(
            go.Candlestick(
                x=df_view.index,
                open=df_view["Open"],
                high=df_view["High"],
                low=df_view["Low"],
                close=df_view["Close"],
                increasing_line_color="#10b981",
                increasing_fillcolor="#10b981",
                decreasing_line_color="#ef4444",
                decreasing_fillcolor="#ef4444",
                name="Prezzo Daily",
            )
        )

        # 4. Linea a gradini tratteggiata del Developing POC (come nel video di Rea)
        if not dev_poc_series.empty:
            fig.add_trace(
                go.Scatter(
                    x=dev_poc_series.index,
                    y=dev_poc_series.values,
                    mode="lines",
                    line=dict(color="#eab308", width=1.8, dash="dot", shape="hv"),
                    name="Developing POC (Spostamento Volumi)",
                )
            )

        # 5. Anchored VWAP dalla data di ancoraggio
        fig.add_trace(
            go.Scatter(
                x=avwap_leg.index,
                y=avwap_leg.values,
                mode="lines",
                line=dict(color="#f97316", width=1.5),
                name=f"AVWAP ({float(avwap_leg.iloc[-1]):.2f})",
            )
        )

        # 6. Linea orizzontale POC Dinamico dell'intervallo ancorato
        poc_leg = item["poc_locale"]
        fig.add_shape(
            type="line",
            x0=anchor_date,
            x1=x_last,
            y0=poc_leg,
            y1=poc_leg,
            line=dict(color="#ef4444", width=2.2, dash="solid"),
        )
        fig.add_annotation(
            x=x_last,
            y=poc_leg,
            text=f" POC {poc_leg:.2f} ",
            showarrow=False,
            xanchor="left",
            font=dict(color="#ffffff", size=11, family="monospace"),
            bgcolor="#ef4444",
            borderpad=3,
        )

        # 7. Target 1 (Cambio Momentum / VAH) e Target 2 (Chiusura Inefficienza LVN)
        tp1 = item["tp1"]
        if y_low <= tp1 <= y_high and abs(tp1 - poc_leg) / poc_leg > 0.015:
            fig.add_shape(
                type="line",
                x0=anchor_date,
                x1=x_last,
                y0=tp1,
                y1=tp1,
                line=dict(color="#38bdf8", width=1.3, dash="dash"),
            )
            fig.add_annotation(
                x=x_last,
                y=tp1,
                text=f" TP1 {tp1:.2f} ",
                showarrow=False,
                xanchor="left",
                font=dict(color="#0f172a", size=10, family="monospace"),
                bgcolor="#38bdf8",
                borderpad=2,
            )

        tp2 = item["tp2_lvn"]
        if tp2 and y_low <= tp2 <= y_high:
            band_h = (y_high - y_low) * 0.012
            fig.add_shape(
                type="rect",
                x0=anchor_date,
                x1=x_last,
                y0=tp2 - band_h,
                y1=tp2 + band_h,
                fillcolor="rgba(16, 185, 129, 0.16)",
                line=dict(color="#10b981", width=1.2, dash="dot"),
            )
            fig.add_annotation(
                x=x_last,
                y=tp2,
                text=f" TP2 LVN {tp2:.2f} ",
                showarrow=False,
                xanchor="left",
                font=dict(color="#0f172a", size=10, family="monospace"),
                bgcolor="#10b981",
                borderpad=2,
            )

        # 8. Targhetta Prezzo Attuale sul bordo destro
        fig.add_annotation(
            x=x_last,
            y=item["close"],
            text=f" {item['close']:.2f} ",
            showarrow=False,
            xanchor="left",
            font=dict(color="#ffffff", size=11, family="monospace"),
            bgcolor="#475569",
            borderpad=3,
        )

        fig.update_layout(
            height=580,
            template="plotly_dark",
            paper_bgcolor="#131722",
            plot_bgcolor="#131722",
            xaxis=dict(
                range=[x_first, x_right_pad],
                rangeslider=dict(visible=False),
                showgrid=True,
                gridcolor="rgba(255,255,255,0.05)",
            ),
            yaxis=dict(
                range=[y_low, y_high],
                side="right",
                showgrid=True,
                gridcolor="rgba(255,255,255,0.06)",
            ),
            margin=dict(l=18, r=115, t=32, b=28),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            hovermode="x unified",
        )

        chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn" if not html_blocks else False)
        badge_color = "#10b981" if item["score"] >= 5 else ("#f59e0b" if item["score"] >= 3 else "#64748b")
        anchor_str = anchor_date.strftime("%Y-%m-%d")
        anchor_desc = "Picco Discesa" if anchor_type == "DISCESA_DA_MAX" else "Minimo Gamba"

        card = f"""
        <div class="card">
            <div class="card-header">
                <div>
                    <h2>{item['ticker']} — {item['nome']} <span class="price-pill">{item['close']:.2f}</span></h2>
                    <div class="kpi-strip">
                        <span>Ancoraggio: <strong>{anchor_desc} ({anchor_str})</strong></span>
                        <span>Drawdown: <strong>{item['drawdown_pct']:.1f}%</strong></span>
                        <span style="color:#f87171;">POC Ancorato: <strong>{poc_leg:.2f}</strong></span>
                        <span style="color:#94a3b8;">POC Maestro: <strong>{item['poc_maestro']:.2f}</strong></span>
                        <span style="color:#34d399;">TP1: <strong>{tp1:.2f}</strong> | TP2 (LVN): <strong>{tp2 if tp2 else 'N/D'}</strong></span>
                    </div>
                </div>
                <div class="badge" style="background:{badge_color};">Score {item['score']}/6</div>
            </div>
            <p class="rules">{item['dettaglio']}</p>
            {chart_html}
        </div>
        """
        html_blocks.append(card)

    full_page = f"""<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>POC Volumetric Scanner — Metodo Rea-Coletti</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0e14; color: #f8fafc; margin: 0; padding: 18px; }}
        .header {{ max-width: 1320px; margin: 0 auto 20px auto; background: #131722; padding: 18px 22px; border-radius: 10px; border: 1px solid #2a2e39; }}
        .header h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
        .header p {{ margin: 0; color: #94a3b8; font-size: 0.92rem; }}
        .legend-bar {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 10px; font-size: 0.85rem; color: #cbd5e1; }}
        .container {{ max-width: 1320px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }}
        .card {{ background: #131722; border-radius: 10px; padding: 16px; border: 1px solid #2a2e39; }}
        .card-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 8px; }}
        .card-header h2 {{ margin: 0 0 6px 0; font-size: 1.2rem; display: flex; align-items: center; gap: 10px; }}
        .price-pill {{ background: #2a2e39; padding: 3px 10px; border-radius: 6px; font-size: 0.95rem; font-family: monospace; }}
        .kpi-strip {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.86rem; color: #94a3b8; }}
        .badge {{ padding: 7px 15px; border-radius: 999px; font-weight: 700; font-size: 0.95rem; color: #fff; }}
        .rules {{ background: #0b0e14; padding: 9px 12px; border-radius: 6px; font-family: monospace; font-size: 0.83rem; color: #cbd5e1; overflow-x: auto; margin: 8px 0 12px 0; border: 1px solid #1e222d; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>POC Volumetric Scanner — Ancoraggio Dinamico & Developing POC</h1>
        <p>Ultimo aggiornamento: <strong>{timestamp_str}</strong> | Regime Macro: <strong>{macro_label}</strong></p>
        <div class="legend-bar">
            <span>🟦🟥 Fixed Range Volume Profile (dal picco discesa o minimo gamba)</span>
            <span style="color:#eab308;">┅┅ Developing POC (Traiettoria spostamento volumi)</span>
            <span style="color:#ef4444;">━━ POC Attuale</span>
            <span style="color:#38bdf8;">┅┅ TP1 (Cambio Momentum)</span>
            <span style="color:#10b981;">░ TP2 (Chiusura LVN)</span>
        </div>
    </div>
    <div class="container">
        {''.join(html_blocks)}
    </div>
</body>
</html>"""

    with open(OUTPUT_HTML_PATH, "w", encoding="utf-8") as f:
        f.write(full_page)
    print(f"Report HTML generato in {OUTPUT_HTML_PATH}")


def main():
    gc = get_gspread_client()
    sh = gc.open_by_key(SPREADSHEET_ID)

    ws_watch = sh.worksheet("Watchlist")
    ws_params = sh.worksheet("Parametri_Profili")
    ws_storico = sh.worksheet("Storico_Alert")

    params_records = ws_params.get_all_records()
    profiles = {}
    for row in params_records:
        key = str(row.get("Profilo_Asset", "")).strip()
        if key:
            profiles[key] = {
                "Finestra_ATR": parse_int(row.get("Finestra_ATR"), 14),
                "Mult_Fascia_POC": parse_float(row.get("Mult_Fascia_POC"), 0.5),
                "Mult_Stop_ATR": parse_float(row.get("Mult_Stop_ATR"), 1.0),
                "Tolleranza_AVWAP_ATR": parse_float(row.get("Tolleranza_AVWAP_ATR"), 0.5),
                "Giorni_No_Min": parse_int(row.get("Giorni_No_Min"), 4),
                "Giorni_Breakout": parse_int(row.get("Giorni_Breakout"), 5),
                "Mult_Volumi_20g": parse_float(row.get("Mult_Volumi_20g"), 1.25),
                "Soglia_CLV_Min": parse_float(row.get("Soglia_CLV_Min"), 0.50),
                "Score_Minimo_Alert": parse_int(row.get("Score_Minimo_Alert"), 5),
            }

    macro_label, vix_ratio = get_macro_regime()
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    watch_values = ws_watch.get_all_values()
    if len(watch_values) < 2:
        print("Watchlist vuota.")
        return

    charts_data = []
    alerts_to_append = []

    for row_idx in range(1, len(watch_values)):
        row = watch_values[row_idx]
        while len(row) < 17:
            row.append("")

        attivo = row[0].strip().upper()
        ticker = row[1].strip()
        nome = row[2].strip()
        profilo_nome = row[3].strip()
        etf_settore = row[4].strip()
        data_inizio_poc = row[5].strip() or "2024-01-01"

        if attivo != "SI" or not ticker:
            continue

        cfg = profiles.get(profilo_nome, list(profiles.values())[0])
        print(f"Scansione {ticker} ({nome})...")

        df = download_clean_history(ticker, data_inizio_poc)
        if df.empty or len(df) < 30:
            print(f"Dati insufficienti per {ticker}")
            continue

        # Ancoraggio strutturale dinamico (Dal picco della discesa o dal minimo della gamba)
        anchor_date, anchor_type = find_dynamic_anchor(df)
        df_anchored = df.loc[anchor_date:].copy()

        vp_maestro = compute_volume_profile(df, num_bins=24)
        vp_anchored = compute_volume_profile(df_anchored, num_bins=24)

        if not vp_maestro or not vp_anchored:
            continue

        poc_maestro = vp_maestro["poc"]
        poc_anchored = vp_anchored["poc"]
        avwap_series = compute_avwap(df_anchored)
        avwap_last = float(avwap_series.iloc[-1])

        atr14_series = compute_atr(df, cfg["Finestra_ATR"])
        atr5_series = compute_atr(df, 5)
        atr14 = float(atr14_series.iloc[-1])
        atr5 = float(atr5_series.iloc[-1])

        last_bar = df.iloc[-1]
        close_today = float(last_bar["Close"])
        high_today = float(last_bar["High"])
        low_today = float(last_bar["Low"])
        vol_today = float(last_bar["Volume"])

        period_high = float(df["High"].max())
        drawdown_pct = ((close_today - period_high) / period_high) * 100.0 if period_high > 0 else 0.0

        bar_range = high_today - low_today
        clv = (close_today - low_today) / bar_range if bar_range > 0 else 0.5
        anti_pesca_ok = clv >= max(0.50, cfg["Soglia_CLV_Min"])

        # Regola 1: Prezzo sopra POC (maestro o ancorato) con drawdown adeguato (<= -10%) e test entro fascia ATR
        ref_poc = poc_anchored if anchor_type == "DISCESA_DA_MAX" else poc_maestro
        fascia_max = ref_poc + (cfg["Mult_Fascia_POC"] * atr14)
        fascia_min = ref_poc - (cfg["Mult_Stop_ATR"] * atr14)
        in_fascia_test = (low_today <= fascia_max) and (close_today >= fascia_min)
        not_at_highs = drawdown_pct <= -10.0
        r1_ok = (close_today > ref_poc) and in_fascia_test and not_at_highs

        # Regola 2: Shift Volumetrico (il POC dell'intervallo ancorato è sceso sotto il prezzo attuale)
        shift_ok = (close_today > poc_anchored) and (poc_anchored <= poc_maestro * 1.05)
        r2_ok = shift_ok

        # Regola 3: Compressione ATR (ATR5 < ATR14) + Giorni_No_Min + Breakout massimo breve
        n_no_min = cfg["Giorni_No_Min"]
        n_brk = cfg["Giorni_Breakout"]
        recent_lows = df["Low"].iloc[-(n_no_min + 1):-1]
        min_today_ok = low_today >= float(recent_lows.min()) if not recent_lows.empty else False
        prev_highs = df["High"].iloc[-(n_brk + 1):-1]
        brk_ok = close_today > float(prev_highs.max()) if not prev_highs.empty else False
        squeeze_ok = atr5 < atr14
        r3_ok = squeeze_ok and min_today_ok and brk_ok

        # Regola 4: Volumi > soglia + Candela impulsiva senza pesca (CLV >= 0.50)
        vol_ma20 = float(df["Volume"].iloc[-21:-1].mean()) if len(df) > 21 else float(df["Volume"].mean())
        vol_ok = (vol_today >= cfg["Mult_Volumi_20g"] * vol_ma20) if vol_ma20 > 0 else True
        r4_ok = vol_ok and anti_pesca_ok

        # Regola 5: Settore > SMA 200
        r5_ok = False
        if etf_settore:
            df_sec = download_clean_history(etf_settore, (datetime.date.today() - datetime.timedelta(days=365)).isoformat())
            if len(df_sec) >= 200:
                sma200 = float(df_sec["Close"].rolling(200).mean().iloc[-1])
                r5_ok = float(df_sec["Close"].iloc[-1]) > sma200

        # Regola 6: Confluenza Anchored VWAP
        tol_avwap = cfg["Tolleranza_AVWAP_ATR"] * atr14
        r6_ok = abs(close_today - avwap_last) <= tol_avwap or (close_today > avwap_last and low_today <= avwap_last + tol_avwap)

        score = sum([r1_ok, r2_ok, r3_ok, r4_ok, r5_ok, r6_ok])
        if not anti_pesca_ok and score >= 5:
            score = 4

        tp1 = vp_anchored["vah"]
        lvn_above = sorted([lvl for lvl in vp_anchored["lvn_levels"] if lvl > close_today * 1.01])
        tp2_lvn = lvn_above[0] if lvn_above else None

        dettaglio = (
            f"R1(Test+DD {drawdown_pct:.0f}%):{'OK' if r1_ok else 'NO'} | "
            f"R2(ShiftPOC {poc_anchored:.2f}):{'OK' if r2_ok else 'NO'} | "
            f"R3(Squeeze+Swing):{'OK' if r3_ok else 'NO'} | "
            f"R4(Vol+CLV={clv:.2f}):{'OK' if r4_ok else 'NO'} | "
            f"R5(Settore):{'OK' if r5_ok else 'NO'} | "
            f"R6(AVWAP):{'OK' if r6_ok else 'NO'}"
        )

        sheet_row_num = row_idx + 1
        update_range = f"K{sheet_row_num}:Q{sheet_row_num}"
        ws_watch.update(
            values=[[
                now_utc,
                round(close_today, 2),
                round(poc_anchored, 2),
                round(avwap_last, 2),
                f"{score}/6",
                macro_label,
                dettaglio,
            ]],
            range_name=update_range,
            value_input_option="USER_ENTERED",
        )

        if score >= cfg["Score_Minimo_Alert"]:
            dist_poc_pct = ((close_today - poc_anchored) / poc_anchored) * 100.0
            tipo_segnale = "SETUP_SWING (1/3)" if vix_ratio <= 1.05 else "SETUP_CAUTO_VIX (1/3)"
            alerts_to_append.append([
                now_utc,
                ticker,
                tipo_segnale,
                f"{score}/6",
                round(close_today, 2),
                round(poc_anchored, 2),
                round(avwap_last, 2),
                f"{dist_poc_pct:+.2f}%",
                round(tp2_lvn, 2) if tp2_lvn else round(tp1, 2),
                macro_label,
                dettaglio,
            ])

        charts_data.append({
            "ticker": ticker,
            "nome": nome,
            "profilo": profilo_nome,
            "df": df,
            "anchor_date": anchor_date,
            "anchor_type": anchor_type,
            "poc_maestro": poc_maestro,
            "poc_locale": poc_anchored,
            "avwap_last": avwap_last,
            "close": close_today,
            "drawdown_pct": drawdown_pct,
            "tp1": tp1,
            "tp2_lvn": tp2_lvn,
            "score": score,
            "dettaglio": dettaglio,
        })

    if alerts_to_append:
        ws_storico.append_rows(alerts_to_append, value_input_option="USER_ENTERED")
        print(f"Aggiunti {len(alerts_to_append)} alert in Storico_Alert.")

    if charts_data:
        build_html_report(charts_data, now_utc, macro_label)


if __name__ == "__main__":
    main()
