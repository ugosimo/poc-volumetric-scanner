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


def add_overlay_volume_profile(fig, vp_visual, x_start, x_end, max_width_ratio=0.26, opacity=0.48):
    """Disegna le barre orizzontali bicolore (Azzurro=Up, Fucsia=Down) direttamente sopra il grafico."""
    if not vp_visual or vp_visual["bin_volumes"].max() <= 0:
        return

    max_vol = float(vp_visual["bin_volumes"].max())
    total_span = x_end - x_start
    half_h = vp_visual["bin_height"] * 0.44

    for i in range(len(vp_visual["bin_centers"])):
        tot_v = vp_visual["bin_volumes"][i]
        if tot_v <= 0:
            continue
        yc = vp_visual["bin_centers"][i]
        up_v = vp_visual["up_volumes"][i]
        dn_v = vp_visual["down_volumes"][i]

        up_span = total_span * max_width_ratio * (up_v / max_vol)
        dn_span = total_span * max_width_ratio * (dn_v / max_vol)

        # Barra acquisti (azzurro/ciano) a partire da x_start
        if up_v > 0:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y",
                x0=x_start,
                x1=x_start + up_span,
                y0=yc - half_h,
                y1=yc + half_h,
                fillcolor=f"rgba(6, 182, 212, {opacity})",
                line=dict(width=0),
                layer="below",
            )

        # Barra vendite (fucsia/rosso) adiacente verso destra
        if dn_v > 0:
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y",
                x0=x_start + up_span,
                x1=x_start + up_span + dn_span,
                y0=yc - half_h,
                y1=yc + half_h,
                fillcolor=f"rgba(236, 72, 153, {opacity})",
                line=dict(width=0),
                layer="below",
            )


def build_html_report(charts_data, timestamp_str, macro_label):
    os.makedirs(os.path.dirname(OUTPUT_HTML_PATH), exist_ok=True)
    html_blocks = []

    for item in charts_data:
        df_full = item["df"]
        df = df_full.tail(180).copy()  # Finestra visiva ~9 mesi per candele grandi e nitide
        avwap_series = item["avwap"].loc[df.index]

        # Calcolo profili visivi ad alta risoluzione (42 bin) sovrapposti sulle candele
        vp_vis_maestro = compute_volume_profile(df_full, num_bins=42)
        vp_vis_locale = compute_volume_profile(df_full.tail(75), num_bins=32)

        x_first = df.index[0]
        x_last = df.index[-1]
        # Margine destro sull'asse X per ospitare le targhette di prezzo stile TradingView
        x_right_pad = x_last + pd.Timedelta(days=14)
        x_loc_start = df.index[-75] if len(df) >= 75 else x_first

        # Auto-zoom intelligente sull'asse Y basato sulle candele visibili + livelli vicini
        y_min_candles = float(df["Low"].min())
        y_max_candles = float(df["High"].max())
        candidates_y = [y_min_candles, y_max_candles, item["poc_locale"]]
        if abs(item["poc_maestro"] - item["close"]) / item["close"] < 0.35:
            candidates_y.append(item["poc_maestro"])
        if item["tp2_lvn"] and abs(item["tp2_lvn"] - item["close"]) / item["close"] < 0.35:
            candidates_y.append(item["tp2_lvn"])

        y_low = min(candidates_y) * 0.965
        y_high = max(candidates_y) * 1.035

        fig = go.Figure()

        # 1. Sovrapposizione Volume Profile Maestro (sinistra) + Volume Profile Locale 75g (ultima gamba)
        add_overlay_volume_profile(fig, vp_vis_maestro, x_first, x_last, max_width_ratio=0.25, opacity=0.42)
        add_overlay_volume_profile(fig, vp_vis_locale, x_loc_start, x_last, max_width_ratio=0.20, opacity=0.58)

        # 2. Candele giapponesi stile TradingView
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                increasing_line_color="#10b981",
                increasing_fillcolor="#10b981",
                decreasing_line_color="#ef4444",
                decreasing_fillcolor="#ef4444",
                name="Prezzo Daily",
            )
        )

        # 3. Anchored VWAP
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=avwap_series,
                mode="lines",
                line=dict(color="#f59e0b", width=1.8),
                name=f"AVWAP ({item['avwap_last']:.2f})",
            )
        )

        # 4. Linea POC Maestro + Etichetta sul bordo destro
        poc_m = item["poc_maestro"]
        fig.add_shape(
            type="line",
            x0=x_first,
            x1=x_last,
            y0=poc_m,
            y1=poc_m,
            line=dict(color="#ef4444", width=2, dash="solid"),
        )
        if y_low <= poc_m <= y_high:
            fig.add_annotation(
                x=x_last,
                y=poc_m,
                text=f" POC Maestro {poc_m:.2f} ",
                showarrow=False,
                xanchor="left",
                font=dict(color="#ffffff", size=11, family="monospace"),
                bgcolor="#ef4444",
                borderpad=3,
            )

        # 5. Linea POC Locale (75g) + Etichetta sul bordo destro
        poc_l = item["poc_locale"]
        fig.add_shape(
            type="line",
            x0=x_loc_start,
            x1=x_last,
            y0=poc_l,
            y1=poc_l,
            line=dict(color="#38bdf8", width=1.8, dash="dash"),
        )
        if y_low <= poc_l <= y_high:
            fig.add_annotation(
                x=x_last,
                y=poc_l,
                text=f" POC 75g {poc_l:.2f} ",
                showarrow=False,
                xanchor="left",
                font=dict(color="#0f172a", size=11, family="monospace"),
                bgcolor="#38bdf8",
                borderpad=3,
            )

        # 6. Fascia Target Inefficienza LVN (TP2) stile zona di liquidità del video
        tp2 = item["tp2_lvn"]
        if tp2 and y_low <= tp2 <= y_high:
            band_h = (y_high - y_low) * 0.015
            fig.add_shape(
                type="rect",
                x0=x_loc_start,
                x1=x_last,
                y0=tp2 - band_h,
                y1=tp2 + band_h,
                fillcolor="rgba(16, 185, 129, 0.16)",
                line=dict(color="#10b981", width=1, dash="dot"),
            )
            fig.add_annotation(
                x=x_last,
                y=tp2,
                text=f" LVN TP2 {tp2:.2f} ",
                showarrow=False,
                xanchor="left",
                font=dict(color="#0f172a", size=11, family="monospace"),
                bgcolor="#10b981",
                borderpad=3,
            )

        # 7. Targhetta Prezzo Attuale sul margine destro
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
            height=600,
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
            margin=dict(l=20, r=125, t=35, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            hovermode="x unified",
        )

        chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn" if not html_blocks else False)
        badge_color = "#10b981" if item["score"] >= 5 else ("#f59e0b" if item["score"] >= 3 else "#64748b")
        card = f"""
        <div class="card">
            <div class="card-header">
                <div>
                    <h2>{item['ticker']} — {item['nome']} <span class="price-pill">Prezzo: {item['close']:.2f}</span></h2>
                    <div class="kpi-strip">
                        <span>Profilo: <strong>{item['profilo']}</strong></span>
                        <span>Drawdown Max: <strong>{item['drawdown_pct']:.1f}%</strong></span>
                        <span style="color:#f87171;">POC Maestro: <strong>{item['poc_maestro']:.2f}</strong></span>
                        <span style="color:#38bdf8;">POC Locale (75g): <strong>{item['poc_locale']:.2f}</strong></span>
                        <span style="color:#34d399;">TP1: <strong>{item['tp1']:.2f}</strong> | TP2 (LVN): <strong>{item['tp2_lvn'] if item['tp2_lvn'] else 'N/D'}</strong></span>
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
    <title>POC Volumetric Scanner — Radiografia TradingView Style</title>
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
        <h1>POC Volumetric Scanner — Radiografia EOD</h1>
        <p>Ultimo aggiornamento: <strong>{timestamp_str}</strong> | Regime Macro: <strong>{macro_label}</strong></p>
        <div class="legend-bar">
            <span>🟦🟩 Istogramma Azzurro/Fucsia = Volume Profile sovrapposto (Acquisti / Vendite)</span>
            <span style="color:#ef4444;">━━ POC Maestro</span>
            <span style="color:#38bdf8;">┅┅ POC Locale (75g)</span>
            <span style="color:#f59e0b;">━━ AVWAP</span>
            <span style="color:#10b981;">░ Fascia Inefficienza LVN (TP2)</span>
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

        vp_maestro = compute_volume_profile(df, num_bins=24)
        df_locale = df.tail(75)
        vp_locale = compute_volume_profile(df_locale, num_bins=24)

        if not vp_maestro or not vp_locale:
            continue

        poc_maestro = vp_maestro["poc"]
        poc_locale = vp_locale["poc"]
        avwap_series = compute_avwap(df)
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

        # Regola 1: Prezzo sopra POC di compratori, drawdown adeguato (almeno -10%) e test entro fascia ATR
        fascia_max = poc_maestro + (cfg["Mult_Fascia_POC"] * atr14)
        fascia_min = poc_maestro - (cfg["Mult_Stop_ATR"] * atr14)
        in_fascia_test = (low_today <= fascia_max) and (close_today >= fascia_min)
        not_at_highs = drawdown_pct <= -10.0
        r1_ok = (close_today > poc_maestro) and in_fascia_test and not_at_highs

        # Regola 2: Chiusura sopra POC + Shift volumetrico
        shift_ok = (close_today > poc_locale) and (poc_locale <= poc_maestro * 1.02)
        r2_ok = (close_today > poc_maestro) and shift_ok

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

        tp1 = max(poc_locale, vp_maestro["vah"])
        lvn_above = sorted([lvl for lvl in vp_maestro["lvn_levels"] if lvl > close_today * 1.01])
        tp2_lvn = lvn_above[0] if lvn_above else None

        dettaglio = (
            f"R1(Test+DD {drawdown_pct:.0f}%):{'OK' if r1_ok else 'NO'} | "
            f"R2(ShiftPOC {poc_locale:.2f}):{'OK' if r2_ok else 'NO'} | "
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
                round(poc_maestro, 2),
                round(avwap_last, 2),
                f"{score}/6",
                macro_label,
                dettaglio,
            ]],
            range_name=update_range,
            value_input_option="USER_ENTERED",
        )

        if score >= cfg["Score_Minimo_Alert"]:
            dist_poc_pct = ((close_today - poc_maestro) / poc_maestro) * 100.0
            tipo_segnale = "SETUP_SWING (1/3)" if vix_ratio <= 1.05 else "SETUP_CAUTO_VIX (1/3)"
            alerts_to_append.append([
                now_utc,
                ticker,
                tipo_segnale,
                f"{score}/6",
                round(close_today, 2),
                round(poc_maestro, 2),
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
            "vp_maestro": vp_maestro,
            "poc_maestro": poc_maestro,
            "poc_locale": poc_locale,
            "avwap": avwap_series,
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
