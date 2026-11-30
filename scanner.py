import os
import json
import datetime
import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
    """Calcola POC, Value Area (70%), fasce LVN (<15% del POC) e bin dettagliati."""
    if df.empty or len(df) < 5:
        return None

    low_min = float(df["Low"].min())
    high_max = float(df["High"].max())
    if high_max <= low_min:
        return None

    bin_edges = np.linspace(low_min, high_max, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_volumes = np.zeros(num_bins)

    lows = df["Low"].values
    highs = df["High"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    for l, h, c, v in zip(lows, highs, closes, vols):
        if v <= 0:
            continue
        if h == l:
            idx = np.clip(np.digitize(c, bin_edges) - 1, 0, num_bins - 1)
            bin_volumes[idx] += v
        else:
            overlapping = np.where((bin_edges[1:] >= l) & (bin_edges[:-1] <= h))[0]
            if len(overlapping) > 0:
                bin_volumes[overlapping] += v / len(overlapping)

    total_vol = bin_volumes.sum()
    if total_vol == 0:
        for l, h, c in zip(lows, highs, closes):
            overlapping = np.where((bin_edges[1:] >= l) & (bin_edges[:-1] <= h))[0]
            if len(overlapping) > 0:
                bin_volumes[overlapping] += 1.0 / len(overlapping)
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
        "bin_centers": bin_centers,
        "bin_volumes": bin_volumes,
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


def build_html_report(charts_data, timestamp_str, macro_label):
    os.makedirs(os.path.dirname(OUTPUT_HTML_PATH), exist_ok=True)
    html_blocks = []

    for item in charts_data:
        df = item["df"].tail(180).copy()
        vp = item["vp_maestro"]
        poc_locale = item["poc_locale"]
        avwap_series = item["avwap"].loc[df.index]

        fig = make_subplots(
            rows=1,
            cols=2,
            shared_yaxes=True,
            column_widths=[0.78, 0.22],
            horizontal_spacing=0.02,
            subplot_titles=(
                f"{item['ticker']} - {item['nome']} | Score: {item['score']}/6 | Prezzo: {item['close']:.2f}",
                "Volume Profile (24 bin)",
            ),
        )

        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Prezzo",
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=avwap_series,
                mode="lines",
                line=dict(color="#f59e0b", width=2),
                name=f"AVWAP ({item['avwap_last']:.2f})",
            ),
            row=1,
            col=1,
        )

        fig.add_hline(
            y=vp["poc"],
            line_dash="solid",
            line_color="#ef4444",
            line_width=2,
            annotation_text=f"POC Maestro: {vp['poc']:.2f}",
            annotation_position="top left",
            row=1,
            col=1,
        )
        fig.add_hline(
            y=poc_locale,
            line_dash="dash",
            line_color="#3b82f6",
            line_width=1.5,
            annotation_text=f"POC Locale (75g): {poc_locale:.2f}",
            annotation_position="bottom left",
            row=1,
            col=1,
        )
        if item["tp2_lvn"]:
            fig.add_hline(
                y=item["tp2_lvn"],
                line_dash="dot",
                line_color="#10b981",
                line_width=1.5,
                annotation_text=f"Target LVN (TP2): {item['tp2_lvn']:.2f}",
                annotation_position="top right",
                row=1,
                col=1,
            )

        bar_colors = []
        for i, vol in enumerate(vp["bin_volumes"]):
            if i == vp["poc_idx"]:
                bar_colors.append("#ef4444")
            elif vol < vp["lvn_threshold"]:
                bar_colors.append("rgba(16, 185, 129, 0.35)")
            else:
                bar_colors.append("rgba(100, 116, 139, 0.65)")

        fig.add_trace(
            go.Bar(
                x=vp["bin_volumes"],
                y=vp["bin_centers"],
                orientation="h",
                marker_color=bar_colors,
                name="Volumi 24 Bin",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

        fig.update_layout(
            height=520,
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            margin=dict(l=40, r=20, t=50, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn" if not html_blocks else False)
        badge_color = "#10b981" if item["score"] >= 5 else ("#f59e0b" if item["score"] >= 3 else "#64748b")
        card = f"""
        <div class="card">
            <div class="card-header">
                <div>
                    <h2>{item['ticker']} — {item['nome']}</h2>
                    <span class="meta">Profilo: {item['profilo']} | Drawdown Max: {item['drawdown_pct']:.1f}% | TP1: {item['tp1']:.2f} | TP2 (LVN): {item['tp2_lvn'] if item['tp2_lvn'] else 'N/D'}</span>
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
    <title>POC Volumetric Scanner — Dashboard Grafica</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }}
        .header {{ max-width: 1200px; margin: 0 auto 24px auto; background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; }}
        .header h1 {{ margin: 0 0 8px 0; font-size: 1.5rem; }}
        .header p {{ margin: 0; color: #94a3b8; font-size: 0.95rem; }}
        .container {{ max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 24px; }}
        .card {{ background: #1e293b; border-radius: 12px; padding: 18px; border: 1px solid #334155; }}
        .card-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
        .card-header h2 {{ margin: 0; font-size: 1.2rem; }}
        .meta {{ font-size: 0.85rem; color: #94a3b8; }}
        .badge {{ padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.95rem; color: #fff; }}
        .rules {{ background: #0f172a; padding: 10px 14px; border-radius: 8px; font-family: monospace; font-size: 0.85rem; color: #cbd5e1; overflow-x: auto; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>POC Volumetric Scanner — Radiografia EOD</h1>
        <p>Ultimo aggiornamento: <strong>{timestamp_str}</strong> | Regime Macro: <strong>{macro_label}</strong> | Barre verdi istogramma = Inefficienze LVN (&lt;15%)</p>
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
