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

TOOLTIPS = {
    "macro_vix": (
        "Regime Macro (VIX / VIX3M)",
        "Rapporto tra volatilità implicita a 30 giorni (VIX) e a 3 mesi (VIX3M).",
        "Se supera 1,05 (backwardation) segnala panico: riduce l'aggressività o ferma i nuovi ingressi."
    ),
    "above_poc": (
        "Titoli Sopra POC Ancorato",
        "Numero di strumenti in watchlist che chiudono sopra il loro Point of Control ancorato.",
        "Misura la salute generale della watchlist: stare sopra il POC indica controllo dei compratori."
    ),
    "squeeze": (
        "Compressione Volatilità (Squeeze)",
        "Condizione in cui la volatilità breve (ATR5) scende sotto quella media (ATR14).",
        "La compressione precede spesso movimenti direzionali esplosivi con rischio iniziale contenuto."
    ),
    "best_setup": (
        "Miglior Setup Attuale (Score 0/6 – 6/6)",
        "Titolo con il punteggio più alto sulle 6 regole del metodo Rea–Coletti.",
        "Permette di concentrare subito l'attenzione sui candidati più vicini all'operatività."
    ),
    "anchor": (
        "Ancoraggio Dinamico",
        "Punto di partenza automatico del Volume Profile: picco massimo se in drawdown (<= -10%), minimo della gamba se in trend rialzista.",
        "Evita che vecchi cicli storici falsino la scala dei volumi, isolando solo l'attuale fase di mercato."
    ),
    "drawdown": (
        "Drawdown dal Massimo",
        "Distanza percentuale della chiusura attuale rispetto al massimo del periodo analizzato.",
        "Cerchiamo correzioni di almeno -10% per evitare di comprare su massimi estesi."
    ),
    "poc_anc": (
        "POC Ancorato (Locale)",
        "Livello di prezzo con il maggior volume scambiato dalla data di ancoraggio dinamico.",
        "Rappresenta il vero prezzo di consenso istituzionale del movimento attuale e funge da pavimento."
    ),
    "poc_maestro": (
        "POC Maestro (Storico)",
        "Livello con il maggior volume scambiato sull'intero storico scaricato dal foglio Watchlist.",
        "Fornisce il riferimento strutturale di lungo periodo per verificare se i volumi stanno migrando."
    ),
    "dev_poc": (
        "Developing POC",
        "Linea tratteggiata a gradini che traccia l'evoluzione giorno per giorno del POC dall'ancoraggio.",
        "Mostra visivamente la migrazione dei volumi sotto il prezzo (segnale di accumulazione)."
    ),
    "tp1": (
        "TP1 (VAH / Cambio Momentum)",
        "Parte alta della Value Area 70% (VAH) del Volume Profile ancorato.",
        "Primo target logico dove il mercato incontra equilibrio e conviene alleggerire o proteggere il trade."
    ),
    "tp2": (
        "TP2 (Inefficienza LVN < 15%)",
        "Low Volume Node: vuoto volumetrico sopra il prezzo con scambi inferiori al 15% del POC.",
        "Il prezzo tende ad attraversare velocemente i vuoti di volume per chiudere l'inefficienza della discesa."
    ),
    "vol_ma20": (
        "Volumi Daily + Media 20g",
        "Istogramma dei volumi giornalieri confrontato con la loro media mobile a 20 sedute.",
        "Conferma se un rimbalzo o un breakout è sostenuto da vera partecipazione istituzionale."
    ),
    "r1": (
        "R1 — Test POC + Drawdown <= -10%",
        "Verifica che il titolo sia in correzione almeno del -10% e stia testando la fascia attorno al POC.",
        "Filtra solo titoli a sconto che stanno reagendo su un supporto volumetrico chiave."
    ),
    "r2": (
        "R2 — Shift POC sotto il prezzo",
        "Controlla che il prezzo sia sopra il POC ancorato e che questo non sia distante dai volumi maestri.",
        "Conferma che gli scambi recenti stanno costruendo supporto sotto il titolo anziché resistenza sopra."
    ),
    "r3": (
        "R3 — Squeeze + Swing / Breakout",
        "Combina compressione ATR (ATR5 < ATR14), tenuta dei minimi recenti e breakout di breve periodo.",
        "Individua il momento esatto in cui il titolo esce dalla congestione con spinta direzionale."
    ),
    "r4": (
        "R4 — Picco Volumi + CLV >= 0,50",
        "Richiede volumi sopra la media 20g e candela con chiusura nella metà superiore (anti-stoppino).",
        "Distingue la pressione in acquisto reale dai falsi strappi subito venduti in giornata."
    ),
    "r5": (
        "R5 — Forza Settore (> SMA 200)",
        "Verifica che l'ETF settoriale di riferimento quoti sopra la propria media mobile a 200 giorni.",
        "Aumenta le probabilità di successo operando a favore del trend strutturale del settore."
    ),
    "r6": (
        "R6 — Confluenza AVWAP",
        "Confronta il prezzo con l'Anchored VWAP calcolato dalla data di ancoraggio.",
        "Indica che in media chi ha comprato dall'inizio del movimento è in profitto e controlla il trend."
    ),
    "tranche": (
        "Ingressi Scaglionati (1/3 Posizione)",
        "Calcola quote e controvalore per la prima di 3 tranche, rispettando sia il rischio massimo sia il tetto di 1/3 del capitale.",
        "Riduce il rischio di timing sul primo ingresso e permette di costruire la posizione solo su conferma."
    ),
    "stop_loss": (
        "Stop Loss Strutturale",
        "Livello di invalidazione calcolato come POC meno 1×ATR14.",
        "Posiziona lo stop sotto il supporto volumetrico lasciando respiro al rumore giornaliero."
    ),
    "rr": (
        "Rapporto Rischio / Rendimento (R/R)",
        "Rapporto tra il potenziale guadagno fino a TP1 e la perdita massima fino allo Stop Loss.",
        "Aiuta a scartare ingressi tardivi dove il margine fino al primo target non giustifica il rischio."
    ),
}


def info_icon(key: str) -> str:
    if key not in TOOLTIPS:
        return ""
    title, what, why = TOOLTIPS[key]
    esc = lambda s: s.replace('"', "&quot;")
    return (
        f'<button type="button" class="info-btn" '
        f'data-title="{esc(title)}" data-what="{esc(what)}" data-why="{esc(why)}" '
        f'aria-label="Info {esc(title)}">i</button>'
    )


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
    """Calcola la traiettoria giorno per giorno del POC dall'ancoraggio fino a oggi."""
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
        start_15d = (datetime.date.today() - datetime.timedelta(days=15)).isoformat()
        vix_df = download_clean_history("^VIX", start_15d)
        vix3m_df = download_clean_history("^VIX3M", start_15d)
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

        up_color = "rgba(56, 189, 248, 0.82)" if is_poc else "rgba(6, 182, 212, 0.36)"
        dn_color = "rgba(244, 63, 94, 0.82)" if is_poc else "rgba(236, 72, 153, 0.36)"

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
                row=1,
                col=1,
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
                row=1,
                col=1,
            )


def add_non_overlapping_right_tags(fig, x_last, y_low, y_high, tags):
    """Posiziona le targhette sul bordo destro evitando sovrapposizioni verticali."""
    visible_tags = [t for t in tags if y_low <= t["y"] <= y_high]
    visible_tags.sort(key=lambda item: item["y"])

    y_span = max(1e-6, y_high - y_low)
    min_gap_ratio = 0.036
    y_shifts = [0] * len(visible_tags)

    for i in range(1, len(visible_tags)):
        gap_ratio = (visible_tags[i]["y"] - visible_tags[i - 1]["y"]) / y_span
        if gap_ratio < min_gap_ratio:
            y_shifts[i - 1] = -10
            y_shifts[i] = 10

    for tag, shift in zip(visible_tags, y_shifts):
        fig.add_annotation(
            x=x_last,
            y=tag["y"],
            yshift=shift,
            text=tag["text"],
            showarrow=False,
            xanchor="left",
            font=dict(color=tag["fg"], size=tag.get("size", 10), family="monospace"),
            bgcolor=tag["bg"],
            borderpad=3,
            row=1,
            col=1,
        )


def build_html_report(charts_data, timestamp_str, macro_label, vix_ratio):
    os.makedirs(os.path.dirname(OUTPUT_HTML_PATH), exist_ok=True)
    html_blocks = []
    nav_pills = []

    above_poc_count = sum(1 for item in charts_data if item["close"] > item["poc_locale"])
    squeeze_count = sum(1 for item in charts_data if item["squeeze_ok"])
    best_item = max(charts_data, key=lambda x: x["score"]) if charts_data else None
    best_str = f"{best_item['ticker']} ({best_item['score']}/6)" if best_item else "N/D"

    macro_color = "#ef4444" if vix_ratio > 1.05 else ("#f59e0b" if vix_ratio >= 0.95 else "#10b981")

    for idx, item in enumerate(charts_data):
        df_full = item["df"]
        anchor_date = item["anchor_date"]
        anchor_type = item["anchor_type"]
        df_leg = df_full.loc[anchor_date:].copy()

        anchor_pos = df_full.index.get_loc(anchor_date)
        view_start_pos = max(0, anchor_pos - 20)
        df_view = df_full.iloc[view_start_pos:].copy()

        vp_vis_leg = compute_volume_profile(df_leg, num_bins=38)
        dev_poc_series = compute_developing_poc(df_leg, num_bins=32)
        avwap_leg = compute_avwap(df_leg)

        vol_ma20_series = df_view["Volume"].rolling(20, min_periods=1).mean()
        vol_colors = [
            "rgba(16, 185, 129, 0.72)" if c >= o else "rgba(239, 68, 68, 0.72)"
            for o, c in zip(df_view["Open"], df_view["Close"])
        ]

        x_first = df_view.index[0]
        x_last = df_view.index[-1]
        span_days = max(10, (x_last - x_first).days)
        x_right_pad = x_last + pd.Timedelta(days=int(span_days * 0.12))

        y_low = float(df_view["Low"].min()) * 0.96
        y_high = float(df_view["High"].max()) * 1.04

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.78, 0.22],
        )

        # 1. Fascia Value Area 70% (VAH - VAL) stile TradingView Pro
        if vp_vis_leg:
            val_p = max(y_low, vp_vis_leg["val"])
            vah_p = min(y_high, vp_vis_leg["vah"])
            if vah_p > val_p:
                fig.add_shape(
                    type="rect",
                    xref="x",
                    yref="y",
                    x0=anchor_date,
                    x1=x_last,
                    y0=val_p,
                    y1=vah_p,
                    fillcolor="rgba(56, 189, 248, 0.05)",
                    line=dict(width=0),
                    layer="below",
                    row=1,
                    col=1,
                )

        # 2. Linea verticale sottile di ancoraggio
        fig.add_shape(
            type="line",
            x0=anchor_date,
            x1=anchor_date,
            y0=y_low,
            y1=y_high,
            line=dict(color="rgba(148, 163, 184, 0.35)", width=1, dash="dot"),
            row=1,
            col=1,
        )

        # 3. Istogramma Fixed Range Volume Profile ancorato ad anchor_date
        add_overlay_volume_profile(fig, vp_vis_leg, anchor_date, x_last, max_width_ratio=0.34)

        # 4. Candele giapponesi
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
            ),
            row=1,
            col=1,
        )

        # 5. Linea a gradini tratteggiata del Developing POC
        if not dev_poc_series.empty:
            fig.add_trace(
                go.Scatter(
                    x=dev_poc_series.index,
                    y=dev_poc_series.values,
                    mode="lines",
                    line=dict(color="#eab308", width=1.8, dash="dot", shape="hv"),
                    name="Developing POC",
                ),
                row=1,
                col=1,
            )

        # 6. Anchored VWAP dalla data di ancoraggio
        fig.add_trace(
            go.Scatter(
                x=avwap_leg.index,
                y=avwap_leg.values,
                mode="lines",
                line=dict(color="#f97316", width=1.5),
                name=f"AVWAP ({float(avwap_leg.iloc[-1]):.2f})",
            ),
            row=1,
            col=1,
        )

        # 7. Pannello Inferiore: Volumi Giornalieri + Media 20g
        fig.add_trace(
            go.Bar(
                x=df_view.index,
                y=df_view["Volume"],
                marker_color=vol_colors,
                name="Volumi Daily",
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df_view.index,
                y=vol_ma20_series,
                mode="lines",
                line=dict(color="#f59e0b", width=1.3),
                name="Media Vol 20g",
            ),
            row=2,
            col=1,
        )

        # 8. Linea POC Dinamico + raccolta targhette bordo destro
        poc_leg = item["poc_locale"]
        fig.add_shape(
            type="line",
            x0=anchor_date,
            x1=x_last,
            y0=poc_leg,
            y1=poc_leg,
            line=dict(color="#ef4444", width=2.2, dash="solid"),
            row=1,
            col=1,
        )

        right_tags = [
            {"y": poc_leg, "text": f" POC {poc_leg:.2f} ", "fg": "#ffffff", "bg": "#ef4444", "size": 11},
            {"y": item["close"], "text": f" {item['close']:.2f} ", "fg": "#ffffff", "bg": "#475569", "size": 11},
        ]

        # 9. Target 1 (Cambio Momentum / VAH)
        tp1 = item["tp1"]
        if y_low <= tp1 <= y_high and abs(tp1 - poc_leg) / poc_leg > 0.015:
            fig.add_shape(
                type="line",
                x0=anchor_date,
                x1=x_last,
                y0=tp1,
                y1=tp1,
                line=dict(color="#38bdf8", width=1.3, dash="dash"),
                row=1,
                col=1,
            )
            right_tags.append({"y": tp1, "text": f" TP1 {tp1:.2f} ", "fg": "#0f172a", "bg": "#38bdf8", "size": 10})

        # 10. Target 2 (Chiusura Inefficienza LVN)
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
                row=1,
                col=1,
            )
            right_tags.append({"y": tp2, "text": f" TP2 LVN {tp2:.2f} ", "fg": "#0f172a", "bg": "#10b981", "size": 10})

        add_non_overlapping_right_tags(fig, x_last, y_low, y_high, right_tags)

        fig.update_layout(
            height=640,
            template="plotly_dark",
            paper_bgcolor="#131722",
            plot_bgcolor="#131722",
            margin=dict(l=16, r=118, t=30, b=24),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=11)),
            hovermode="x unified",
        )
        fig.update_xaxes(
            range=[x_first, x_right_pad],
            rangeslider=dict(visible=False),
            showgrid=True,
            gridcolor="rgba(255,255,255,0.05)",
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor="rgba(148, 163, 184, 0.4)",
            spikethickness=1,
        )
        fig.update_yaxes(
            range=[y_low, y_high],
            side="right",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.06)",
            showspikes=True,
            spikemode="across",
            spikecolor="rgba(148, 163, 184, 0.4)",
            spikethickness=1,
            row=1,
            col=1,
        )
        fig.update_yaxes(
            side="right",
            showgrid=False,
            nticks=3,
            row=2,
            col=1,
        )

        chart_html = fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if not html_blocks else False,
            config={"displaylogo": False, "responsive": True},
        )

        badge_color = "#10b981" if item["score"] >= 5 else ("#f59e0b" if item["score"] >= 3 else "#64748b")
        anchor_str = anchor_date.strftime("%Y-%m-%d")
        anchor_desc = "Picco Discesa" if anchor_type == "DISCESA_DA_MAX" else "Minimo Gamba"
        tp2_str = f"{tp2:.2f}" if tp2 is not None else "N/D"
        safe_id = f"card-{idx}"

        nav_pills.append(
            f'<a href="#{safe_id}" class="nav-pill"><span>{item["ticker"]}</span>'
            f'<span class="nav-score" style="background:{badge_color};">{item["score"]}/6</span></a>'
        )

        rules_pills_html = "".join([
            f'<span class="rule-chip {"rule-ok" if r["ok"] else "rule-no"}">'
            f'{"✓" if r["ok"] else "✕"} {r["label"]} {info_icon(f"r{i+1}")}</span>'
            for i, r in enumerate(item["rules_list"])
        ])

        stop_loss_val = round(item["stop_loss"], 2)
        tp2_num = round(tp2, 2) if tp2 is not None else round(tp1 * 1.05, 2)

        card = f"""
        <div class="card ticker-card" id="{safe_id}" data-score="{item['score']}">
            <div class="card-header">
                <div>
                    <h2>{item['ticker']} — {item['nome']} <span class="price-pill">{item['close']:.2f}</span></h2>
                    <div class="kpi-strip">
                        <span>Ancoraggio {info_icon("anchor")}: <strong>{anchor_desc} ({anchor_str})</strong></span>
                        <span>Drawdown {info_icon("drawdown")}: <strong>{item['drawdown_pct']:.1f}%</strong></span>
                        <span style="color:#f87171;">POC Ancorato {info_icon("poc_anc")}: <strong>{poc_leg:.2f}</strong></span>
                        <span style="color:#94a3b8;">POC Maestro {info_icon("poc_maestro")}: <strong>{item['poc_maestro']:.2f}</strong></span>
                        <span style="color:#34d399;">TP1 {info_icon("tp1")}: <strong>{tp1:.2f}</strong> | TP2 (LVN) {info_icon("tp2")}: <strong>{tp2_str}</strong></span>
                    </div>
                </div>
                <div class="badge" style="background:{badge_color};">Score {item['score']}/6</div>
            </div>

            <div class="rules-grid">{rules_pills_html}</div>

            <div class="risk-box" data-price="{item['close']:.4f}" data-stop="{stop_loss_val:.4f}" data-tp1="{tp1:.4f}" data-tp2="{tp2_num:.4f}">
                <div class="risk-title">📐 Calcolatore Rapido 1° Ingresso (1/3 Posizione) {info_icon("tranche")}</div>
                <div class="risk-controls">
                    <label>Capitale (€): <input type="number" class="cap-input" value="10000" step="500" min="500"></label>
                    <label>Rischio Max (%): <input type="number" class="risk-input" value="1.0" step="0.25" min="0.25" max="5"></label>
                    <div class="risk-out">
                        <span>Stop Loss (POC - 1×ATR) {info_icon("stop_loss")}: <strong>{stop_loss_val:.2f}</strong></span>
                        <span>Quote 1° Tranche: <strong class="out-shares">-</strong></span>
                        <span>Controvalore: <strong class="out-val">-</strong></span>
                        <span>R/R su TP1 {info_icon("rr")}: <strong class="out-rr">-</strong></span>
                    </div>
                </div>
            </div>

            {chart_html}
        </div>
        """
        html_blocks.append(card)

    full_page = f"""<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>POC Volumetric Scanner — Terminale Quantitativo EOD</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0e14; color: #f8fafc; margin: 0; padding: 0 16px 32px 16px; }}
        .topbar {{ position: sticky; top: 0; z-index: 100; background: rgba(11, 14, 20, 0.94); backdrop-filter: blur(8px); border-bottom: 1px solid #2a2e39; padding: 10px 16px; margin: 0 -16px 18px -16px; }}
        .topbar-inner {{ max-width: 1440px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
        .nav-group, .view-group {{ display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }}
        .nav-pill {{ display: inline-flex; align-items: center; gap: 6px; background: #131722; border: 1px solid #2a2e39; color: #e2e8f0; text-decoration: none; padding: 5px 10px; border-radius: 6px; font-size: 0.84rem; font-weight: 600; transition: 0.15s; }}
        .nav-pill:hover {{ border-color: #38bdf8; color: #fff; }}
        .nav-score {{ padding: 1px 6px; border-radius: 4px; font-size: 0.75rem; color: #fff; }}
        .btn-toggle {{ background: #1e222d; border: 1px solid #2a2e39; color: #cbd5e1; padding: 6px 12px; border-radius: 6px; font-size: 0.82rem; font-weight: 600; cursor: pointer; transition: 0.15s; }}
        .btn-toggle:hover, .btn-toggle.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; }}

        .header {{ max-width: 1440px; margin: 0 auto 18px auto; background: #131722; padding: 18px 22px; border-radius: 10px; border: 1px solid #2a2e39; }}
        .header h1 {{ margin: 0 0 6px 0; font-size: 1.45rem; }}
        .header p {{ margin: 0; color: #94a3b8; font-size: 0.9rem; }}
        .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 14px; }}
        .sum-box {{ background: #0b0e14; border: 1px solid #1e222d; border-radius: 8px; padding: 12px 14px; }}
        .sum-label {{ font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }}
        .sum-val {{ font-size: 1.15rem; font-weight: 700; margin-top: 4px; font-family: monospace; }}
        .legend-bar {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 14px; padding-top: 12px; border-top: 1px solid #1e222d; font-size: 0.83rem; color: #cbd5e1; }}

        .container {{ max-width: 1440px; margin: 0 auto; display: grid; grid-template-columns: 1fr; gap: 22px; }}
        .container.grid-2col {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        @media (max-width: 1100px) {{ .container.grid-2col {{ grid-template-columns: 1fr; }} }}

        .card {{ background: #131722; border-radius: 10px; padding: 16px; border: 1px solid #2a2e39; }}
        .card-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
        .card-header h2 {{ margin: 0 0 6px 0; font-size: 1.18rem; display: flex; align-items: center; gap: 10px; }}
        .price-pill {{ background: #2a2e39; padding: 3px 10px; border-radius: 6px; font-size: 0.95rem; font-family: monospace; }}
        .kpi-strip {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.85rem; color: #94a3b8; }}
        .badge {{ padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.92rem; color: #fff; }}

        .rules-grid {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
        .rule-chip {{ display: inline-flex; align-items: center; padding: 4px 9px; border-radius: 5px; font-size: 0.78rem; font-family: monospace; font-weight: 600; }}
        .rule-ok {{ background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }}
        .rule-no {{ background: #0b0e14; color: #64748b; border: 1px solid #1e222d; }}

        .risk-box {{ background: #0b0e14; border: 1px solid #1e222d; border-radius: 8px; padding: 10px 14px; margin-bottom: 12px; }}
        .risk-title {{ font-size: 0.8rem; font-weight: 700; color: #38bdf8; margin-bottom: 6px; }}
        .risk-controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; font-size: 0.82rem; color: #cbd5e1; }}
        .risk-controls input {{ width: 76px; background: #131722; border: 1px solid #2a2e39; color: #fff; padding: 3px 6px; border-radius: 4px; font-family: monospace; }}
        .risk-out {{ display: flex; flex-wrap: wrap; gap: 14px; font-family: monospace; }}
        .risk-out strong {{ color: #f8fafc; }}

        .info-btn {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 15px;
            height: 15px;
            margin-left: 4px;
            border-radius: 50%;
            border: 1px solid #64748b;
            background: transparent;
            color: #94a3b8;
            font-family: Georgia, serif;
            font-size: 10px;
            font-style: italic;
            font-weight: 700;
            cursor: pointer;
            vertical-align: middle;
            transition: all 0.15s ease;
            padding: 0;
            line-height: 1;
        }}
        .info-btn:hover, .info-btn.active {{
            border-color: #3b82f6;
            color: #60a5fa;
            background: rgba(59, 130, 246, 0.15);
        }}
        #global-tooltip {{
            position: fixed;
            z-index: 9999;
            display: none;
            max-width: 340px;
            padding: 14px 16px;
            border-radius: 10px;
            background: #0f172a;
            border: 1px solid #3b82f6;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.72);
            color: #e2e8f0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 13px;
            line-height: 1.45;
            pointer-events: none;
        }}
        #global-tooltip.visible {{ display: block; }}
        #global-tooltip .tt-title {{
            font-weight: 700;
            font-size: 14px;
            color: #ffffff;
            margin-bottom: 8px;
        }}
        #global-tooltip .tt-row {{ margin-bottom: 6px; }}
        #global-tooltip .tt-row:last-child {{ margin-bottom: 0; }}
        #global-tooltip strong {{ color: #f8fafc; }}
    </style>
</head>
<body>
    <div class="topbar">
        <div class="topbar-inner">
            <div class="nav-group">
                <strong style="font-size:0.88rem; color:#94a3b8;">Watchlist:</strong>
                {''.join(nav_pills)}
            </div>
            <div class="view-group">
                <button class="btn-toggle" id="btn-filter-setup" onclick="toggleFilterSetup()">🎯 Solo Setup ≥ 4/6</button>
                <button class="btn-toggle active" id="btn-1col" onclick="setGridCols(1)">1 Colonna</button>
                <button class="btn-toggle" id="btn-2col" onclick="setGridCols(2)">Griglia 2×2</button>
            </div>
        </div>
    </div>

    <div class="header">
        <h1>POC Volumetric Scanner — Terminale Quantitativo EOD</h1>
        <p>Ultimo aggiornamento: <strong>{timestamp_str}</strong></p>

        <div class="summary-grid">
            <div class="sum-box">
                <div class="sum-label">Regime Macro (VIX/VIX3M) {info_icon("macro_vix")}</div>
                <div class="sum-val" style="color:{macro_color};">{macro_label}</div>
            </div>
            <div class="sum-box">
                <div class="sum-label">Titoli Sopra POC Ancorato {info_icon("above_poc")}</div>
                <div class="sum-val">{above_poc_count} / {len(charts_data)}</div>
            </div>
            <div class="sum-box">
                <div class="sum-label">Compressione Volatilità (Squeeze) {info_icon("squeeze")}</div>
                <div class="sum-val" style="color:#38bdf8;">{squeeze_count} / {len(charts_data)}</div>
            </div>
            <div class="sum-box">
                <div class="sum-label">Miglior Setup Attuale {info_icon("best_setup")}</div>
                <div class="sum-val" style="color:#10b981;">{best_str}</div>
            </div>
        </div>

        <div class="legend-bar">
            <span>🟦🟥 Fixed Range Volume Profile {info_icon("anchor")}</span>
            <span style="color:#eab308;">┅┅ Developing POC {info_icon("dev_poc")}</span>
            <span style="color:#ef4444;">━━ POC Attuale {info_icon("poc_anc")}</span>
            <span style="color:#38bdf8;">┅┅ TP1 (VAH / Momentum) {info_icon("tp1")}</span>
            <span style="color:#10b981;">░ TP2 (Inefficienza LVN) {info_icon("tp2")}</span>
            <span style="color:#f59e0b;">━━ Volumi Daily + Media 20g {info_icon("vol_ma20")}</span>
        </div>
    </div>

    <div class="container" id="cards-container">
        {''.join(html_blocks)}
    </div>

    <div id="global-tooltip" role="tooltip"></div>

    <script>
        let filterActive = false;

        function toggleFilterSetup() {{
            filterActive = !filterActive;
            const btn = document.getElementById('btn-filter-setup');
            btn.classList.toggle('active', filterActive);
            document.querySelectorAll('.ticker-card').forEach(card => {{
                const score = parseInt(card.getAttribute('data-score') || '0', 10);
                card.style.display = (filterActive && score < 4) ? 'none' : 'block';
            }});
            resizeAllCharts();
        }}

        function setGridCols(cols) {{
            const container = document.getElementById('cards-container');
            document.getElementById('btn-1col').classList.toggle('active', cols === 1);
            document.getElementById('btn-2col').classList.toggle('active', cols === 2);
            if (cols === 2) {{
                container.classList.add('grid-2col');
            }} else {{
                container.classList.remove('grid-2col');
            }}
            setTimeout(resizeAllCharts, 80);
        }}

        function resizeAllCharts() {{
            if (window.Plotly) {{
                document.querySelectorAll('.js-plotly-plot').forEach(plot => {{
                    window.Plotly.Plots.resize(plot);
                }});
            }}
        }}

        function recalcRiskBox(box) {{
            const price = parseFloat(box.getAttribute('data-price'));
            const stop = parseFloat(box.getAttribute('data-stop'));
            const tp1 = parseFloat(box.getAttribute('data-tp1'));
            const cap = parseFloat(box.querySelector('.cap-input').value) || 0;
            const riskPct = parseFloat(box.querySelector('.risk-input').value) || 1;

            const maxLossEur = cap * (riskPct / 100.0);
            const riskPerShare = Math.max(price * 0.01, price - stop);
            const maxSharesByRisk = Math.floor(maxLossEur / riskPerShare);
            const maxSharesByTranche = Math.floor((cap / 3.0) / price);
            const shares = Math.max(0, Math.min(maxSharesByRisk, maxSharesByTranche));
            const orderVal = shares * price;
            const rr = riskPerShare > 0 ? ((tp1 - price) / riskPerShare) : 0;

            box.querySelector('.out-shares').textContent = shares + ' quote';
            box.querySelector('.out-val').textContent = orderVal.toFixed(0) + ' €';
            box.querySelector('.out-rr').textContent = rr > 0 ? rr.toFixed(2) + 'x' : 'N/D';
        }}

        document.querySelectorAll('.risk-box').forEach(box => {{
            recalcRiskBox(box);
            box.querySelectorAll('input').forEach(inp => {{
                inp.addEventListener('input', () => recalcRiskBox(box));
            }});
        }});

        (() => {{
            const tip = document.getElementById('global-tooltip');
            let pinned = null;

            function showTip(btn) {{
                tip.innerHTML =
                    '<div class="tt-title">' + btn.dataset.title + '</div>' +
                    '<div class="tt-row"><strong>Cos&#39;è:</strong> ' + btn.dataset.what + '</div>' +
                    '<div class="tt-row"><strong>Perché lo usiamo:</strong> ' + btn.dataset.why + '</div>';
                tip.classList.add('visible');

                const r = btn.getBoundingClientRect();
                const tw = tip.offsetWidth;
                const th = tip.offsetHeight;
                let left = r.left + r.width / 2 - tw / 2;
                let top = r.bottom + 8;

                if (left < 12) left = 12;
                if (left + tw > window.innerWidth - 12) left = window.innerWidth - tw - 12;
                if (top + th > window.innerHeight - 12) top = r.top - th - 8;

                tip.style.left = left + 'px';
                tip.style.top = top + 'px';
            }}

            function hideTip() {{
                tip.classList.remove('visible');
                if (pinned) {{
                    pinned.classList.remove('active');
                    pinned = null;
                }}
            }}

            document.addEventListener('mouseover', e => {{
                const btn = e.target.closest('.info-btn');
                if (btn && !pinned) showTip(btn);
            }});
            document.addEventListener('mouseout', e => {{
                if (e.target.closest('.info-btn') && !pinned) tip.classList.remove('visible');
            }});
            document.addEventListener('click', e => {{
                const btn = e.target.closest('.info-btn');
                if (btn) {{
                    e.stopPropagation();
                    if (pinned === btn) {{ hideTip(); return; }}
                    if (pinned) pinned.classList.remove('active');
                    pinned = btn;
                    btn.classList.add('active');
                    showTip(btn);
                }} else if (pinned) {{
                    hideTip();
                }}
            }});
            window.addEventListener('scroll', () => {{ if (pinned) hideTip(); }}, {{ passive: true }});
        }})();
    </script>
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
    start_365d = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()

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

        # Regola 1: Prezzo sopra POC con drawdown adeguato (<= -10%) e test entro fascia ATR
        ref_poc = poc_anchored if anchor_type == "DISCESA_DA_MAX" else poc_maestro
        fascia_max = ref_poc + (cfg["Mult_Fascia_POC"] * atr14)
        fascia_min = ref_poc - (cfg["Mult_Stop_ATR"] * atr14)
        in_fascia_test = (low_today <= fascia_max) and (close_today >= fascia_min)
        not_at_highs = drawdown_pct <= -10.0
        r1_ok = (close_today > ref_poc) and in_fascia_test and not_at_highs

        # Regola 2: Shift Volumetrico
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
            df_sec = download_clean_history(etf_settore, start_365d)
            if len(df_sec) >= 200:
                sma200 = float(df_sec["Close"].rolling(200).mean().iloc[-1])
                r5_ok = float(df_sec["Close"].iloc[-1]) > sma200

        # Regola 6: Confluenza Anchored VWAP
        tol_avwap = cfg["Tolleranza_AVWAP_ATR"] * atr14
        r6_ok = close_today >= (avwap_last - tol_avwap)

        score = sum([r1_ok, r2_ok, r3_ok, r4_ok, r5_ok, r6_ok])
        if not anti_pesca_ok and score >= 5:
            score = 4

        tp1 = vp_anchored["vah"]
        lvn_above = sorted([lvl for lvl in vp_anchored["lvn_levels"] if lvl > close_today * 1.01])
        tp2_lvn = lvn_above[0] if lvn_above else None

        rules_list = [
            {"label": f"R1 Test+DD ({drawdown_pct:.0f}%)", "ok": r1_ok},
            {"label": f"R2 Shift POC ({poc_anchored:.2f})", "ok": r2_ok},
            {"label": "R3 Squeeze+Swing", "ok": r3_ok},
            {"label": f"R4 Vol+CLV ({clv:.2f})", "ok": r4_ok},
            {"label": "R5 Settore >200", "ok": r5_ok},
            {"label": "R6 Sopra AVWAP", "ok": r6_ok},
        ]

        dettaglio = " | ".join([f"{r['label']}:{'OK' if r['ok'] else 'NO'}" for r in rules_list])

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
            "stop_loss": fascia_min,
            "squeeze_ok": squeeze_ok,
            "tp1": tp1,
            "tp2_lvn": tp2_lvn,
            "score": score,
            "rules_list": rules_list,
            "dettaglio": dettaglio,
        })

    if alerts_to_append:
        ws_storico.append_rows(alerts_to_append, value_input_option="USER_ENTERED")
        print(f"Aggiunti {len(alerts_to_append)} alert in Storico_Alert.")

    if charts_data:
        build_html_report(charts_data, now_utc, macro_label, vix_ratio)


if __name__ == "__main__":
    main()
