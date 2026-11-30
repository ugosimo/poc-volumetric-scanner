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

    for l, h, c, v in zip(df_leg["Low"].values, df_leg["High
