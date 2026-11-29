import os
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf
import gspread
from google.oauth2.service_account import Credentials

SHEET_ID = "1Mc56hYRsXnFRIISyWmhR1BUhdNt4Shw6Vla6A8g0ct4"
BINS = 24


def get_gspread_client():
    creds_json = os.environ.get("GOOGLE_CREDENTIALS_JSON")
    if not creds_json:
        raise ValueError("Secret GOOGLE_CREDENTIALS_JSON mancante.")
    creds_dict = json.loads(creds_json)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    return gspread.authorize(creds)


def fetch_ohlcv(ticker: str, start_date: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start_date, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def compute_volume_profile(df: pd.DataFrame, bins: int = BINS):
    low_min = float(df["Low"].min())
    high_max = float(df["High"].max())
    if high_max <= low_min:
        return low_min, []

    edges = np.linspace(low_min, high_max, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vol_hist = np.zeros(bins)

    typical = ((df["High"] + df["Low"] + df["Close"]) / 3.0).values
    vols = df["Volume"].values

    idx = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    for i, v in zip(idx, vols):
        vol_hist[i] += v

    poc_idx = int(np.argmax(vol_hist))
    poc_price = float(centers[poc_idx])
    max_vol = float(vol_hist[poc_idx])

    lvn_above = [
        float(centers[i])
        for i in range(poc_idx + 1, bins)
        if max_vol > 0 and vol_hist[i] < 0.15 * max_vol
    ]
    return poc_price, lvn_above


def compute_avwap(df: pd.DataFrame) -> float:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    cum_vol = df["Volume"].cumsum()
    if cum_vol.iloc[-1] <= 0:
        return float(df["Close"].iloc[-1])
    avwap = (typical * df["Volume"]).cumsum() / cum_vol
    return float(avwap.iloc[-1])


def compute_atr(df: pd.DataFrame, window: int = 14) -> float:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(window=window).mean().iloc[-1]
    return float(atr) if not np.isnan(atr) else float((high - low).mean())


def get_macro_regime():
    try:
        vix_df = fetch_ohlcv("^VIX", "2025-01-01")
        vix3m_df = fetch_ohlcv("^VIX3M", "2025-01-01")
        spy_df = fetch_ohlcv("SPY", "2024-06-01")

        vix = float(vix_df["Close"].iloc[-1])
        vix3m = float(vix3m_df["Close"].iloc[-1])
        ratio = vix / vix3m if vix3m > 0 else 1.0

        spy_close = float(spy_df["Close"].iloc[-1])
        spy_sma200 = float(spy_df["Close"].rolling(200).mean().iloc[-1])
        spy_bull = spy_close > spy_sma200

        if ratio > 1.05:
            label = f"PANICO (VIX/VIX3M={ratio:.2f} - Solo 1/3 size)"
        elif ratio > 0.98:
            label = f"CAUTELA (VIX/VIX3M={ratio:.2f})"
        else:
            label = f"CONTANGO SANO (VIX/VIX3M={ratio:.2f})"

        return {
            "ratio": ratio,
            "spy_bull": spy_bull,
            "label": label,
        }
    except Exception as e:
        return {
            "ratio": 1.0,
            "spy_bull": True,
            "label": f"N/D ({e})",
        }


def check_sector_trend(sector_ticker: str) -> bool:
    if not sector_ticker or sector_ticker.strip().upper() in ("", "N/D", "-"):
        return True
    df = fetch_ohlcv(sector_ticker.strip(), "2024-06-01")
    if len(df) < 200:
        return True
    sma200 = float(df["Close"].rolling(200).mean().iloc[-1])
    return float(df["Close"].iloc[-1]) > sma200


def main():
    print("Avvio connessione a Google Sheets...")
    gc = get_gspread_client()
    sh = gc.open_by_key(SHEET_ID)

    prof_rows = sh.worksheet("Parametri_Profili").get_all_records()
    profiles = {row["Profilo_Asset"]: row for row in prof_rows}

    ws_watch = sh.worksheet("Watchlist")
    watchlist = ws_watch.get_all_records()
    ws_storico = sh.worksheet("Storico_Alert")

    print("Scaricamento dati macro VIX / SPY...")
    macro = get_macro_regime()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for idx, item in enumerate(watchlist, start=2):
        attivo = str(item.get("Attivo", "")).strip().upper()
        if attivo != "SI":
            continue

        ticker = str(item["Ticker"]).strip()
        nome = str(item.get("Nome", ticker)).strip()
        profilo_nome = str(item.get("Profilo_Asset", "ETF_Indice")).strip()
        start_poc = str(item.get("Data_Inizio_POC", "2024-01-01")).strip()
        etf_settore = str(item.get("ETF_Settore", "")).strip()

        print(f"Analisi {ticker} ({nome})...")
        p = profiles.get(profilo_nome)
        if not p:
            continue

        df = fetch_ohlcv(ticker, start_poc)
        if len(df) < 25:
            print(f"Dati insufficienti per {ticker}")
            continue

        close = float(df["Close"].iloc[-1])
        high = float(df["High"].iloc[-1])
        low = float(df["Low"].iloc[-1])
        vol = float(df["Volume"].iloc[-1])
        vol_sma20 = float(df["Volume"].rolling(20).mean().iloc[-1])

        poc, lvn_list = compute_volume_profile(df, BINS)
        avwap = compute_avwap(df)
        atr = compute_atr(df, int(p["Finestra_ATR"]))

        dist_poc_pct = ((close - poc) / poc) * 100.0 if poc > 0 else 0.0
        fascia_atr = float(p["Mult_Fascia_POC"]) * atr

        r1_test_poc = (close >= poc) and ((low - poc) <= fascia_atr)
        r2_close_above = close > poc

        n_min = int(p["Giorni_No_Min"])
        n_brk = int(p["Giorni_Breakout"])
        recent_lows = df["Low"].iloc[-n_min:]
        no_new_low = float(recent_lows.iloc[-1]) > float(recent_lows.min()) or (
            recent_lows.idxmin() != recent_lows.index[-1]
        )
        prev_high_max = float(df["High"].iloc[-(n_brk + 1) : -1].max())
        r3_swing = no_new_low and (close > prev_high_max)

        day_range = high - low
        clv = (((close - low) - (high - close)) / day_range) if day_range > 0 else 0.0
        r4_vol_clv = (vol >= float(p["Mult_Volumi_20g"]) * vol_sma20) and (
            clv >= float(p["Soglia_CLV_Min"])
        )

        r5_sector = check_sector_trend(etf_settore)

        tol_avwap = float(p["Tolleranza_AVWAP_ATR"]) * atr
        r6_avwap = abs(close - avwap) <= tol_avwap

        rules = [r1_test_poc, r2_close_above, r3_swing, r4_vol_clv, r5_sector, r6_avwap]
        score = sum(1 for r in rules if r)
        min_score = int(p["Score_Minimo_Alert"])

        target_lvn = f"{lvn_list[0]:.2f}" if lvn_list else "N/D"
        dettaglio = (
            f"R1(Test):{'OK' if r1_test_poc else 'NO'} | "
            f"R2(Close>POC):{'OK' if r2_close_above else 'NO'} | "
            f"R3(Swing):{'OK' if r3_swing else 'NO'} | "
            f"R4(Vol+CLV={clv:.2f}):{'OK' if r4_vol_clv else 'NO'} | "
            f"R5(Settore):{'OK' if r5_sector else 'NO'} | "
            f"R6(AVWAP):{'OK' if r6_avwap else 'NO'}"
        )

        # Aggiorna il cruscotto live nella scheda Watchlist (colonne K:Q)
        ws_watch.update(
            f"K{idx}:Q{idx}",
            [[
                now_str,
                round(close, 2),
                round(poc, 2),
                round(avwap, 2),
                f"{score}/6",
                macro["label"],
                dettaglio,
            ]],
        )

        if score >= min_score:
            ws_storico.append_row(
                [
                    now_str,
                    ticker,
                    "ALERT_OPERATIVO_5_6",
                    f"{score}/6",
                    round(close, 4),
                    round(poc, 4),
                    round(avwap, 4),
                    f"{dist_poc_pct:.2f}%",
                    target_lvn,
                    macro["label"],
                    dettaglio,
                ]
            )

    print("Scansione completata e foglio Google aggiornato con successo.")


if __name__ == "__main__":
    main()
