# -*- coding: utf-8 -*-
"""Świece 1m BTCUSDT (spot) z publicznego archiwum Binance -> jeden plik parquet na rok.
Uruchomienie: python pobierz_btc.py      (wymaga: requests, pandas, pyarrow)"""
import hashlib
import io
import zipfile

import pandas as pd
import requests

SYMBOL, START, END = 'BTCUSDT', '2022-12', '2026-11'
BASE = f'https://data.binance.vision/data/spot/monthly/klines/{SYMBOL}/1m'


def pobierz(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def miesiac(p):
    name = f'{SYMBOL}-1m-{p}.zip'
    blob = pobierz(f'{BASE}/{name}')
    if hashlib.sha256(blob).hexdigest() != pobierz(f'{BASE}/{name}.CHECKSUM').decode().split()[0]:
        raise ValueError(f'zła suma kontrolna: {name}')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    # część plików może mieć nagłówek; kolumny 0-5: czas otwarcia, open, high, low, close, volume
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(6), skiprows=int(not raw[:1].isdigit()),
                     names=['ts', 'open', 'high', 'low', 'close', 'volume'])
    # czas: milisekundy, a od 2025 mikrosekundy
    df['ts'] = pd.to_datetime(df['ts'].where(df['ts'] < 10 ** 14, df['ts'] // 1000), unit='ms', utc=True)
    print(p, len(df), 'świec', flush=True)
    return df


if __name__ == '__main__':
    okresy = pd.period_range(START, END, freq='M')
    for rok in sorted({p.year for p in okresy}):
        df = pd.concat([miesiac(p) for p in okresy if p.year == rok], ignore_index=True)
        df.to_parquet(f'{SYMBOL}_1m_{rok}.parquet', compression='zstd', index=False)
        print('zapisano', f'{SYMBOL}_1m_{rok}.parquet', flush=True)
