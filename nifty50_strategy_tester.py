import datetime
import sys
import csv

import numpy as np
import pandas as pd
from fyers_apiv3 import fyersModel

CLIENT_ID = open('fyers_appid.txt').read().strip()
ACCESS_TOKEN = open('fyers_token.txt').read().strip()

UNDERLYING = 'NSE:NIFTY50-INDEX'
LOT_SIZE = 25
LOTS = 1

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

fyers = fyersModel.FyersModel(client_id=CLIENT_ID, token=ACCESS_TOKEN, log_path='')


def log(msg):
    print('[' + datetime.datetime.now(IST).strftime('%H:%M:%S') + '] ' + str(msg))


def fetch(d1, d2):
    r = fyers.history(data={
        'symbol': UNDERLYING,
        'resolution': '5',
        'date_format': '1',
        'range_from': d1,
        'range_to': d2,
        'cont_flag': '1',
    })
    if r.get('s') != 'ok':
        log('ERROR ' + str(r.get('message', r)))
        return pd.DataFrame()
    c = r.get('candles', [])
    if not c:
        return pd.DataFrame()
    df = pd.DataFrame(c, columns=['epoch', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['epoch'], unit='s', utc=True).dt.tz_convert('Asia/Kolkata')
    df.drop(columns=['epoch'], inplace=True)
    df.sort_values('datetime', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def days_back(n):
    t = datetime.date.today()
    return (t - datetime.timedelta(days=n)).strftime('%Y-%m-%d'), t.strftime('%Y-%m-%d')


def get_dates(df):
    return sorted(df['datetime'].dt.date.unique())


def add_ind(df):
    df = df.copy()
    df['typical'] = (df['high'] + df['low'] + df['close']) / 3.0

    vl, ul, ll = [], [], []
    ct = cv = ct2 = 0.0
    pd_ = None

    for _, row in df.iterrows():
        d = row['datetime'].date()
        if d != pd_:
            ct = cv = ct2 = 0.0
            pd_ = d
        tp = row['typical']
        vol = row['volume']
        ct += tp * vol
        ct2 += tp * tp * vol
        cv += vol
        if cv == 0:
            vl.append(float('nan'))
            ul.append(float('nan'))
            ll.append(float('nan'))
            continue
        vwap = ct / cv
        var = max(ct2 / cv - vwap ** 2, 0)
        sd = var ** 0.5
        vl.append(vwap)
        ul.append(vwap + sd)
        ll.append(vwap - sd)

    df['vwap'] = vl
    df['upper_band'] = ul
    df['lower_band'] = ll

    df['ema9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()

    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(span=14, adjust=False).mean()
    al = loss.ewm(span=14, adjust=False).mean()
    rs = ag / al.replace(0, float('nan'))
    df['rsi'] = 100 - (100 / (1 + rs))

    df['sma20'] = df['close'].rolling(20).mean()
    df['std20'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['sma20'] + 2 * df['std20']
    df['bb_lower'] = df['sma20'] - 2 * df['std20']

    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['high_vol'] = (df['volume'] > df['vol_ma'] * 1.5).astype(int)

    return df


def run(df, dates, name, sl, rr, lf, sf):
    trades = []
    ts = datetime.time(9, 30)
    te = datetime.time(14, 30)

    for d in dates:
        ddf = df[df['datetime'].dt.date == d].copy().reset_index(drop=True)
        ddf = ddf[(ddf['datetime'].dt.time >= ts) & (ddf['datetime'].dt.time <= te)].reset_index(drop=True)
        if len(ddf) < 5:
            continue

        in_t = False
        dir_ = None
        ep = 0
        sl_ = 0
        tgt = 0
        et = ''
        i = 2

        while i < len(ddf):
            r = ddf.iloc[i]
            p = ddf.iloc[i - 1]
            p2 = ddf.iloc[i - 2]
            t = str(r['datetime'].strftime('%H:%M:%S'))

            if in_t:
                if dir_ == 'LONG':
                    if r['low'] <= sl_:
                        pnl = round((sl_ - ep) * LOT_SIZE * LOTS, 2)
                        trades.append({
                            'date': str(d), 'strategy': name, 'direction': 'LONG',
                            'entry_time': et, 'entry_price': ep, 'sl_price': sl_, 'tgt_price': tgt,
                            'exit_time': t, 'exit_price': sl_, 'exit_reason': 'SL',
                            'pnl': pnl, 'result': 'WIN' if pnl >= 0 else 'LOSS',
                        })
                        in_t = False
                    elif r['high'] >= tgt:
                        pnl = round((tgt - ep) * LOT_SIZE * LOTS, 2)
                        trades.append({
                            'date': str(d), 'strategy': name, 'direction': 'LONG',
                            'entry_time': et, 'entry_price': ep, 'sl_price': sl_, 'tgt_price': tgt,
                            'exit_time': t, 'exit_price': tgt, 'exit_reason': 'TARGET',
                            'pnl': pnl, 'result': 'WIN' if pnl >= 0 else 'LOSS',
                        })
                        in_t = False
                else:
                    if r['high'] >= sl_:
                        pnl = round((ep - sl_) * LOT_SIZE * LOTS, 2)
                        trades.append({
                            'date': str(d), 'strategy': name, 'direction': 'SHORT',
                            'entry_time': et, 'entry_price': ep, 'sl_price': sl_, 'tgt_price': tgt,
                            'exit_time': t, 'exit_price': sl_, 'exit_reason': 'SL',
                            'pnl': pnl, 'result': 'WIN' if pnl >= 0 else 'LOSS',
                        })
                        in_t = False
                    elif r['low'] <= tgt:
                        pnl = round((ep - tgt) * LOT_SIZE * LOTS, 2)
                        trades.append({
                            'date': str(d), 'strategy': name, 'direction': 'SHORT',
                            'entry_time': et, 'entry_price': ep, 'sl_price': sl_, 'tgt_price': tgt,
                            'exit_time': t, 'exit_price': tgt, 'exit_reason': 'TARGET',
                            'pnl': pnl, 'result': 'WIN' if pnl >= 0 else 'LOSS',
                        })
                        in_t = False

                if in_t and i == len(ddf) - 1:
                    xp = float(r['close'])
                    pnl = round((xp - ep) * LOT_SIZE * LOTS, 2) if dir_ == 'LONG' else round((ep - xp) * LOT_SIZE * LOTS, 2)
                    trades.append({
                        'date': str(d), 'strategy': name, 'direction': dir_,
                        'entry_time': et, 'entry_price': ep, 'sl_price': sl_, 'tgt_price': tgt,
                        'exit_time': t, 'exit_price': xp, 'exit_reason': 'EOD',
                        'pnl': pnl, 'result': 'WIN' if pnl >= 0 else 'LOSS',
                    })
                    in_t = False
            else:
                if lf(r, p, p2):
                    ep = float(r['close'])
                    sl_ = round(ep - sl, 2)
                    tgt = round(ep + sl * rr, 2)
                    et = t
                    dir_ = 'LONG'
                    in_t = True
                elif sf(r, p, p2):
                    ep = float(r['close'])
                    sl_ = round(ep + sl, 2)
                    tgt = round(ep - sl * rr, 2)
                    et = t
                    dir_ = 'SHORT'
                    in_t = True

            i += 1

    return trades


def stats(trades):
    empty = {'n': 0, 'wins': 0, 'losses': 0, 'wr': 0, 'total': 0, 'avg': 0, 'pf': 0, 'exp': 0, 'mdd': 0}
    if not trades:
        return empty
    df = pd.DataFrame(trades)
    t = df[df['result'].isin(['WIN', 'LOSS'])]
    n = len(t)
    if n == 0:
        return empty
    w = len(t[t['result'] == 'WIN'])
    l = n - w
    wr = w / n * 100
    tot = t['pnl'].sum()
    avg = t['pnl'].mean()
    wn = t[t['result'] == 'WIN']['pnl']
    ls = t[t['result'] == 'LOSS']['pnl']
    aw = wn.mean() if len(wn) > 0 else 0
    al = ls.mean() if len(ls) > 0 else 0
    pf = round(wn.sum() / abs(ls.sum()), 2) if ls.sum() != 0 else 999
    exp = (wr / 100 * aw) + ((1 - wr / 100) * al)
    eq = pk = md = 0.0
    for p in t['pnl'].tolist():
        eq += p
        if eq > pk:
            pk = eq
        dd = pk - eq
        if dd > md:
            md = dd
    return {
        'n': n, 'wins': w, 'losses': l, 'wr': round(wr, 1),
        'total': round(tot, 2), 'avg': round(avg, 2), 'pf': pf,
        'exp': round(exp, 2), 'mdd': round(-md, 2),
    }


def show(name, s):
    print('')
    print('STRATEGY: ' + name)
    print('-' * 45)
    if s['n'] == 0:
        print('  No trades')
        return
    print('  Trades    : ' + str(s['n']))
    print('  Win/Loss  : ' + str(s['wins']) + '/' + str(s['losses']) + ' (' + str(s['wr']) + '%)')
    print('  Total PnL : Rs. ' + str(s['total']))
    print('  Avg       : Rs. ' + str(s['avg']))
    print('  Prof Fac  : ' + str(s['pf']))
    print('  Expect    : Rs. ' + str(s['exp']))
    print('  Max DD    : Rs. ' + str(s['mdd']))


def main():
    print('=' * 50)
    print('NIFTY50 AUTO STRATEGY FINDER')
    print('Testing 8 strategies on 90 days')
    print('=' * 50)

    pr = fyers.get_profile()
    if pr.get('s') != 'ok':
        print('ERROR: Auth failed')
        sys.exit(1)
    log('Connected: ' + pr['data']['name'])

    d1, d2 = days_back(90)
    log('Fetching data ' + d1 + ' to ' + d2)
    df = fetch(d1, d2)
    if df.empty:
        log('No data')
        sys.exit(1)

    log('Rows: ' + str(len(df)) + ' - adding indicators...')
    df = add_ind(df)
    dates = get_dates(df)
    log('Days: ' + str(len(dates)))

    # ── Signal functions ──────────────────────────────────────────────────────

    # 1. VWAP Reversal
    def lv(r, p, p2):
        if pd.isna(r['vwap']) or pd.isna(r['lower_band']):
            return False
        return (p['close'] < p['open'] and p['close'] < p['lower_band']
                and r['close'] > r['open'] and r['close'] > r['vwap'])

    def sv(r, p, p2):
        if pd.isna(r['vwap']) or pd.isna(r['upper_band']):
            return False
        return (p['close'] > p['open'] and p['close'] > p['upper_band']
                and r['close'] < r['open'] and r['close'] < r['vwap'])

    # 2. EMA 9/21 Cross
    def le(r, p, p2):
        return p['ema9'] <= p['ema21'] and r['ema9'] > r['ema21'] and r['close'] > r['open']

    def se(r, p, p2):
        return p['ema9'] >= p['ema21'] and r['ema9'] < r['ema21'] and r['close'] < r['open']

    # 3. RSI Reversal 35/65
    def lr(r, p, p2):
        if pd.isna(r['rsi']) or pd.isna(p['rsi']):
            return False
        return p['rsi'] < 35 and r['rsi'] > 35 and r['close'] > r['open']

    def sr(r, p, p2):
        if pd.isna(r['rsi']) or pd.isna(p['rsi']):
            return False
        return p['rsi'] > 65 and r['rsi'] < 65 and r['close'] < r['open']

    # 4. Bollinger Reversal
    def lb(r, p, p2):
        if pd.isna(r['bb_lower']):
            return False
        return p['close'] < p['bb_lower'] and r['close'] > r['bb_lower'] and r['close'] > r['open']

    def sb(r, p, p2):
        if pd.isna(r['bb_upper']):
            return False
        return p['close'] > p['bb_upper'] and r['close'] < r['bb_upper'] and r['close'] < r['open']

    # 5. EMA + VWAP
    def lev(r, p, p2):
        if pd.isna(r['vwap']):
            return False
        return (r['ema9'] > r['ema21'] and r['close'] > r['vwap']
                and p['close'] < p['vwap'] and r['close'] > r['open'])

    def sev(r, p, p2):
        if pd.isna(r['vwap']):
            return False
        return (r['ema9'] < r['ema21'] and r['close'] < r['vwap']
                and p['close'] > p['vwap'] and r['close'] < r['open'])

    # 6. Volume Breakout
    def lvo(r, p, p2):
        return (r['high_vol'] == 1 and r['close'] > r['open']
                and r['close'] > p['high']
                and abs(r['close'] - r['open']) > (r['high'] - r['low']) * 0.6)

    def svo(r, p, p2):
        return (r['high_vol'] == 1 and r['close'] < r['open']
                and r['close'] < p['low']
                and abs(r['close'] - r['open']) > (r['high'] - r['low']) * 0.6)

    # 7. RSI 50 + VWAP
    def lrv(r, p, p2):
        if pd.isna(r['vwap']) or pd.isna(r['rsi']):
            return False
        return r['rsi'] > 50 and p['rsi'] <= 50 and r['close'] > r['vwap'] and r['close'] > r['open']

    def srv(r, p, p2):
        if pd.isna(r['vwap']) or pd.isna(r['rsi']):
            return False
        return r['rsi'] < 50 and p['rsi'] >= 50 and r['close'] < r['vwap'] and r['close'] < r['open']

    # 8. 3 Bar + VWAP
    def l3(r, p, p2):
        if pd.isna(r['vwap']):
            return False
        return (p2['close'] < p2['open'] and p['close'] < p['open']
                and r['close'] > r['open'] and r['close'] > p['high'] and r['close'] > r['vwap'])

    def s3(r, p, p2):
        if pd.isna(r['vwap']):
            return False
        return (p2['close'] > p2['open'] and p['close'] > p['open']
                and r['close'] < r['open'] and r['close'] < p['low'] and r['close'] < r['vwap'])

    # ── Strategy table: (name, stop_points, risk_reward, long_fn, short_fn) ──
    strats = [
        ('1. VWAP Reversal',       50, 2, lv,  sv),
        ('2. EMA 9/21 Cross',      40, 2, le,  se),
        ('3. RSI Reversal 35/65',  50, 2, lr,  sr),
        ('4. Bollinger Reversal',  50, 2, lb,  sb),
        ('5. EMA + VWAP',          50, 2, lev, sev),
        ('6. Volume Breakout',     60, 2, lvo, svo),
        ('7. RSI 50 + VWAP',       45, 2, lrv, srv),
        ('8. 3 Bar + VWAP',        50, 2, l3,  s3),
    ]

    all_trades = []
    best_name = ''
    best_total = -999999
    best_trades = []

    for name, sl, rr, lf, sf in strats:
        log('Testing ' + name)
        t = run(df, dates, name, sl, rr, lf, sf)
        s = stats(t)
        show(name, s)
        all_trades.extend(t)
        if s['total'] > best_total and s['n'] >= 5:
            best_total = s['total']
            best_name = name
            best_trades = t

    print('')
    print('=' * 50)
    print('BEST STRATEGY : ' + best_name)
    print('BEST PnL      : Rs. ' + str(best_total))
    print('=' * 50)

    if best_trades:
        df2 = pd.DataFrame(best_trades)
        t2 = df2[df2['result'].isin(['WIN', 'LOSS'])].copy()
        if not t2.empty:
            t2['month'] = pd.to_datetime(t2['date']).dt.to_period('M')
            m = t2.groupby('month')['pnl'].sum()
            print('Monthly PnL:')
            for mo, p in m.items():
                sign = '+' if p >= 0 else ''
                bar = '#' * max(1, int(abs(p) / 500))
                print('  ' + str(mo) + '  ' + sign + 'Rs.' + str(round(p, 0)) + '  ' + bar)

        with open('best_strategy.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=best_trades[0].keys())
            w.writeheader()
            w.writerows(best_trades)
        log('Saved best_strategy.csv')

    if all_trades:
        with open('all_strategies.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=all_trades[0].keys())
            w.writeheader()
            w.writerows(all_trades)
        log('Saved all_strategies.csv')


if __name__ == '__main__':
    main()
