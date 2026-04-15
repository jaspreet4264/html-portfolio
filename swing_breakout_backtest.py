"""
Swing High/Low Breakout Strategy — Backtest
============================================
Strategy rules (from the book illustration):
  LONG :
    1. Identify the most recent confirmed swing HIGH (local max over N bars each side)
    2. Enter LONG when a candle CLOSES above that swing high
    3. Entry price  = close of the breakout candle
    4. Stop-loss    = most recent confirmed swing LOW  (minus a small buffer)
    5. Target       = Entry + (Entry - SL) * RR   (default 1:2)

  SHORT (mirror):
    1. Identify the most recent confirmed swing LOW
    2. Enter SHORT when a candle CLOSES below that swing low
    3. Entry price  = close of the breakdown candle
    4. Stop-loss    = most recent confirmed swing HIGH (plus buffer)
    5. Target       = Entry - (SL - Entry) * RR

Look-ahead bias prevention:
    A swing pivot at bar k is only CONFIRMED once N bars have passed after it
    (i.e., at bar k+N we verify high[k] == max(high[k-N : k+N+1])).
    At current bar i, the most recently confirmable pivot is at bar i-N.

Session : 09:15 – 14:30 IST  (5-minute candles, NIFTY50)
"""

import csv
import datetime
import sys

import pandas as pd
from fyers_apiv3 import fyersModel

# ── Config ────────────────────────────────────────────────────────────────────
CLIENT_ID    = open('fyers_appid.txt').read().strip()
ACCESS_TOKEN = open('fyers_token.txt').read().strip()

UNDERLYING   = 'NSE:NIFTY50-INDEX'
LOT_SIZE     = 25
LOTS         = 1

SWING_N      = 3      # bars on each side to confirm a swing pivot
SL_BUFFER    = 5      # extra points added to SL distance (avoids wick triggers)
RISK_REWARD  = 2.0    # 1 : 2  (from the book)
SESSION_START = datetime.time(9, 15)
SESSION_END   = datetime.time(14, 30)
LOOKBACK_DAYS = 90

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
fyers = fyersModel.FyersModel(client_id=CLIENT_ID, token=ACCESS_TOKEN, log_path='')


# ── Utilities ─────────────────────────────────────────────────────────────────

def log(msg):
    ts = datetime.datetime.now(IST).strftime('%H:%M:%S')
    print(f'[{ts}] {msg}')


def days_back(n):
    today = datetime.date.today()
    return (today - datetime.timedelta(days=n)).strftime('%Y-%m-%d'), today.strftime('%Y-%m-%d')


def fetch(d1, d2):
    r = fyers.history(data={
        'symbol':      UNDERLYING,
        'resolution':  '5',
        'date_format': '1',
        'range_from':  d1,
        'range_to':    d2,
        'cont_flag':   '1',
    })
    if r.get('s') != 'ok':
        log('ERROR ' + str(r.get('message', r)))
        return pd.DataFrame()
    candles = r.get('candles', [])
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles, columns=['epoch', 'open', 'high', 'low', 'close', 'volume'])
    df['datetime'] = pd.to_datetime(df['epoch'], unit='s', utc=True).dt.tz_convert('Asia/Kolkata')
    df.drop(columns=['epoch'], inplace=True)
    df.sort_values('datetime', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_dates(df):
    return sorted(df['datetime'].dt.date.unique())


# ── Swing pivot confirmation (NO look-ahead bias) ─────────────────────────────

def update_swings(highs, lows, i, n, last_sh, last_sl):
    """
    At bar i, confirm the pivot that formed at bar (i - n).
    Returns updated (last_swing_high, last_swing_low).
    """
    k = i - n                         # candidate pivot bar
    if k < n:                         # not enough history yet
        return last_sh, last_sl

    window_h = highs[k - n: k + n + 1]   # 2n+1 bars centred on k
    window_l = lows [k - n: k + n + 1]

    if highs[k] == max(window_h):     # k is a confirmed swing high
        last_sh = highs[k]
    if lows[k]  == min(window_l):     # k is a confirmed swing low
        last_sl = lows[k]

    return last_sh, last_sl


# ── Core backtest loop ────────────────────────────────────────────────────────

def backtest(df, dates):
    trades = []

    for d in dates:
        ddf = (df[df['datetime'].dt.date == d]
               .copy()
               .reset_index(drop=True))
        ddf = (ddf[(ddf['datetime'].dt.time >= SESSION_START) &
                   (ddf['datetime'].dt.time <= SESSION_END)]
               .reset_index(drop=True))

        n_bars = len(ddf)
        if n_bars < SWING_N * 2 + 5:
            continue

        highs  = ddf['high'].values
        lows   = ddf['low'].values
        closes = ddf['close'].values

        in_trade   = False
        direction  = None
        entry_px   = 0.0
        sl_px      = 0.0
        tgt_px     = 0.0
        entry_time = ''

        last_sh    = None   # last confirmed swing high
        last_sl    = None   # last confirmed swing low

        for i in range(n_bars):
            bar = ddf.iloc[i]
            t   = bar['datetime'].strftime('%H:%M:%S')

            # ── 1. Update confirmed swings ────────────────────────────────
            last_sh, last_sl = update_swings(highs, lows, i, SWING_N, last_sh, last_sl)

            # ── 2. Manage open trade ──────────────────────────────────────
            if in_trade:
                if direction == 'LONG':
                    if bar['low'] <= sl_px:
                        pnl = round((sl_px - entry_px) * LOT_SIZE * LOTS, 2)
                        trades.append(_record(d, direction, entry_time, entry_px,
                                              sl_px, tgt_px, t, sl_px, 'SL', pnl))
                        in_trade = False
                    elif bar['high'] >= tgt_px:
                        pnl = round((tgt_px - entry_px) * LOT_SIZE * LOTS, 2)
                        trades.append(_record(d, direction, entry_time, entry_px,
                                              sl_px, tgt_px, t, tgt_px, 'TARGET', pnl))
                        in_trade = False

                elif direction == 'SHORT':
                    if bar['high'] >= sl_px:
                        pnl = round((entry_px - sl_px) * LOT_SIZE * LOTS, 2)
                        trades.append(_record(d, direction, entry_time, entry_px,
                                              sl_px, tgt_px, t, sl_px, 'SL', pnl))
                        in_trade = False
                    elif bar['low'] <= tgt_px:
                        pnl = round((entry_px - tgt_px) * LOT_SIZE * LOTS, 2)
                        trades.append(_record(d, direction, entry_time, entry_px,
                                              sl_px, tgt_px, t, tgt_px, 'TARGET', pnl))
                        in_trade = False

                # End-of-day exit
                if in_trade and i == n_bars - 1:
                    xp  = float(bar['close'])
                    pnl = (round((xp - entry_px) * LOT_SIZE * LOTS, 2)
                           if direction == 'LONG'
                           else round((entry_px - xp) * LOT_SIZE * LOTS, 2))
                    trades.append(_record(d, direction, entry_time, entry_px,
                                          sl_px, tgt_px, t, xp, 'EOD', pnl))
                    in_trade = False

            # ── 3. Look for new entry (only one trade per day) ────────────
            else:
                if last_sh is not None and last_sl is not None:

                    # LONG: close breaks above swing high with a bullish candle
                    if (closes[i] > last_sh
                            and closes[i] > bar['open']):
                        entry_px  = closes[i]
                        risk      = entry_px - (last_sl - SL_BUFFER)
                        if risk > 0:
                            sl_px     = round(last_sl - SL_BUFFER, 2)
                            tgt_px    = round(entry_px + risk * RISK_REWARD, 2)
                            direction = 'LONG'
                            entry_time = t
                            in_trade  = True
                            last_sh   = None   # reset to avoid re-entry on same level

                    # SHORT: close breaks below swing low with a bearish candle
                    elif (closes[i] < last_sl
                              and closes[i] < bar['open']):
                        entry_px  = closes[i]
                        risk      = (last_sh + SL_BUFFER) - entry_px
                        if risk > 0:
                            sl_px     = round(last_sh + SL_BUFFER, 2)
                            tgt_px    = round(entry_px - risk * RISK_REWARD, 2)
                            direction = 'SHORT'
                            entry_time = t
                            in_trade  = True
                            last_sl   = None   # reset to avoid re-entry on same level

    return trades


def _record(date, direction, entry_time, entry_px, sl_px, tgt_px,
            exit_time, exit_px, reason, pnl):
    return {
        'date':        str(date),
        'direction':   direction,
        'entry_time':  entry_time,
        'entry_price': round(entry_px, 2),
        'sl_price':    sl_px,
        'tgt_price':   tgt_px,
        'exit_time':   exit_time,
        'exit_price':  round(exit_px, 2),
        'exit_reason': reason,
        'pnl':         pnl,
        'result':      'WIN' if pnl >= 0 else 'LOSS',
    }


# ── Statistics ────────────────────────────────────────────────────────────────

def stats(trades):
    if not trades:
        return None
    df = pd.DataFrame(trades)
    closed = df[df['result'].isin(['WIN', 'LOSS'])]
    n = len(closed)
    if n == 0:
        return None

    wins   = len(closed[closed['result'] == 'WIN'])
    losses = n - wins
    wr     = wins / n * 100
    total  = closed['pnl'].sum()
    avg    = closed['pnl'].mean()

    gross_win  = closed[closed['result'] == 'WIN']['pnl'].sum()
    gross_loss = closed[closed['result'] == 'LOSS']['pnl'].sum()
    pf = round(gross_win / abs(gross_loss), 2) if gross_loss != 0 else 999

    avg_win  = closed[closed['result'] == 'WIN']['pnl'].mean()  if wins   else 0
    avg_loss = closed[closed['result'] == 'LOSS']['pnl'].mean() if losses else 0
    expectancy = (wr / 100 * avg_win) + ((1 - wr / 100) * avg_loss)

    # Max drawdown (equity-curve based)
    equity = peak = mdd = 0.0
    for p in closed['pnl']:
        equity += p
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > mdd:
            mdd = dd

    # Consecutive stats
    results   = closed['result'].tolist()
    max_cw = max_cl = cw = cl = 0
    for r in results:
        if r == 'WIN':
            cw += 1; cl = 0
        else:
            cl += 1; cw = 0
        max_cw = max(max_cw, cw)
        max_cl = max(max_cl, cl)

    return {
        'n':           n,
        'wins':        wins,
        'losses':      losses,
        'wr':          round(wr, 1),
        'total_pnl':   round(total, 2),
        'avg_pnl':     round(avg, 2),
        'avg_win':     round(avg_win, 2),
        'avg_loss':    round(avg_loss, 2),
        'profit_factor': pf,
        'expectancy':  round(expectancy, 2),
        'max_dd':      round(-mdd, 2),
        'max_con_wins':   max_cw,
        'max_con_losses': max_cl,
    }


def print_stats(s):
    if s is None:
        print('  No closed trades.')
        return
    print(f"  Trades         : {s['n']}  ({s['wins']} W / {s['losses']} L)")
    print(f"  Win Rate       : {s['wr']}%")
    print(f"  Total PnL      : Rs. {s['total_pnl']}")
    print(f"  Avg per trade  : Rs. {s['avg_pnl']}")
    print(f"  Avg Win        : Rs. {s['avg_win']}")
    print(f"  Avg Loss       : Rs. {s['avg_loss']}")
    print(f"  Profit Factor  : {s['profit_factor']}")
    print(f"  Expectancy     : Rs. {s['expectancy']}")
    print(f"  Max Drawdown   : Rs. {s['max_dd']}")
    print(f"  Max Con. Wins  : {s['max_con_wins']}")
    print(f"  Max Con. Loss  : {s['max_con_losses']}")


def monthly_pnl(trades):
    df = pd.DataFrame(trades)
    closed = df[df['result'].isin(['WIN', 'LOSS'])].copy()
    if closed.empty:
        return
    closed['month'] = pd.to_datetime(closed['date']).dt.to_period('M')
    m = closed.groupby('month')['pnl'].sum()
    print('\n  Monthly PnL:')
    for mo, p in m.items():
        sign = '+' if p >= 0 else ''
        bar  = ('█' * max(1, int(abs(p) / 500)))[:30]
        colour = '  ' if p >= 0 else '  '
        print(f'    {mo}  {sign}Rs.{round(p, 0):>8}  {bar}')


def equity_curve(trades):
    df = pd.DataFrame(trades)
    closed = df[df['result'].isin(['WIN', 'LOSS'])].copy()
    if closed.empty:
        return
    equity = closed['pnl'].cumsum()
    peak   = equity.cummax()
    dd     = peak - equity
    print(f'\n  Peak equity    : Rs. {round(equity.max(), 2)}')
    print(f'  Final equity   : Rs. {round(equity.iloc[-1], 2)}')
    print(f'  Worst drawdown : Rs. {round(-dd.max(), 2)}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print('=' * 55)
    print('  SWING HIGH/LOW BREAKOUT STRATEGY — BACKTEST')
    print(f'  Instrument : {UNDERLYING}')
    print(f'  Timeframe  : 5-min | Session {SESSION_START}–{SESSION_END}')
    print(f'  Parameters : Swing N={SWING_N} | RR=1:{RISK_REWARD} | SL buffer={SL_BUFFER} pts')
    print(f'  Lot size   : {LOT_SIZE} × {LOTS} lot(s)')
    print('=' * 55)

    pr = fyers.get_profile()
    if pr.get('s') != 'ok':
        print('ERROR: Auth failed')
        sys.exit(1)
    log('Connected: ' + pr['data']['name'])

    d1, d2 = days_back(LOOKBACK_DAYS)
    log(f'Fetching {LOOKBACK_DAYS} days of data  ({d1} → {d2})')
    df = fetch(d1, d2)
    if df.empty:
        log('No data received.')
        sys.exit(1)

    log(f'Rows: {len(df)}')
    dates = get_dates(df)
    log(f'Trading days: {len(dates)}')

    log('Running backtest...')
    trades = backtest(df, dates)

    if not trades:
        log('No trades generated.')
        sys.exit(0)

    print('\n' + '─' * 55)
    print('  RESULTS')
    print('─' * 55)
    s = stats(trades)
    print_stats(s)
    monthly_pnl(trades)
    equity_curve(trades)

    # ── Exit-reason breakdown ─────────────────────────────────────────────
    df_t = pd.DataFrame(trades)
    closed = df_t[df_t['result'].isin(['WIN', 'LOSS'])]
    er = closed.groupby('exit_reason')['pnl'].agg(['count', 'sum', 'mean'])
    print('\n  Exit breakdown:')
    for reason, row in er.iterrows():
        print(f"    {reason:<8} {int(row['count']):>4} trades  "
              f"total Rs.{round(row['sum'], 0):>8}  "
              f"avg Rs.{round(row['mean'], 2):>8}")

    # ── Direction breakdown ───────────────────────────────────────────────
    dr = closed.groupby('direction')['pnl'].agg(['count', 'sum', 'mean'])
    print('\n  Direction breakdown:')
    for direction, row in dr.iterrows():
        print(f"    {direction:<6} {int(row['count']):>4} trades  "
              f"total Rs.{round(row['sum'], 0):>8}  "
              f"avg Rs.{round(row['mean'], 2):>8}")

    # ── Save to CSV ───────────────────────────────────────────────────────
    out_file = 'swing_breakout_trades.csv'
    with open(out_file, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=trades[0].keys())
        w.writeheader()
        w.writerows(trades)
    log(f'Saved {len(trades)} trades → {out_file}')


if __name__ == '__main__':
    main()
