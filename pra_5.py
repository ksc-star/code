# !pip install yfinance

import pandas as pd
import numpy as np
import yfinance as yf


# ============================================================
# 1) Generalized EMA (finite window, exponential decay weights)
#    - Most recent weight = 1
#    - Older weights = alpha^i
# ============================================================
def generalized_ema(series: pd.Series, n: int, alpha: float) -> pd.Series:
    series = pd.Series(series).astype(float)

    if n <= 1:
        return series.copy()
    if len(series) < n:
        return pd.Series(np.nan, index=series.index)

    def calc_weighted_avg(window_slice: np.ndarray) -> float:
        # window_slice: oldest -> newest
        weights = alpha ** np.arange(len(window_slice), dtype=float)  # [1, a, a^2, ...] for oldest->newest
        # We want newest weight = 1, older = alpha^i, so reverse weights
        weights = weights[::-1]  # newest gets 1
        return float(np.sum(window_slice * weights) / np.sum(weights))

    return series.rolling(window=n, min_periods=n).apply(calc_weighted_avg, raw=True)


# ============================================================
# 2) Cross-Entropy on NEXT-DAY direction (0/1 label)
#    - y = 1 if next-day return > 0 else 0
#    - pred_prob = sigmoid(beta * zscore(diff))
# ============================================================
def calculate_cross_entropy_direction(
    close: pd.Series,
    macd_line: pd.Series,
    signal_line: pd.Series,
    zwin: int = 60,
    beta: float = 1.0,
) -> float:
    close = close.astype(float)
    macd_line = macd_line.astype(float)
    signal_line = signal_line.astype(float)

    # Label: next-day direction (0/1)
    ret_next = close.pct_change().shift(-1)
    y = (ret_next > 0).astype(float)

    # Predictor: standardized oscillator (MACD - Signal)
    diff = (macd_line - signal_line)

    mu = diff.rolling(zwin, min_periods=zwin).mean()
    sd = diff.rolling(zwin, min_periods=zwin).std(ddof=0)
    z = (diff - mu) / sd

    # Align & filter valid rows once
    valid = y.notna() & z.notna()
    if valid.sum() == 0:
        return np.inf

    # Sigmoid
    zz = (beta * z.loc[valid]).clip(-50, 50)  # numeric stability
    pred_prob = 1.0 / (1.0 + np.exp(-zz))

    yy = y.loc[valid].clip(0, 1)

    eps = 1e-12
    ce = -(yy * np.log(pred_prob + eps) + (1 - yy) * np.log(1 - pred_prob + eps))
    return float(ce.mean())


# ============================================================
# 3) MACD builder using generalized_ema
# ============================================================
def build_generalized_macd(
    close: pd.Series,
    n1: int,
    n2: int,
    n3: int,
    alpha: float,
) -> tuple[pd.Series, pd.Series]:
    ema_short = generalized_ema(close, n1, alpha)
    ema_long = generalized_ema(close, n2, alpha)
    macd_line = ema_short - ema_long
    signal_line = generalized_ema(macd_line, n3, alpha)
    return macd_line, signal_line


# ============================================================
# 4) Train/Val split + grid search
#    Default: SPY, 2y, train 70% / val 30%
# ============================================================
def find_optimal_macd_full_params(
    ticker: str = "SPY",
    period: str = "2y",
    train_ratio: float = 0.7,
    interval: str | None = None,  # e.g., "1d", "1h", "5m" (yfinance has limits)
    # grids
    n1_grid=(10, 12, 14, 16),
    n2_grid=(22, 26, 30, 34),
    n3_grid=(7, 9, 11, 13),
    alpha_grid=(0.1, 0.3, 0.5, 0.7),
    # CE settings
    zwin: int = 60,
    beta: float = 1.0,
    verbose: bool = True,
):
    if verbose:
        print(f"--- {ticker} 데이터 다운로드 시작 (period={period}, interval={interval}) ---")

    dl_kwargs = dict(period=period, auto_adjust=False, progress=False)
    if interval is not None:
        dl_kwargs["interval"] = interval

    df = yf.download(ticker, **dl_kwargs)

    if df is None or len(df) == 0:
        raise RuntimeError("데이터를 다운로드하지 못했습니다. ticker/period/interval을 확인하세요.")

    # Flatten MultiIndex columns if any
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"]).copy()
    close = df["Close"].astype(float)

    # Train/Val split by time order
    split = int(len(close) * train_ratio)
    close_train = close.iloc[:split]
    close_val = close.iloc[split:]

    best_ce = np.inf
    best_params = None

    total = len(n1_grid) * len(n2_grid) * len(n3_grid) * len(alpha_grid)
    if verbose:
        print(f"탐색 시작 (총 조합 수: {total}개)")
        print(f"Train size={len(close_train)}, Val size={len(close_val)}")

    checked = 0
    for n1 in n1_grid:
        for n2 in n2_grid:
            if n1 >= n2:
                continue
            for alpha in alpha_grid:
                for n3 in n3_grid:
                    checked += 1

                    # Build on TRAIN only to avoid peeking
                    macd_t, sig_t = build_generalized_macd(close_train, n1, n2, n3, alpha)

                    # Evaluate CE on TRAIN
                    ce_train = calculate_cross_entropy_direction(
                        close_train, macd_t, sig_t, zwin=zwin, beta=beta
                    )
                    if not np.isfinite(ce_train):
                        continue

                    # Optional: use TRAIN score to pick candidates; then confirm on VAL
                    macd_v, sig_v = build_generalized_macd(close_val, n1, n2, n3, alpha)
                    ce_val = calculate_cross_entropy_direction(
                        close_val, macd_v, sig_v, zwin=zwin, beta=beta
                    )
                    if not np.isfinite(ce_val):
                        continue

                    # Choose by validation CE (primary)
                    if ce_val < best_ce:
                        best_ce = ce_val
                        best_params = {
                            "n1": int(n1),
                            "n2": int(n2),
                            "n3": int(n3),
                            "alpha": float(alpha),
                            "ce_train": float(ce_train),
                            "ce_val": float(ce_val),
                            "zwin": int(zwin),
                            "beta": float(beta),
                            "ticker": ticker,
                            "period": period,
                            "interval": interval,
                            "train_ratio": float(train_ratio),
                        }

    if best_params is None:
        raise RuntimeError("유효한 파라미터 조합을 찾지 못했습니다. 그리드/기간/zwin을 조정하세요.")

    if verbose:
        print("\n" + "=" * 50)
        print(f"[{ticker} 최적화 결과]")
        print(f"단기 (n1): {best_params['n1']}")
        print(f"장기 (n2): {best_params['n2']}")
        print(f"시그널 (n3): {best_params['n3']}")
        print(f"alpha: {best_params['alpha']}")
        print(f"CE (train): {best_params['ce_train']:.6f}")
        print(f"CE (val):   {best_params['ce_val']:.6f}")
        print(f"zwin: {best_params['zwin']} | beta: {best_params['beta']}")
        print("=" * 50)

    return best_params, df


# ============================================================
# 5) Example run
# ============================================================
if __name__ == "__main__":
    best_params, df = find_optimal_macd_full_params(
        ticker="SPY",
        period="2y",
        train_ratio=0.7,
        interval=None,      # None -> default (usually 1d). For intraday, set e.g. "1h" but yfinance limits apply.
        zwin=60,
        beta=1.0,
        verbose=True
    )

    # Build MACD with best params over full data (for signal generation)
    close = df["Close"].astype(float)
    macd_line, signal_line = build_generalized_macd(
        close,
        best_params["n1"],
        best_params["n2"],
        best_params["n3"],
        best_params["alpha"],
    )

    latest_idx = close.index[-1]
    latest_macd = macd_line.loc[latest_idx]
    latest_sig = signal_line.loc[latest_idx]
    latest_diff = latest_macd - latest_sig

    print("\n[Latest Signal Snapshot]")
    print("Date:", latest_idx)
    print("MACD:", float(latest_macd))
    print("Signal:", float(latest_sig))
    print("Diff (MACD-Signal):", float(latest_diff))
    print("Decision:", "BUY" if latest_diff > 0 else "SELL")
