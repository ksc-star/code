# !pip install yfinance

import os
import pandas as pd
import numpy as np
import yfinance as yf

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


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
        weights = alpha ** np.arange(len(window_slice), dtype=float)  # oldest->newest: [1, a, a^2, ...]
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

    valid = y.notna() & z.notna()
    if valid.sum() == 0:
        return np.inf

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
# ============================================================
def find_optimal_macd_full_params(
    ticker: str = "SPY",
    period: str = "2y",
    train_ratio: float = 0.7,
    interval: str | None = None,
    n1_grid=(10, 12, 14, 16),
    n2_grid=(22, 26, 30, 34),
    n3_grid=(7, 9, 11, 13),
    alpha_grid=(0.1, 0.3, 0.5, 0.7),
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

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"]).copy()
    close = df["Close"].astype(float)

    split = int(len(close) * train_ratio)
    close_train = close.iloc[:split]
    close_val = close.iloc[split:]

    best_ce = np.inf
    best_params = None

    total = len(n1_grid) * len(n2_grid) * len(n3_grid) * len(alpha_grid)
    if verbose:
        print(f"탐색 시작 (총 조합 수: {total}개)")
        print(f"Train size={len(close_train)}, Val size={len(close_val)}")

    for n1 in n1_grid:
        for n2 in n2_grid:
            if n1 >= n2:
                continue
            for alpha in alpha_grid:
                for n3 in n3_grid:
                    macd_t, sig_t = build_generalized_macd(close_train, n1, n2, n3, alpha)
                    ce_train = calculate_cross_entropy_direction(close_train, macd_t, sig_t, zwin=zwin, beta=beta)
                    if not np.isfinite(ce_train):
                        continue

                    macd_v, sig_v = build_generalized_macd(close_val, n1, n2, n3, alpha)
                    ce_val = calculate_cross_entropy_direction(close_val, macd_v, sig_v, zwin=zwin, beta=beta)
                    if not np.isfinite(ce_val):
                        continue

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
# 5) Visualization helpers
# ============================================================
def set_dark_plot_style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "axes.facecolor": "#000000",
        "figure.facecolor": "#000000",
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "grid.color": "#333333",
        "legend.facecolor": "#111111",
        "legend.edgecolor": "#222222",
        "font.size": 10,
    })


def make_signals_and_portfolio(df_plot: pd.DataFrame) -> pd.DataFrame:
    out = df_plot.copy()
    out["diff"] = out["MACD"] - out["Signal"]
    out["diff_prev"] = out["diff"].shift(1)

    # crossover signals
    out["Buy_Signal"] = ((out["diff_prev"] <= 0) & (out["diff"] > 0)).astype(int)
    out["Sell_Signal"] = ((out["diff_prev"] >= 0) & (out["diff"] < 0)).astype(int)

    # long/flat position
    pos = np.zeros(len(out), dtype=float)
    in_pos = False
    for i in range(len(out)):
        if (not in_pos) and out["Buy_Signal"].iloc[i] == 1:
            in_pos = True
        elif in_pos and out["Sell_Signal"].iloc[i] == 1:
            in_pos = False
        pos[i] = 1.0 if in_pos else 0.0
    out["Position"] = pos

    # portfolio curve (no fees/slippage)
    out["ret"] = out["Close"].pct_change().fillna(0.0)
    out["strategy_ret"] = out["Position"].shift(1).fillna(0.0) * out["ret"]  # next-bar execution
    out["Portfolio"] = (1.0 + out["strategy_ret"]).cumprod()

    out["Hist"] = out["diff"]
    return out


def plot_macd_bundle(df_plot: pd.DataFrame, title: str = "", save_dir: str | None = "figures"):
    set_dark_plot_style()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # 3-panel: price / macd / hist
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, sharex=True,
        gridspec_kw={"height_ratios": [2, 1, 1]},
        figsize=(16, 9)
    )

    # Price + markers
    ax1.plot(df_plot["date"], df_plot["Close"], linewidth=1.6, label="Close")
    buys = df_plot[df_plot["Buy_Signal"] == 1]
    sells = df_plot[df_plot["Sell_Signal"] == 1]
    ax1.scatter(buys["date"], buys["Close"], marker="^", s=90, label="Buy", zorder=5)
    ax1.scatter(sells["date"], sells["Close"], marker="v", s=90, label="Sell", zorder=5)
    ax1.set_ylabel("Price")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left")
    if title:
        ax1.set_title(title, fontsize=14)

    # MACD
    ax2.plot(df_plot["date"], df_plot["MACD"], linewidth=1.2, label="MACD")
    ax2.plot(df_plot["date"], df_plot["Signal"], linewidth=1.2, label="Signal")
    ax2.axhline(0, linestyle="--", linewidth=1)
    ax2.set_ylabel("MACD")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left")

    # Histogram
    colors = np.where(df_plot["Hist"] >= 0, "#00FF88", "#FF5555")
    ax3.bar(df_plot["date"], df_plot["Hist"], color=colors, width=1)
    ax3.axhline(0, linestyle="--", linewidth=1)
    ax3.set_ylabel("Hist")
    ax3.grid(True, linestyle="--", alpha=0.3)

    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    plt.tight_layout()

    if save_dir is not None:
        f1 = os.path.join(save_dir, "figure1_price_macd_hist.png")
        fig.savefig(f1, dpi=200, bbox_inches="tight")

    plt.show()

    # portfolio figure
    fig2, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df_plot["date"], df_plot["Portfolio"], linewidth=2.2, label="Portfolio")
    ax.set_title("Portfolio Value (Long/Flat, next-bar execution)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left")

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig2.autofmt_xdate()
    plt.tight_layout()

    if save_dir is not None:
        f2 = os.path.join(save_dir, "figure2_portfolio_value.png")
        fig2.savefig(f2, dpi=200, bbox_inches="tight")

    plt.show()

    if save_dir is not None:
        print(f"Saved: {f1}\nSaved: {f2}")


# ============================================================
# 6) Example run + visualization
# ============================================================
if __name__ == "__main__":
    best_params, df = find_optimal_macd_full_params(
        ticker="SPY",
        period="2y",
        train_ratio=0.7,
        interval=None,
        zwin=60,
        beta=1.0,
        verbose=True
    )

    close = df["Close"].astype(float)
    macd_line, signal_line = build_generalized_macd(
        close,
        best_params["n1"],
        best_params["n2"],
        best_params["n3"],
        best_params["alpha"],
    )

    # latest snapshot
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

    # ---- build plotting dataframe ----
    df_plot = pd.DataFrame({
        "date": df.index,
        "Close": close.values,
        "MACD": macd_line.values,
        "Signal": signal_line.values,
    }).dropna().reset_index(drop=True)

    df_plot = make_signals_and_portfolio(df_plot)

    title = (
        f"{best_params['ticker']} | n1={best_params['n1']} "
        f"n2={best_params['n2']} n3={best_params['n3']} "
        f"alpha={best_params['alpha']} | CE(val)={best_params['ce_val']:.4f}"
    )
    plot_macd_bundle(df_plot, title=title, save_dir="figures")  # save_dir=None 하면 저장 안 함
