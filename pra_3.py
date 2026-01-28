import yfinance as yf
import pandas as pd
import numpy as np

# -----------------------------
# 1) 데이터 로드
# -----------------------------
df = yf.download("005930.KS", start="2022-01-01")  # 기간을 조금 늘리면 안정적
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

prices = df["Close"].astype(float).values
N = len(prices)
if N < 120:
    raise ValueError("데이터가 너무 짧습니다. start를 더 과거로 늘려주세요.")

# -----------------------------
# 2) Train/Test split
# -----------------------------
split = int(N * 0.7)
prices_tr = prices[:split]
prices_te = prices[split:]

def make_labels(prices_):
    return (np.diff(prices_) > 0).astype(int)

y_tr = make_labels(prices_tr)
y_te = make_labels(prices_te)

# -----------------------------
# 3) 유틸 함수
# -----------------------------
def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

def ema_n(data, n):
    alpha = 2.0 / (n + 1.0)
    out = np.empty_like(data, dtype=float)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = alpha * data[i] + (1.0 - alpha) * out[i-1]
    return out

def macd_hist(prices_, n_fast, n_slow, n_sig):
    ema_fast = ema_n(prices_, n_fast)
    ema_slow = ema_n(prices_, n_slow)
    macd = ema_fast - ema_slow
    signal = ema_n(macd, n_sig)
    hist = macd - signal
    return hist

def cross_entropy_from_hist(hist, y, mean_, std_, eps=1e-12, z_clip=3.0):
    # hist[t] -> y[t] (t -> t+1) 예측
    h = hist[:-1]  # length = len(y)
    z = (h - mean_) / (std_ + eps)
    # 확신 과잉 방지: 너무 큰 z는 CE를 폭발시킴
    z = np.clip(z, -z_clip, z_clip)
    p = sigmoid(z)
    ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return ce

# -----------------------------
# 4) Optuna Bayesian Optimization (수정판)
# -----------------------------
import optuna

# n의 현실적 상한(원하면 조정)
N_FAST_MAX = 40
N_SLOW_MAX = 120
N_SIG_MAX  = 40

def objective(trial):
    # (A) α_base 범위 축소: 너무 느린 time-scale 방지
    alpha_base = trial.suggest_float("alpha_base", 0.05, 0.20)  # 권장

    # (B) 비율 범위도 현실적으로 축소
    c_f = trial.suggest_float("c_f", 0.20, 1.20)
    c_s = trial.suggest_float("c_s", 0.80, 3.00)
    c_sig = trial.suggest_float("c_sig", 0.10, 1.20)

    # (C) 구조 제약: slow > fast, signal은 fast보다 느리지 않게
    if c_s <= c_f:
        return float("inf")
    if c_sig > c_f:
        return float("inf")

    # (D) α -> n_base 변환
    n_base = (2.0 / alpha_base) - 1.0

    # (E) 비율로 n 계산
    n_fast = int(round(c_f * n_base))
    n_slow = int(round(c_s * n_base))
    n_sig  = int(round(c_sig * n_base))

    # 최소값 보정
    n_fast = max(2, n_fast)
    n_slow = max(3, n_slow)
    n_sig  = max(2, n_sig)

    # 핵심 제약
    if n_slow <= n_fast:
        return float("inf")

    # 상한 제한(장기 과적합 방지)
    if n_fast > N_FAST_MAX or n_slow > N_SLOW_MAX or n_sig > N_SIG_MAX:
        return float("inf")

    # (F) Train hist
    hist_tr = macd_hist(prices_tr, n_fast, n_slow, n_sig)

    # (G) 확률 변환 스케일은 Train 기준으로 고정(누수 방지)
    h_used = hist_tr[:-1]
    mean_ = float(np.mean(h_used))
    std_  = float(np.std(h_used)) + 1e-12

    # (H) Train CE
    ce_tr = cross_entropy_from_hist(hist_tr, y_tr, mean_, std_, z_clip=3.0)

    return ce_tr

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=200, show_progress_bar=False)

best = study.best_params
alpha_base = best["alpha_base"]
c_f, c_s, c_sig = best["c_f"], best["c_s"], best["c_sig"]

n_base = (2.0 / alpha_base) - 1.0
n_fast = max(2, int(round(c_f * n_base)))
n_slow = max(3, int(round(c_s * n_base)))
n_sig  = max(2, int(round(c_sig * n_base)))

print("-" * 45)
print("Best params:", best)
print(f"Derived n_base ~ {n_base:.2f}")
print(f"Derived (n_fast, n_slow, n_signal) = ({n_fast}, {n_slow}, {n_sig})")
print(f"Train CE (best) = {study.best_value:.6f}")

# -----------------------------
# 5) Test 검증 (Train mean/std 고정)
# -----------------------------
hist_tr = macd_hist(prices_tr, n_fast, n_slow, n_sig)
mean_tr = float(np.mean(hist_tr[:-1]))
std_tr  = float(np.std(hist_tr[:-1])) + 1e-12

hist_te = macd_hist(prices_te, n_fast, n_slow, n_sig)
test_ce = cross_entropy_from_hist(hist_te, y_te, mean_tr, std_tr, z_clip=3.0)

# 참고용 hit-rate
z_te = np.clip((hist_te[:-1] - mean_tr) / std_tr, -3.0, 3.0)
p_te = sigmoid(z_te)
pred_dir = (p_te >= 0.5).astype(int)
hit = np.mean(pred_dir == y_te)

print("-" * 45)
print(f"Test CE = {test_ce:.6f}")
print(f"Test Hit Rate = {hit*100:.2f}%")
