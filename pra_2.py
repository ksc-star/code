import yfinance as yf
import pandas as pd
import numpy as np

# -----------------------------
# 1) 데이터 로드
# -----------------------------
df = yf.download("005930.KS", start="2024-01-01")
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

prices = df["Close"].astype(float).values
N = len(prices)
if N < 60:
    raise ValueError("데이터가 너무 짧습니다. 기간을 더 늘려주세요.")

# -----------------------------
# 2) Train/Test split (누수 방지)
# -----------------------------
split = int(N * 0.7)
prices_tr = prices[:split]
prices_te = prices[split:]

def make_labels(prices_):
    # y_t = 1[r_{t+1} > 0], length = len(prices_)-1
    return (np.diff(prices_) > 0).astype(int)

y_tr = make_labels(prices_tr)
y_te = make_labels(prices_te)

# -----------------------------
# 3) 유틸 함수
# -----------------------------
def sigmoid(x):
    # overflow 방지 (선택)
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

def ema_n(data, n):
    # n >= 1
    alpha = 2.0 / (n + 1.0)
    out = np.empty_like(data, dtype=float)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = alpha * data[i] + (1.0 - alpha) * out[i-1]
    return out

def macd_hist_from_ns(prices_, n_fast, n_slow, n_sig):
    ema_fast = ema_n(prices_, n_fast)
    ema_slow = ema_n(prices_, n_slow)
    macd = ema_fast - ema_slow
    signal = ema_n(macd, n_sig)
    hist = macd - signal
    return hist

def cross_entropy_from_hist(hist, y, mean_, std_, eps=1e-12):
    """
    hist[t]로 y[t] (t -> t+1) 예측
    - hist 길이 = T, y 길이 = T-1
    - 사용: hist[:-1]와 y 정렬
    """
    h = hist[:-1]  # length = len(y)
    z = (h - mean_) / (std_ + eps)
    p = sigmoid(z)
    ce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return ce

# -----------------------------
# 4) 베이지안 최적화(Optuna)
# -----------------------------
import optuna

def objective(trial):
    # (A) α_base와 비율 3개 샘플링
    alpha_base = trial.suggest_float("alpha_base", 0.02, 0.25)  # 현실적 범위 권장
    c_f = trial.suggest_float("c_f", 0.10, 1.50)
    c_s = trial.suggest_float("c_s", 0.20, 3.00)
    c_sig = trial.suggest_float("c_sig", 0.05, 1.50)

    # (B) 제약: slow > fast (비율 기준)
    if c_s <= c_f:
        return float("inf")

    # (C) α -> n_base 변환
    n_base = (2.0 / alpha_base) - 1.0

    # (D) 비율로 n 계산 (정수화 + 최소값 보정)
    n_fast = int(round(c_f * n_base))
    n_slow = int(round(c_s * n_base))
    n_sig  = int(round(c_sig * n_base))

    # 최소 기간 보정
    n_fast = max(2, n_fast)
    n_slow = max(3, n_slow)
    n_sig  = max(2, n_sig)

    # 핵심 제약 재확인
    if n_slow <= n_fast:
        return float("inf")

    # (E) Train에서 hist 계산
    hist_tr = macd_hist_from_ns(prices_tr, n_fast, n_slow, n_sig)

    # (F) 확률 변환 스케일: Train에서만 평균/표준편차 추정
    #     (test에서 재추정하면 누수로 보일 수 있어 train 기준으로 고정)
    h_used = hist_tr[:-1]
    mean_ = float(np.mean(h_used))
    std_  = float(np.std(h_used)) + 1e-12

    # (G) Train CE 계산
    ce_tr = cross_entropy_from_hist(hist_tr, y_tr, mean_, std_)

    # (선택) 너무 극단적으로 큰 n이 나오면 패널티(과제 요구 없으면 빼도 됨)
    # ce_tr += 0.0001 * (n_fast + n_slow + n_sig)

    return ce_tr

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=150, show_progress_bar=False)

best = study.best_params
alpha_base = best["alpha_base"]
c_f, c_s, c_sig = best["c_f"], best["c_s"], best["c_sig"]

n_base = (2.0 / alpha_base) - 1.0
n_fast = max(2, int(round(c_f * n_base)))
n_slow = max(3, int(round(c_s * n_base)))
n_sig  = max(2, int(round(c_sig * n_base)))

print("-" * 40)
print("Best (alpha_base, c_f, c_s, c_sig):")
print(best)
print(f"Derived n_base ~ {n_base:.2f}")
print(f"Derived (n_fast, n_slow, n_signal) = ({n_fast}, {n_slow}, {n_sig})")
print(f"Train CE (best) = {study.best_value:.6f}")

# -----------------------------
# 5) Test 검증 (Train 스케일(mean/std)로만!)
# -----------------------------
hist_tr = macd_hist_from_ns(prices_tr, n_fast, n_slow, n_sig)
mean_tr = float(np.mean(hist_tr[:-1]))
std_tr  = float(np.std(hist_tr[:-1])) + 1e-12

hist_te = macd_hist_from_ns(prices_te, n_fast, n_slow, n_sig)
test_ce = cross_entropy_from_hist(hist_te, y_te, mean_tr, std_tr)

# 참고용: 방향 적중률(확률 0.5 기준)
p_te = sigmoid((hist_te[:-1] - mean_tr) / std_tr)
pred_dir = (p_te >= 0.5).astype(int)
hit = np.mean(pred_dir == y_te)

print("-" * 40)
print(f"Test CE = {test_ce:.6f}")
print(f"Test Hit Rate = {hit*100:.2f}%")
