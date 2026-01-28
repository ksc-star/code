import yfinance as yf
import pandas as pd
import numpy as np
import optuna

# =========================
# 1) 데이터 로드
# =========================
df = yf.download("005930.KS", start="2020-01-01")  # 더 길게(권장)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

prices = df["Close"].astype(float).values
N = len(prices)
if N < 300:
    raise ValueError("데이터가 너무 짧습니다. start를 더 과거로 늘려주세요.")

# =========================
# 2) Train/Test split
# =========================
split = int(N * 0.7)
prices_tr, prices_te = prices[:split], prices[split:]

def make_labels(pr):
    return (np.diff(pr) > 0).astype(int)

y_tr = make_labels(prices_tr)
y_te = make_labels(prices_te)

# =========================
# 3) 유틸
# =========================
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
    return macd - signal

def ce_from_hist(hist, y, mean_, std_, eps=1e-12, z_clip=2.5):
    h = hist[:-1]  # hist[t] -> y[t]
    z = (h - mean_) / (std_ + eps)
    z = np.clip(z, -z_clip, z_clip)     # 확신 과잉 완화
    p = sigmoid(z)
    return float(-np.mean(y*np.log(p+eps) + (1-y)*np.log(1-p+eps)))

def eval_on_test(nf, ns, nsig):
    # Train 스케일 고정 (누수 방지)
    hist_tr = macd_hist(prices_tr, nf, ns, nsig)
    mean_tr = float(np.mean(hist_tr[:-1]))
    std_tr  = float(np.std(hist_tr[:-1])) + 1e-12

    hist_te = macd_hist(prices_te, nf, ns, nsig)
    test_ce = ce_from_hist(hist_te, y_te, mean_tr, std_tr)

    z_te = np.clip((hist_te[:-1] - mean_tr) / std_tr, -2.5, 2.5)
    p_te = sigmoid(z_te)
    hit = float(np.mean((p_te >= 0.5).astype(int) == y_te))
    return test_ce, hit

# =========================
# 4) Baseline 출력
# =========================
NF0, NS0, NSIG0 = 12, 26, 9
base_ce, base_hit = eval_on_test(NF0, NS0, NSIG0)
print("="*60)
print(f"[Baseline 12/26/9] Test CE = {base_ce:.6f} | Hit = {base_hit*100:.2f}%")
print("="*60)

# =========================
# 5) Bayesian (12,26,9,a) 형태로 최적화
#    a = k (스케일) + 작은 오프셋
# =========================
def objective(trial):
    # a (=k): 0.6~1.6 정도면 (7,16,5) ~ (19,42,14) 범위
    k = trial.suggest_float("a_k", 0.6, 1.6)

    # 관행 근처에서만 약간 조정 (너무 멀리 못 가게)
    d_f   = trial.suggest_int("d_fast",  -3,  3)
    d_s   = trial.suggest_int("d_slow",  -6,  6)
    d_sig = trial.suggest_int("d_sig",   -3,  3)

    nf = int(round(NF0*k)) + d_f
    ns = int(round(NS0*k)) + d_s
    nsig = int(round(NSIG0*k)) + d_sig

    # 최소값/제약
    nf = max(2, nf)
    ns = max(3, ns)
    nsig = max(2, nsig)
    if ns <= nf:
        return float("inf")

    # Train CE 계산
    hist_tr = macd_hist(prices_tr, nf, ns, nsig)
    mean_ = float(np.mean(hist_tr[:-1]))
    std_  = float(np.std(hist_tr[:-1])) + 1e-12
    ce = ce_from_hist(hist_tr, y_tr, mean_, std_)

    return ce

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=250, show_progress_bar=False)

best = study.best_params
k = best["a_k"]
d_f, d_s, d_sig = best["d_fast"], best["d_slow"], best["d_sig"]

nf = max(2, int(round(NF0*k)) + d_f)
ns = max(3, int(round(NS0*k)) + d_s)
nsig = max(2, int(round(NSIG0*k)) + d_sig)

print("Best (12,26,9,a) style params:", best)
print(f"Derived (n_fast, n_slow, n_sig) = ({nf}, {ns}, {nsig})")

opt_ce, opt_hit = eval_on_test(nf, ns, nsig)
print(f"[Tuned] Test CE = {opt_ce:.6f} | Hit = {opt_hit*100:.2f}%")
print("Δ(Test CE) vs Baseline:", opt_ce - base_ce)
print("Δ(Hit)    vs Baseline:", (opt_hit - base_hit)*100, "pp")
print("="*60)
