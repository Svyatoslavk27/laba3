import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import shapiro
from pathlib import Path


# НАЛАШТУВАННЯ

T = 1.0
DT = 0.01
K = 200
SEED = 42

# Семінар 3, завдання 1:
# M = 3000 (1000, 10000), використати розглянуті зображення вінерівського процесу
BS_M_VALUES = [1000, 3000, 10000]
BS_REPRESENTATIONS = ["W1", "W2", "W3"]

# Семінар 3, завдання 2:
# M = 5000, всі три зображення, параметри з таблиці 1
HESTON_M = 5000
HESTON_REPRESENTATIONS = ["W1", "W2", "W3"]
HESTON_PARAMS = [
    {"mu": 0.4, "k": 2.0, "theta": 0.1, "eps": 1.3},
    {"mu": -0.3, "k": 1.0, "theta": 0.9, "eps": 0.7},
    {"mu": 1.1, "k": -0.5, "theta": -0.7, "eps": -0.5},
]

# Початкові значення: рівномірний або гауссівський розподіл
S0_MODE = "uniform"      # "uniform" або "normal"
SIGMA0_MODE = "uniform"  # "uniform" або "normal"

# Для Блека–Шоулза sigma = const
BS_SIGMA = 0.2

# У семінарському сказано, що в Хестона можна розглядати незалежні W1 і W2
RHO = 0.0

# Папки для збереження графіків
OUTPUT_DIR = Path("seminar3_plots")
BS_DIR = OUTPUT_DIR / "black_scholes"
HESTON_DIR = OUTPUT_DIR / "heston"

for folder in [OUTPUT_DIR, BS_DIR, HESTON_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)
t_grid = np.arange(0.0, T + DT, DT)



# ДОПОМІЖНІ ФУНКЦІЇ

def print_header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def shapiro_test(x: np.ndarray, max_size: int = 5000) -> tuple[float, float]:
    """
    Критерій Шапіро–Вілка.
    Якщо вибірка завелика, беремо підвибірку.
    """
    x = np.asarray(x).ravel()
    if x.size > max_size:
        idx = np.linspace(0, x.size - 1, max_size, dtype=int)
        x = x[idx]
    stat, pvalue = shapiro(x)
    return float(stat), float(pvalue)


def save_figure(folder: Path, filename: str) -> None:
    plt.tight_layout()
    plt.savefig(folder / filename, dpi=200, bbox_inches="tight")
    plt.close()


def safe_suffix(text: str) -> str:
    return (
        text.replace(".", "_")
            .replace("-", "m")
            .replace(" ", "_")
            .replace("=", "")
            .replace(",", "_")
    )


def generate_S0() -> float:
    if S0_MODE == "uniform":
        # рівномірний розподіл
        return float(rng.uniform(95.0, 105.0))
    elif S0_MODE == "normal":
        # гауссівський розподіл
        return float(abs(rng.normal(100.0, 5.0)))
    raise ValueError("Unknown S0_MODE")


def generate_sigma0() -> float:
    if SIGMA0_MODE == "uniform":
        return float(rng.uniform(0.05, 0.30))
    elif SIGMA0_MODE == "normal":
        return float(abs(rng.normal(0.20, 0.05)))
    raise ValueError("Unknown SIGMA0_MODE")



# ЗОБРАЖЕННЯ ВІНЕРІВСЬКОГО ПРОЦЕСУ ЗІ СЕМІНАРСЬКОГО

def prepare_w1_basis(M: int, t: np.ndarray) -> np.ndarray:
    """
    W1(M,t) = sqrt(2) * sum_{k=1}^M eta_k * sin((k-1/2)pi t) / (pi(k-1/2))
    """
    k = np.arange(1, M + 1, dtype=float)
    coeff = np.sqrt(2.0) / (np.pi * (k - 0.5))
    basis = np.sin(np.pi * np.outer(k - 0.5, t))
    return coeff[:, None] * basis


def prepare_w2_basis(M: int, t: np.ndarray) -> np.ndarray:
    """
    W2(M,t) = t*eta0 + sqrt(2) * sum_{i=1}^M eta_i * sin(i*pi*t)/(i*pi)
    """
    i = np.arange(1, M + 1, dtype=float)
    return np.sqrt(2.0) * np.sin(np.pi * np.outer(i, t)) / (np.pi * i)[:, None]


def prepare_w3_basis(M: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    W3(M,t) = t*eta0 + sqrt(2) * sum_{i=1}^M[
        eta1_i * sin(2*pi*i*t)/(2*pi*i) +
        eta2_i * (1 - cos(2*pi*i*t))/(2*pi*i)
    ]
    """
    i = np.arange(1, M + 1, dtype=float)
    sin_part = np.sqrt(2.0) * np.sin(2.0 * np.pi * np.outer(i, t)) / (2.0 * np.pi * i)[:, None]
    cos_part = np.sqrt(2.0) * (1.0 - np.cos(2.0 * np.pi * np.outer(i, t))) / (2.0 * np.pi * i)[:, None]
    return sin_part, cos_part


def simulate_w1_path(M: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    basis = prepare_w1_basis(M, t)
    eta = rng.standard_normal(M)
    path = np.sum(eta[:, None] * basis, axis=0)
    return path, eta


def simulate_w2_path(M: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    basis = prepare_w2_basis(M, t)
    eta0 = float(rng.standard_normal())
    eta = rng.standard_normal(M)
    path = eta0 * t + np.sum(eta[:, None] * basis, axis=0)
    return path, np.concatenate(([eta0], eta))


def simulate_w3_path(M: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sin_part, cos_part = prepare_w3_basis(M, t)
    eta0 = float(rng.standard_normal())
    eta1 = rng.standard_normal(M)
    eta2 = rng.standard_normal(M)
    path = eta0 * t + np.sum(eta1[:, None] * sin_part + eta2[:, None] * cos_part, axis=0)
    return path, np.concatenate(([eta0], eta1, eta2))


def simulate_wiener_path(rep: str, M: int, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if rep == "W1":
        return simulate_w1_path(M, t)
    if rep == "W2":
        return simulate_w2_path(M, t)
    if rep == "W3":
        return simulate_w3_path(M, t)
    raise ValueError(f"Unknown representation: {rep}")



# МОДЕЛЬ БЛЕКА–ШОУЛЗА ЗІ СЕМІНАРСЬКОГО
# dS(t) = mu*S(t)*dt + sqrt(sigma)*S(t)*dW(t)

def simulate_black_scholes_path(
    W: np.ndarray,
    S0: float,
    mu: float,
    sigma_const: float,
    dt: float
) -> np.ndarray:
    S = np.zeros_like(W)
    S[0] = S0

    dW = np.diff(W)
    for i in range(len(dW)):
        S[i + 1] = S[i] + mu * S[i] * dt + np.sqrt(sigma_const) * S[i] * dW[i]
        S[i + 1] = max(S[i + 1], 1e-10)
    return S


def run_black_scholes_experiment(rep: str, M: int, K: int, mu: float = 0.1, sigma_const: float = BS_SIGMA) -> None:
    print_header(f"СЕМІНАР 3 | Блека–Шоулз | {rep} | M={M}")

    # Перевірка нормальності eta
    _, eta = simulate_wiener_path(rep, M, t_grid)
    stat_eta, p_eta = shapiro_test(eta)
    print(f"Shapiro-Wilk для eta: statistic = {stat_eta:.6f}, p-value = {p_eta:.6f}")

    # Перевірка нормальності приростів Wiener-процесу
    W_single, _ = simulate_wiener_path(rep, M, t_grid)
    dW_single = np.diff(W_single)
    stat_dW, p_dW = shapiro_test(dW_single)
    print(f"Shapiro-Wilk для приростів W: statistic = {stat_dW:.6f}, p-value = {p_dW:.6f}")

    W_paths = []
    S_paths = []

    for _ in range(K):
        S0 = generate_S0()
        W, _ = simulate_wiener_path(rep, M, t_grid)
        S = simulate_black_scholes_path(W=W, S0=S0, mu=mu, sigma_const=sigma_const, dt=DT)

        W_paths.append(W)
        S_paths.append(S)

    W_paths = np.array(W_paths)
    S_paths = np.array(S_paths)

    mean_W = np.mean(W_paths, axis=0)
    var_W = np.var(W_paths, axis=0, ddof=1)

    mean_S = np.mean(S_paths, axis=0)
    var_S = np.var(S_paths, axis=0, ddof=1)

    terminal_prices = S_paths[:, -1]

    print(f"E[W(T)] ≈ {mean_W[-1]:.6f}")
    print(f"Var[W(T)] ≈ {var_W[-1]:.6f}")
    print(f"E[S(T)] ≈ {np.mean(terminal_prices):.6f}")
    print(f"Var[S(T)] ≈ {np.var(terminal_prices, ddof=1):.6f}")

    # 1. Реалізації вінерівського процесу, середнє та дисперсія
    plt.figure(figsize=(10, 6))
    for i in range(min(5, K)):
        plt.plot(t_grid, W_paths[i], linewidth=1.2, alpha=0.9)
    plt.plot(t_grid, mean_W, linewidth=2.5, label="Середнє")
    plt.plot(t_grid, np.sqrt(var_W), "--", linewidth=2.0, label="+√Var")
    plt.plot(t_grid, -np.sqrt(var_W), "--", linewidth=2.0, label="-√Var")
    plt.title(f"Вінерівський процес: {rep}, M={M}")
    plt.xlabel("t")
    plt.ylabel("W(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(BS_DIR, f"{rep}_M{M}_wiener.png")

    # 2. Траєкторії ціни акцій, середнє та дисперсія
    plt.figure(figsize=(10, 6))
    for i in range(min(5, K)):
        plt.plot(t_grid, S_paths[i], linewidth=1.2, alpha=0.9)
    plt.plot(t_grid, mean_S, linewidth=2.5, label="Середня ціна")
    plt.plot(t_grid, mean_S + np.sqrt(var_S), "--", linewidth=2.0, label="+σ")
    plt.plot(t_grid, np.maximum(mean_S - np.sqrt(var_S), 0.0), "--", linewidth=2.0, label="-σ")
    plt.title(f"Модель Блека–Шоулза: {rep}, M={M}")
    plt.xlabel("t")
    plt.ylabel("S(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(BS_DIR, f"{rep}_M{M}_stock_price.png")

    # 3. Гістограма S(T)
    plt.figure(figsize=(9, 5))
    plt.hist(terminal_prices, bins=20, edgecolor="black")
    plt.title(f"Гістограма S(T): Блека–Шоулз, {rep}, M={M}")
    plt.xlabel("S(T)")
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    save_figure(BS_DIR, f"{rep}_M{M}_terminal_hist.png")



# МОДЕЛЬ ХЕСТОНА ЗІ СЕМІНАРСЬКОГО
# S(t+dt) = S(t) + mu*S(t)dt + sqrt(sigma(t))*S(t)*(W1(t+dt)-W1(t))
# sigma(t+dt) = sigma(t) + k(theta-sigma(t))dt + eps*sqrt(sigma(t))*(W2(t+dt)-W2(t))

def simulate_heston_path(
    W1: np.ndarray,
    W2: np.ndarray,
    S0: float,
    sigma0: float,
    mu: float,
    k: float,
    theta: float,
    eps: float,
    dt: float
) -> tuple[np.ndarray, np.ndarray]:
    S = np.zeros_like(W1)
    sigma = np.zeros_like(W1)

    S[0] = S0
    sigma[0] = max(sigma0, 1e-10)

    dW1 = np.diff(W1)
    dW2 = np.diff(W2)

    for i in range(len(dW1)):
        current_sigma = max(sigma[i], 0.0)
        sqrt_sigma = np.sqrt(current_sigma)

        S[i + 1] = S[i] + mu * S[i] * dt + sqrt_sigma * S[i] * dW1[i]
        sigma[i + 1] = sigma[i] + k * (theta - sigma[i]) * dt + eps * sqrt_sigma * dW2[i]

        S[i + 1] = max(S[i + 1], 1e-10)
        sigma[i + 1] = max(sigma[i + 1], 0.0)

    return S, sigma


def build_wiener_pair(rep: str, M: int, rho: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Якщо rho = 0, беремо незалежні W1 та W2.
    Якщо rho != 0, будуємо W2 = rho*W1 + sqrt(1-rho^2)*W_aux.
    """
    W1, _ = simulate_wiener_path(rep, M, t_grid)

    if abs(rho) < 1e-12:
        W2, _ = simulate_wiener_path(rep, M, t_grid)
        return W1, W2

    W_aux, _ = simulate_wiener_path(rep, M, t_grid)
    W2 = rho * W1 + np.sqrt(1.0 - rho**2) * W_aux
    return W1, W2


def run_heston_experiment(rep: str, M: int, K: int, params: dict, rho: float = 0.0) -> None:
    mu = params["mu"]
    k = params["k"]
    theta = params["theta"]
    eps = params["eps"]

    print_header(
        f"СЕМІНАР 3 | Хестон | {rep} | M={M} | "
        f"mu={mu}, k={k}, theta={theta}, eps={eps}, rho={rho}"
    )

    S_paths = []
    sigma_paths = []
    W1_paths = []
    W2_paths = []

    for _ in range(K):
        S0 = generate_S0()
        sigma0 = generate_sigma0()

        W1, W2 = build_wiener_pair(rep, M, rho=rho)
        S, sigma = simulate_heston_path(
            W1=W1,
            W2=W2,
            S0=S0,
            sigma0=sigma0,
            mu=mu,
            k=k,
            theta=theta,
            eps=eps,
            dt=DT
        )

        W1_paths.append(W1)
        W2_paths.append(W2)
        S_paths.append(S)
        sigma_paths.append(sigma)

    W1_paths = np.array(W1_paths)
    W2_paths = np.array(W2_paths)
    S_paths = np.array(S_paths)
    sigma_paths = np.array(sigma_paths)

    mean_S = np.mean(S_paths, axis=0)
    var_S = np.var(S_paths, axis=0, ddof=1)

    mean_sigma = np.mean(sigma_paths, axis=0)
    var_sigma = np.var(sigma_paths, axis=0, ddof=1)

    terminal_S = S_paths[:, -1]
    terminal_sigma = sigma_paths[:, -1]

    print(f"E[S(T)] ≈ {np.mean(terminal_S):.6f}")
    print(f"Var[S(T)] ≈ {np.var(terminal_S, ddof=1):.6f}")
    print(f"E[sigma(T)] ≈ {np.mean(terminal_sigma):.6f}")
    print(f"Var[sigma(T)] ≈ {np.var(terminal_sigma, ddof=1):.6f}")

    suffix = safe_suffix(f"{rep}_mu={mu}_k={k}_theta={theta}_eps={eps}")

    # 1. Траєкторії ціни акцій
    plt.figure(figsize=(10, 6))
    for i in range(min(5, K)):
        plt.plot(t_grid, S_paths[i], linewidth=1.2, alpha=0.9)
    plt.plot(t_grid, mean_S, linewidth=2.5, label="Середня ціна")
    plt.title(f"Модель Хестона: ціна акцій ({rep})")
    plt.xlabel("t")
    plt.ylabel("S(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(HESTON_DIR, f"{suffix}_stock.png")

    # 2. Траєкторії волатильності
    plt.figure(figsize=(10, 6))
    for i in range(min(5, K)):
        plt.plot(t_grid, sigma_paths[i], linewidth=1.2, alpha=0.9)
    plt.plot(t_grid, mean_sigma, linewidth=2.5, label="Середня волатильність")
    plt.title(f"Модель Хестона: волатильність ({rep})")
    plt.xlabel("t")
    plt.ylabel("sigma(t)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(HESTON_DIR, f"{suffix}_volatility.png")

    # 3. Гістограма кінцевих цін
    plt.figure(figsize=(9, 5))
    plt.hist(terminal_S, bins=20, edgecolor="black")
    plt.title(f"Гістограма S(T): Хестон ({rep})")
    plt.xlabel("S(T)")
    plt.ylabel("Частота")
    plt.grid(True, alpha=0.3)
    save_figure(HESTON_DIR, f"{suffix}_terminal_hist.png")

    # 4. Один приклад спільних траєкторій W1, W2, S, sigma
    plt.figure(figsize=(10, 6))
    plt.plot(t_grid, W1_paths[0], label="Вінерівський процес W1")
    plt.plot(t_grid, W2_paths[0], label="Вінерівський процес W2")
    plt.plot(t_grid, S_paths[0], label="Ціна акцій S(t)")
    plt.plot(t_grid, sigma_paths[0], label="Волатильність sigma(t)")
    plt.title(f"Хестон: приклад траєкторій ({rep})")
    plt.xlabel("t")
    plt.grid(True, alpha=0.3)
    plt.legend()
    save_figure(HESTON_DIR, f"{suffix}_combined.png")



# ЗАПУСК УСЬОГО СЕМІНАРУ 3

def task1_black_scholes():
    print_header("СЕМІНАР 3 — ЗАВДАННЯ 1: ЦІНА АКЦІЙ НА ОСНОВІ МОДЕЛІ БЛЕКА–ШОУЛЗА")
    for rep in BS_REPRESENTATIONS:
        for M in BS_M_VALUES:
            run_black_scholes_experiment(rep=rep, M=M, K=K, mu=0.1, sigma_const=BS_SIGMA)


def task2_heston():
    print_header("СЕМІНАР 3 — ЗАВДАННЯ 2: ЦІНА АКЦІЙ НА ОСНОВІ МОДЕЛІ ХЕСТОНА")
    for params in HESTON_PARAMS:
        for rep in HESTON_REPRESENTATIONS:
            run_heston_experiment(rep=rep, M=HESTON_M, K=K, params=params, rho=RHO)


if __name__ == "__main__":
    task1_black_scholes()
    task2_heston()
    print("\nГотово. Графіки збережено в папку:", OUTPUT_DIR.resolve())
    
