import time
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("ЛАБОРАТОРНАЯ РАБОТА №8")
print("Вариант 4: A = [[4,1,0],[1,4,1],[0,1,4]], b = (1,1,1)^T")
print("=" * 60)

# Матрица и вектор правой части варианта 4
A = np.array([[4.0, 1.0, 0.0],
              [1.0, 4.0, 1.0],
              [0.0, 1.0, 4.0]])
b = np.array([1.0, 1.0, 1.0])

# =====================================================================
# ЗАДАНИЕ 1: Классический метод Грама-Шмидта
# =====================================================================

def gram_schmidt_classical(A):
    """
    Классический метод Грама-Шмидта для QR-разложения.
    Возвращает Q и R.
    """
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] < 1e-15:
            raise ValueError(f"Столбец {j} линейно зависим")
        Q[:, j] = v / R[j, j]
    return Q, R

# =====================================================================
# ЗАДАНИЕ 2: Модифицированный метод Грама-Шмидта
# =====================================================================

def gram_schmidt_modified(A):
    """
    Модифицированный метод Грама-Шмидта (более устойчивый).
    Возвращает Q и R.
    """
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    V = A.astype(float).copy()
    for i in range(n):
        R[i, i] = np.linalg.norm(V[:, i])
        if R[i, i] < 1e-15:
            raise ValueError(f"Столбец {i} линейно зависим")
        Q[:, i] = V[:, i] / R[i, i]
        for j in range(i + 1, n):
            R[i, j] = np.dot(Q[:, i], V[:, j])
            V[:, j] = V[:, j] - R[i, j] * Q[:, i]
    return Q, R

# =====================================================================
# ЗАДАНИЕ 3: Метод Хаусхолдера
# =====================================================================

def householder(A):
    """
    QR-разложение методом отражений Хаусхолдера.
    Возвращает Q и R.
    """
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for k in range(n):
        # Формируем вектор v для отражения
        x = R[k:, k].copy()
        if np.linalg.norm(x) < 1e-15:
            continue
        v = x.copy()
        sign = 1.0 if v[0] >= 0 else -1.0   # sign(0) считаем равным +1
        v[0] = v[0] + sign * np.linalg.norm(x)
        v = v / np.linalg.norm(v)
        # Применяем отражение к R
        R[k:, k:] = R[k:, k:] - 2 * np.outer(v, np.dot(v, R[k:, k:]))
        # Накапливаем Q
        H = np.eye(m)
        H[k:, k:] = H[k:, k:] - 2 * np.outer(v, v)
        Q = Q @ H
    return Q[:, :n], R[:n, :n]

# =====================================================================
# ЗАДАНИЕ 4: Метод Гивенса
# =====================================================================

def givens(A):
    """
    QR-разложение методом вращений Гивенса.
    Возвращает Q и R.
    """
    m, n = A.shape
    R = A.astype(float).copy()
    Q = np.eye(m)
    for j in range(n):
        for i in range(m - 1, j, -1):
            a = R[i - 1, j]
            b_ = R[i, j]
            if abs(b_) < 1e-15:
                continue
            # Вычисляем c и s
            r = np.sqrt(a * a + b_ * b_)
            c = a / r
            s = -b_ / r
            # Применяем вращение к R
            G = np.eye(m)
            G[i - 1, i - 1] = c
            G[i, i] = c
            G[i - 1, i] = -s
            G[i, i - 1] = s
            R = G @ R
            Q = Q @ G.T
    return Q[:, :n], R[:n, :n]

methods = [
    ("Классич. Г-Ш", gram_schmidt_classical),
    ("Модифиц. Г-Ш", gram_schmidt_modified),
    ("Хаусхолдер", householder),
    ("Гивенс", givens),
]

def errors_of(Q, R, A):
    """Ошибки ортогональности и разложения (норма Фробениуса)."""
    orth = np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord='fro')
    qr = np.linalg.norm(A - Q @ R, ord='fro')
    return orth, qr

np.set_printoptions(precision=6, suppress=True, linewidth=100)
print("\nМатрица A:")
print(A)

for idx, (name, method) in enumerate(methods, 1):
    print(f"\n--- Задание {idx}: {name} ---")
    Q, R = method(A)
    orth_err, qr_err = errors_of(Q, R, A)
    print("Q =")
    print(Q)
    print("R =")
    print(R)
    print(f"||Q^T Q - I||_F = {orth_err:.2e}")
    print(f"||A - QR||_F    = {qr_err:.2e}")

# =====================================================================
# ЗАДАНИЕ 5: Сравнение методов
# =====================================================================

print("\n--- Задание 5: Сравнение методов ---")
print(f"{'Метод':<18} {'||Q^T Q - I||':<20} {'||A - QR||':<20} {'Время (мс)':<12}")
print("-" * 75)

REPEAT = 2000   # усредняем время по многим запускам (3x3 считается за микросекунды)
for name, method in methods:
    start = time.perf_counter()
    for _ in range(REPEAT):
        Q, R = method(A)
    elapsed = (time.perf_counter() - start) * 1000 / REPEAT
    orth_err, qr_err = errors_of(Q, R, A)
    print(f"{name:<18} {orth_err:<20.2e} {qr_err:<20.2e} {elapsed:<12.4f}")

# =====================================================================
# ЗАДАНИЕ 6: Решение СЛАУ через QR-разложение
# =====================================================================

print("\n--- Задание 6: Решение СЛАУ Ax = b ---")
print(f"Вектор b: {b}")

# Решаем через QR-разложение (методом Хаусхолдера)
n = A.shape[0]
Q, R = householder(A)
# Q^T b
qtb = Q.T @ b
# Обратный ход для верхнетреугольной системы R x = Q^T b
x = np.zeros(n)
for i in range(n - 1, -1, -1):
    x[i] = (qtb[i] - np.dot(R[i, i + 1:], x[i + 1:])) / R[i, i]
print(f"Решение QR-методом (Хаусхолдер): {x}")

# Сравнение с numpy.linalg.solve
x_np = np.linalg.solve(A, b)
print(f"Решение numpy.linalg.solve:      {x_np}")
print(f"Разница: {np.linalg.norm(x - x_np):.2e}")
print(f"Невязка ||Ax - b||: {np.linalg.norm(A @ x - b):.2e}")

# Решение остальными методами
print("\nРешение всеми методами:")
for name, method in methods:
    Qm, Rm = method(A)
    xm = np.zeros(n)
    qtbm = Qm.T @ b
    for i in range(n - 1, -1, -1):
        xm[i] = (qtbm[i] - np.dot(Rm[i, i + 1:], xm[i + 1:])) / Rm[i, i]
    print(f"{name:<18} x = {xm}  |x - x_np| = {np.linalg.norm(xm - x_np):.2e}")

# =====================================================================
# ЗАДАНИЕ 7: Исследование устойчивости
# =====================================================================

print("\n--- Задание 7: Исследование устойчивости ---")
# Матрица Гильберта (плохо обусловленная)
def hilbert(n):
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            H[i, j] = 1.0 / (i + j + 1)
    return H

sizes = [3, 4, 5, 6, 7, 8]
errors = {name: [] for name, _ in methods}

for n in sizes:
    H = hilbert(n)
    for name, method in methods:
        try:
            Q, R = method(H)
            I = np.eye(Q.shape[1])
            orth_err = np.linalg.norm(Q.T @ Q - I, ord='fro')
            errors[name].append(orth_err)
        except Exception:
            errors[name].append(np.nan)

print(f"{'n':<4} {'cond(H)':<12}" + "".join(f"{name:<16}" for name, _ in methods))
print("-" * 80)
for k, n in enumerate(sizes):
    print(f"{n:<4} {np.linalg.cond(hilbert(n)):<12.2e}" +
          "".join(f"{errors[name][k]:<16.2e}" for name, _ in methods))

# Строим график
plt.figure(figsize=(8, 5))
for name in errors:
    if not np.isnan(errors[name]).all():
        plt.semilogy(sizes, errors[name], 'o-', label=name)
plt.title('Ошибка ортогональности Q для матрицы Гильберта')
plt.xlabel('Размер матрицы n')
plt.ylabel('||Q^T Q - I||')
plt.legend()
plt.grid(True)
plt.savefig('lab8_fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("ВСЕ ЗАДАНИЯ ВЫПОЛНЕНЫ")
print("=" * 60)
