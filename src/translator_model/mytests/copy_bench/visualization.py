import numpy as np
import matplotlib.pyplot as plt

spe = [
    2.7150862216949463,
    2.3469576835632324,
    2.322322368621826,
    2.315638303756714,
    2.3134045600891113,
    2.309885263442993,
    2.30924129486084,
    2.3081419467926025,
    2.3074240684509277,
    2.306516647338867,
]

rpe = [
    2.6044745445251465,
    2.3454174995422363,
    2.319617509841919,
    2.312113046646118,
    2.3089723587036133,
    2.3080368041992188,
    2.3074893951416016,
    2.3064608573913574,
    2.3061211109161377,
    2.306220054626465,
]

# Шаги (каждая точка = 100 шагов)
x = np.arange(len(spe)) * 100

# Более плотная сетка для промежуточных точек
x_dense = np.linspace(x.min(), x.max(), 300)

# Линейная интерполяция
spe_dense = np.interp(x_dense, x, spe)
rpe_dense = np.interp(x_dense, x, rpe)

plt.figure(figsize=(8, 5))
plt.plot(x_dense, spe_dense, label="Sinusoidal PE")
plt.plot(x_dense, rpe_dense, label="Rotary PE")

plt.yscale("log")  # логарифмическая шкала по оси Y

plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Loss Convergence (Log Scale)")
plt.legend()
plt.grid(True, which="both", linestyle="--", linewidth=0.5)

plt.show()