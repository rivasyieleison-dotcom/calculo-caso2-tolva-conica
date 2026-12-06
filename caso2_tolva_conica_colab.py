# =====================================================================
# CÁLCULO EN ACCIÓN - CASO 2: TANQUE TOLVA CÓNICO (RAZÓN DE CAMBIO)
# Validación computacional (Fase 3). Pensado para Google Colab:
# pega cada bloque "# %%" en una celda, o ejecuta el archivo completo.
# =====================================================================

# %% [1] Librerías
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# %% [2] Datos del problema
H_TOTAL = 4.0      # m  altura total del cono
R_TOTAL = 2.0      # m  radio superior
QIN = 0.8          # m^3/min  razón de cambio del volumen (neta)
H0 = 2.5           # m  altura del fluido en el instante de análisis

# %% [3] Modelo simbólico (SymPy)
h, t = sp.symbols('h t', positive=True)
r = (R_TOTAL / H_TOTAL) * h            # semejanza de triángulos: r = h/2
V = sp.Rational(1, 3) * sp.pi * r**2 * h
V = sp.simplify(V)                     # V(h) = pi*h^3/12
print("r(h) =", r)
print("V(h) =", V)

dVdh = sp.diff(V, h)                   # dV/dh = pi*h^2/4
print("dV/dh =", sp.simplify(dVdh))

# Regla de la cadena: dV/dt = (dV/dh)(dh/dt)  ->  dh/dt = (dV/dt)/(dV/dh)
Q = sp.symbols('Q', positive=True)     # Q = dV/dt
dhdt = Q / dVdh
print("dh/dt =", sp.simplify(dhdt))

# %% [4] Resultados en el instante h = 2.5 m
dhdt_1 = dhdt.subs({Q: QIN, h: H0})
dhdt_2 = dhdt.subs({Q: 2 * QIN, h: H0})
print(f"dh/dt (Q=0.8) = {sp.nsimplify(dhdt_1)} = {float(dhdt_1):.5f} m/min")
print(f"dh/dt (Q=1.6) = {sp.nsimplify(dhdt_2)} = {float(dhdt_2):.5f} m/min")

# Segunda derivada d2h/dt2 (con Q constante)
d2hdt2 = sp.diff(dhdt, h) * dhdt
d2_val = d2hdt2.subs({Q: QIN, h: H0})
print(f"d2h/dt2 (Q=0.8, h=2.5) = {float(d2_val):.5f} m/min^2  (<0: concavo hacia abajo)")

# Puntos críticos de dh/dt como función de h: ¿existe h con d(dh/dt)/dh = 0 ?
print("Puntos críticos de dh/dt(h):", sp.solve(sp.diff(dhdt, h), h), "-> ninguno (función monótona)")

# %% [5] Riesgo de desbordamiento
V0 = float(V.subs(h, H0))
VMAX = float(V.subs(h, H_TOTAL))
dV = VMAX - V0
print(f"V(2.5) = {V0:.4f} m^3 | V(4) = {VMAX:.4f} m^3 | volumen libre = {dV:.4f} m^3")
print(f"Tiempo hasta llenar con Q=0.8: {dV/QIN:.3f} min")
print(f"Tiempo hasta llenar con Q=1.6: {dV/(2*QIN):.3f} min")

# %% [6] Verificación numérica independiente (diferencias finitas)
def altura(vol):
    return (12 * vol / np.pi) ** (1 / 3)      # h(V) = (12V/pi)^(1/3)

dt = 1e-6
h_a = altura(V0)
h_b = altura(V0 + QIN * dt)
num = (h_b - h_a) / dt
print(f"dh/dt numérico = {num:.5f} m/min  vs analítico = {float(dhdt_1):.5f} m/min")
assert abs(num - float(dhdt_1)) < 1e-4

# %% [7] Gráficas con recta tangente
def h_of_t(tt, Q):
    return altura(V0 + Q * tt)

tt = np.linspace(0, 16, 400)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(tt, h_of_t(tt, QIN), label="h(t), Q = 0.8 m³/min", lw=2)
ax.plot(tt, h_of_t(tt, 2 * QIN), label="h(t), Q = 1.6 m³/min", lw=2, ls="--")
ax.axhline(H_TOTAL, color="red", lw=1.2, label="Borde del tanque (h = 4 m)")
# punto de análisis t = 0 (h = 2.5 m) y recta tangente
pend = float(dhdt_1)
ax.plot(0, H0, "ko", ms=8, label="Instante de análisis (h = 2.5 m)")
tan_t = np.linspace(0, 6, 50)
ax.plot(tan_t, H0 + pend * tan_t, "g-", lw=1.6, label=f"Recta tangente (pend. = {pend:.4f} m/min)")
ax.set_ylim(2, 4.3)
ax.set_xlabel("Tiempo t (min)")
ax.set_ylabel("Altura h (m)")
ax.set_title("Nivel del fluido en el tanque cónico")
ax.grid(alpha=.3)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig("fig_h_vs_t.png", dpi=180)

hh = np.linspace(0.5, 4, 300)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(hh, 4 * QIN / (np.pi * hh**2), lw=2, label="dh/dt, Q = 0.8")
ax.plot(hh, 4 * 2 * QIN / (np.pi * hh**2), lw=2, ls="--", label="dh/dt, Q = 1.6")
ax.plot(H0, float(dhdt_1), "ko", ms=8)
ax.plot(H0, float(dhdt_2), "ks", ms=8)
ax.annotate(f"{float(dhdt_1):.4f}", (H0, float(dhdt_1)), textcoords="offset points", xytext=(8, 8))
ax.annotate(f"{float(dhdt_2):.4f}", (H0, float(dhdt_2)), textcoords="offset points", xytext=(8, 8))
ax.set_xlabel("Altura h (m)")
ax.set_ylabel("dh/dt (m/min)")
ax.set_title("Velocidad de ascenso del nivel en función de la altura")
ax.grid(alpha=.3)
ax.legend()
plt.tight_layout()
plt.savefig("fig_dhdt_vs_h.png", dpi=180)

hh = np.linspace(0, 4, 300)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(hh, np.pi * hh**3 / 12, lw=2, label="V(h) = πh³/12")
ax.plot(H0, V0, "ko", ms=8, label=f"V(2.5) = {V0:.3f} m³")
slope = float(dVdh.subs(h, H0))
hs = np.linspace(1.5, 3.5, 20)
ax.plot(hs, V0 + slope * (hs - H0), "g-", label=f"Tangente (pend. = dV/dh = {slope:.3f} m²)")
ax.set_xlabel("Altura h (m)")
ax.set_ylabel("Volumen V (m³)")
ax.set_title("Volumen en función de la altura")
ax.grid(alpha=.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig_V_vs_h.png", dpi=180)
print("Gráficas guardadas.")
