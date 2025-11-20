import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Romer Model Simulator", layout="wide")

st.title("📘 Romer (1990) Model — Endogenous Growth Simulator")
st.markdown("""
This application allows you to explore the **Romer (1990) endogenous growth model**,  
comparing:

- **Competitive equilibrium** (private agents ignore knowledge spillovers),
- **Social planner allocation** (internalizes the positive external effect of ideas).

Use the sidebar to modify parameters and observe how human-capital allocation,  
technology, capital, and output evolve over time.
""")

# -------------------------------------------------------------
# SIDEBAR — PARAMETERS
# -------------------------------------------------------------
st.sidebar.header("Model parameters")

alpha = st.sidebar.slider("α — elasticity of HY⋅A", 0.05, 0.8, 0.30, 0.01)
beta = st.sidebar.slider("β — elasticity of L⋅A", 0.05, 0.8, 0.30, 0.01)
delta = st.sidebar.slider("δ — productivity of research", 0.01, 0.20, 0.06, 0.01)
rho = st.sidebar.slider("ρ — discount rate", 0.00, 0.10, 0.02, 0.005)
theta = st.sidebar.slider("θ — inverse IES", 0.5, 5.0, 2.0, 0.1)
H_total = st.sidebar.slider("H — total human capital", 0.2, 5.0, 1.0, 0.1)
L = st.sidebar.slider("L — labour supply", 0.2, 5.0, 1.0, 0.1)
eta = 1.0

s = st.sidebar.slider("s — saving rate", 0.05, 0.8, 0.25, 0.01)

T = st.sidebar.number_input("T — simulation horizon", 50, 500, 150, 10)
dt = st.sidebar.number_input("dt — time step", 0.01, 1.0, 0.1, 0.01)
N = int(T / dt)

adjust_speed = 0.08
time = np.linspace(0, T, N)

# -------------------------------------------------------------
# ANALYTICAL VALUES
# -------------------------------------------------------------

Lambda = alpha / ((1 - alpha - beta)*(alpha + beta))
Theta = alpha / (alpha + beta)

g_eq = (delta * H_total - Lambda * rho) / (theta * Lambda + 1)
g_opt = (delta * H_total - Theta * rho) / (Theta * theta + 1 - Theta)

H_A_eq = np.clip(g_eq / delta, 0, H_total)
H_A_opt = np.clip(g_opt / delta, 0, H_total)

H_Y_eq = H_total - H_A_eq
H_Y_opt = H_total - H_A_opt

st.header("1. Analytical steady-state comparison")

colA, colB = st.columns(2)

with colA:
    st.metric("Equilibrium H_A", f"{H_A_eq:.4f}")
    st.metric("Planner H_A*", f"{H_A_opt:.4f}")

with colB:
    st.metric("Equilibrium growth g", f"{g_eq:.4f}")
    st.metric("Planner growth g*", f"{g_opt:.4f}")


# -------------------------------------------------------------
# FINAL-GOOD PRODUCTION FUNCTION
# -------------------------------------------------------------
def production_Y(K, H_A, A):
    H_Y = H_total - H_A
    return (H_Y * A)**alpha * (L * A)**beta * K**(1 - alpha - beta) * eta**(alpha + beta - 1)


# -------------------------------------------------------------
# SIMULATION
# -------------------------------------------------------------
def simulate_romer(H_A_target):
    H_A = np.zeros(N)
    H_Y = np.zeros(N)
    K = np.zeros(N)
    A = np.zeros(N)
    Y = np.zeros(N)
    C = np.zeros(N)
    g_A = np.zeros(N)

    H_A[0] = 0.2 * H_total
    H_Y[0] = H_total - H_A[0]
    K[0] = 1.0
    A[0] = 1.0

    for t in range(N-1):
        Y[t] = production_Y(K[t], H_A[t], A[t])
        C[t] = (1 - s) * Y[t]

        K[t+1] = K[t] + dt * (s * Y[t])
        A[t+1] = A[t] + dt * (delta * H_A[t] * A[t])
        g_A[t] = delta * H_A[t]

        dH_A = adjust_speed * (H_A_target - H_A[t])
        H_A[t+1] = np.clip(H_A[t] + dt * dH_A, 0, H_total)
        H_Y[t+1] = H_total - H_A[t+1]

    Y[-1] = production_Y(K[-1], H_A[-1], A[-1])
    C[-1] = (1 - s)*Y[-1]
    g_A[-1] = delta * H_A[-1]

    return {"H_A":H_A, "H_Y":H_Y, "K":K, "A":A, "Y":Y, "C":C, "g_A":g_A}


results_eq = simulate_romer(H_A_eq)
results_opt = simulate_romer(H_A_opt)

# -------------------------------------------------------------
# 2. PANEL: H_A(t) and H_Y(t)
# -------------------------------------------------------------
st.header("2. Human capital allocation over time")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(time, results_eq["H_A"], label="H_A — equilibrium")
axes[0].plot(time, results_opt["H_A"], linestyle="--", label="H_A — planner")
axes[0].set_title("Research human capital H_A(t)")
axes[0].set_xlabel("time")
axes[0].legend()

axes[1].plot(time, results_eq["H_Y"], label="H_Y — equilibrium")
axes[1].plot(time, results_opt["H_Y"], linestyle="--", label="H_Y — planner")
axes[1].set_title("Final-good human capital H_Y(t)")
axes[1].set_xlabel("time")
axes[1].legend()

st.pyplot(fig)

st.markdown("""
The planner persistently allocates **more human capital to research**,  
leading to higher long-run growth.
""")


# -------------------------------------------------------------
# 3. Growth rate of technology
# -------------------------------------------------------------
st.header("3. Technology growth g_A(t)")

fig3, ax3 = plt.subplots(figsize=(8,4))
ax3.plot(time, results_eq["g_A"], label="g_A — equilibrium")
ax3.plot(time, results_opt["g_A"], linestyle="--", label="g_A — planner")
ax3.set_xlabel("time")
ax3.set_ylabel("growth rate")
ax3.legend()
st.pyplot(fig3)

# -------------------------------------------------------------
# 4. Log paths of K, Y, C
# -------------------------------------------------------------
st.header("4. Log paths: K(t), Y(t), C(t)")

fig4, ax4 = plt.subplots(figsize=(10,5))

ax4.plot(time, np.log(results_eq["K"]), label="log K — eq")
ax4.plot(time, np.log(results_eq["Y"]), label="log Y — eq")
ax4.plot(time, np.log(results_eq["C"]), label="log C — eq")

ax4.plot(time, np.log(results_opt["K"]), linestyle="--", label="log K — planner")
ax4.plot(time, np.log(results_opt["Y"]), linestyle="--", label="log Y — planner")
ax4.plot(time, np.log(results_opt["C"]), linestyle="--", label="log C — planner")

ax4.set_xlabel("time")
ax4.set_ylabel("log-level")
ax4.legend()

st.pyplot(fig4)

# -------------------------------------------------------------
# 5. Technology log path
# -------------------------------------------------------------
st.header("5. Technology A(t)")

fig5, ax5 = plt.subplots(figsize=(8,4))
ax5.plot(time, np.log(results_eq["A"]), label="log A — eq")
ax5.plot(time, np.log(results_opt["A"]), linestyle="--", label="log A — planner")
ax5.set_xlabel("time")
ax5.set_ylabel("log A")
ax5.legend()
st.pyplot(fig5)

st.success("Model simulation complete. Adjust parameters in the sidebar to explore further!")