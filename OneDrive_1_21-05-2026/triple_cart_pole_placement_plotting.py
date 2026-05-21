import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg
from scipy.signal import place_poles
from load_lab_data_triple import load_lab_data_triple

# ============================================================
# 1. PARAMETERS
# ============================================================
m1 = 1.608; m2 = 0.75; m3 = 0.75
k  = 175.0
c2 = 3.68;  c3 = 3.68
alpha  = 12.45
km     = 0.00176
kg_rat = 3.71
R_m    = 1.4
r_p    = 0.0184

# ============================================================
# 2. DERIVED MOTOR TERMS
# ============================================================
ce   = (km**2 * kg_rat**2) / (R_m * r_p**2)
beta = alpha * (km * kg_rat) / (R_m * r_p)

# ============================================================
# 3. STATE-SPACE MATRICES
# ============================================================
A = np.array([
    [ 0, 0, 0, 1, 0, 0],
    [ 0, 0, 0, 0, 1, 0],
    [ 0, 0, 0, 0, 0, 1],
    [-k/m1,  k/m1,     0,     -ce/m1, 0,      0],
    [ k/m2, -2*k/m2,  k/m2,    0,    -c2/m2,  0],
    [ 0,     k/m3,   -k/m3,    0,     0,     -c3/m3]
])

B1      = np.array([[0], [0], [0], [beta/m1], [0], [0]])
C_track = np.array([[0, 0, 1, 0, 0, 0]])

# ============================================================
# 4. TRACKING GAIN + POLE PLACEMENT
# ============================================================
def tracking_gain(A, B1, K, C_track):
    A_cl = A - B1 @ K
    val  = C_track @ linalg.inv(A_cl) @ B1
    return float(-1.0 / val)

def pp_gain(A, B1, poles, C_track):
    result = place_poles(A, B1, poles)
    K = result.gain_matrix
    N = tracking_gain(A, B1, K, C_track)
    return K, N

# ============================================================
# 5. SINGLE MODERATE POLE SET
# ============================================================
poles_mod = np.array([
    -4+25j, -4-25j,
    -4+13j, -4-13j,
    -5, -7
])

K_active, N_active = pp_gain(A, B1, poles_mod, C_track)

print("\n=== Pole Placement (Moderate Set) ===")
print("Desired poles:", poles_mod)
print("Actual poles:", np.sort(linalg.eigvals(A - B1 @ K_active)))
print("K =", K_active.flatten())
print(f"N = {N_active:.4f}")

# ============================================================
# 6. SIMULATION WITH LIMITS
# ============================================================
def simulate(A, B1, K, N, r_signal, t_vec,
             V_limit=12.0, slew_limit=30.0, dt=0.001):

    n = A.shape[0]
    x = np.zeros((n, 1))
    u_prev = 0.0

    x_hist = np.zeros((len(t_vec), n))
    u_hist = np.zeros(len(t_vec))

    for i in range(len(t_vec)):
        u_desired = float(-K @ x) + N * r_signal[i]
        max_change = slew_limit * dt
        u_slewed = u_prev + np.clip(u_desired - u_prev,
                                    -max_change, max_change)
        u = np.clip(u_slewed, -V_limit, V_limit)

        x_hist[i] = x.flatten()
        u_hist[i] = u
        u_prev = u

        xdot = A @ x + B1 * u
        x = x + xdot * dt

    max_v = np.max(np.abs(u_hist))
    max_slew = np.max(np.abs(np.diff(u_hist) / dt))
    return x_hist, u_hist, max_v, max_slew

# ============================================================
# 7. SIMULATION SETTINGS + LAB DATA
# ============================================================
V_limit    = 12.0
slew_limit = 30.0
dt         = 0.001
t_sim      = np.arange(0, 17 + dt, dt)

csv_path = "lab_data/3Kart/pole_placement_moderate_for_plotting.csv"

t_lab, x1_lab, x2_lab, x3_lab, commanded_voltage, commanded_slew, \
cart3_offset, reference_command, actual_voltage = \
    load_lab_data_triple(csv_path, t_sim)

x3_lab = x3_lab - cart3_offset
t_sim_eff = t_sim[:-1]
r_signal = reference_command

# ============================================================
# 8. RUN SIMULATION
# ============================================================
x_hist, u_hist, max_v, max_slew = simulate(
    A, B1, K_active, N_active, r_signal, t_sim_eff,
    V_limit=V_limit, slew_limit=slew_limit, dt=dt
)

print("\nSimulation results:")
print(f"  Max voltage: {max_v:.1f} V")
print(f"  Max slew:    {max_slew:.1f} V/s")


# ============================================================
# 10. CART 3 POSITION PLOT (MODEL VS LAB VS REFERENCE)
# ============================================================
fig = plt.figure()
fig.suptitle("Triple carts - Plot 1", fontsize=13)

plt.plot(t_sim_eff, x_hist[:, 2], label="Modelled Position", linewidth=2)
plt.plot(t_lab,     x3_lab,       label="Lab Position",     linewidth=2, alpha=0.8)
plt.plot(t_sim_eff, r_signal,     'k--', linewidth=1.5, label="Reference")

plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Cart 3 Position (m)")
plt.title("Cart 3 Position: Model vs Lab for gain set 1 (pole placement)")
plt.legend()
plt.show()


# ============================================================
# 9. VOLTAGE PLOT (COMMANDED VS ACTUAL)
# ============================================================
fig = plt.figure()
fig.suptitle("Triple carts - Plot 1", fontsize=13)

plt.plot(t_lab, commanded_voltage, label="Lab Commanded Voltage", linewidth=1.5, alpha=0.7)
plt.plot(t_lab, actual_voltage,    label="Lab Actual Voltage",    linewidth=2,   alpha=0.9)

plt.axhline(V_limit,  color='r', linestyle='--', linewidth=1)
plt.axhline(-V_limit, color='r', linestyle='--', linewidth=1)

plt.text(t_lab[0],  V_limit,  "limit", color='r', va='bottom')
plt.text(t_lab[0], -V_limit,  "limit", color='r', va='top')

plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Motor Voltage: Commanded vs Actual for gain set 1 (Pole Placement)")
plt.legend()
plt.show()
