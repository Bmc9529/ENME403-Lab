import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg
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
#    x = [x1, x2, x3, v1, v2, v3]^T
#    u = motor voltage
# ============================================================
A = np.array([
    [ 0,        0,         0,       1,          0,        0      ],
    [ 0,        0,         0,       0,          1,        0      ],
    [ 0,        0,         0,       0,          0,        1      ],
    [-k/m1,     k/m1,      0,      -ce/m1,      0,        0      ],
    [ k/m2,    -2*k/m2,   k/m2,    0,          -c2/m2,   0      ],
    [ 0,        k/m3,     -k/m3,   0,           0,       -c3/m3 ]
])

B1      = np.array([[0], [0], [0], [beta/m1], [0], [0]])
C_track = np.array([[0, 0, 1, 0, 0, 0]])   # track Cart 3 position
C_out   = np.array([[0, 0, 1, 0, 0, 0]])   # output = Cart 3 position
D_out   = np.array([[0]])

# ============================================================
# 5. LQR + TRACKING GAIN
# ============================================================
def lqr(A, B, Q, R):
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K

def tracking_gain(A, B1, K, C_track):
    A_cl = A - B1 @ K
    val  = C_track @ linalg.inv(A_cl) @ B1
    return -1.0 / val.item()

# Three LQR sets
Q1 = np.diag([1, 1, 100, 0.1, 0.1, 2])
R1 = np.array([[0.5]])
K1 = lqr(A, B1, Q1, R1)
N1 = tracking_gain(A, B1, K1, C_track)

Q2 = np.diag([1, 1, 300, 0.1, 0.1, 5])
R2 = np.array([[0.25]])
K2 = lqr(A, B1, Q2, R2)
N2 = tracking_gain(A, B1, K2, C_track)

Q3 = np.diag([1, 1, 600, 0.1, 0.1, 10])
R3 = np.array([[0.15]])
K3 = lqr(A, B1, Q3, R3)
N3 = tracking_gain(A, B1, K3, C_track)

lqr_sets = [
    (K1, N1, 'LQR Set 1 - Conservative', 'g'),
    (K2, N2, 'LQR Set 2 - Moderate',     'b'),
    (K3, N3, 'LQR Set 3 - Aggressive',   'r')
]

# Choose active set here:
K_active, N_active, active_label, active_color = lqr_sets[2]  # Set 3, Aggressive!

# Nicely formatted gains
K_fmt = ", ".join(f"{val:.2f}" for val in K_active.flatten())
print(f"\nActive: {active_label}")
print(f"K_active = [{K_fmt}]")
print(f"N_active = {N_active:.4f}")

# ============================================================
# 6. SIMULATION WITH SLEW AND VOLTAGE LIMITS
# ============================================================
def simulate(A, B1, K, N, r_signal, t_vec,
             V_limit=12.0, slew_limit=30.0, dt=0.001):
    n      = A.shape[0]
    x      = np.zeros((n, 1))
    u_prev = 0.0
    x_hist = np.zeros((len(t_vec), n))
    u_hist = np.zeros(len(t_vec))

    for i in range(len(t_vec)):
        u_desired = (-K @ x).item() + N * r_signal[i]
        max_change = slew_limit * dt
        u_slewed   = u_prev + np.clip(u_desired - u_prev,
                                      -max_change, max_change)
        u          = np.clip(u_slewed, -V_limit, V_limit)

        x_hist[i] = x.flatten()
        u_hist[i] = u
        u_prev    = u

        xdot = A @ x + B1 * u
        x    = x + xdot * dt

    max_v    = np.max(np.abs(u_hist))
    max_slew = np.max(np.abs(np.diff(u_hist) / dt))
    return x_hist, u_hist, max_v, max_slew

# ============================================================
# 7. SIMULATION SETTINGS + REFERENCE FROM LAB CSV (30 seconds)
# ============================================================
V_limit    = 12.0
slew_limit = 30.0
dt         = 0.001
t_sim      = np.arange(0, 30 + dt, dt)

# ============================================================
# 8. LOAD LAB DATA (NO TIME SHIFT, COMMAND FROM COLUMN P)
# ============================================================
csv_path = "Copy_of_bmc200_set2.csv"

t_lab, x1_lab, x2_lab, x3_lab, commanded_voltage, commanded_slew, \
cart3_offset, reference_command, actual_voltage = \
    load_lab_data_triple(csv_path, t_sim)

# Align lab Cart 3 position with model (zero offset)
x3_lab = x3_lab - cart3_offset

# Effective simulation timebase (loader returns t_model[:-1])
t_sim_eff = t_sim[:-1]

# Model reference = lab command (Column P)
r_signal = reference_command

# ============================================================
# 9. SIMULATE ACTIVE LQR SET USING LAB REFERENCE
# ============================================================
x_hist, u_hist, max_v, max_slew = simulate(
    A, B1, K_active, N_active, r_signal, t_sim_eff,
    V_limit=V_limit, slew_limit=slew_limit, dt=dt
)

print(f"\nSimulation ({active_label})")
print(f"  Max voltage: {max_v:.1f} V  (limit {V_limit} V)")
print(f"  Max slew:    {max_slew:.1f} V/s  (limit {slew_limit} V/s)")

# ============================================================
# 10. MODEL VS LAB PLOTS (WITH ACTUAL VS COMMANDED + ERROR PLOTS)
# ============================================================
# ------------------------------------------------------------
# Cart 3 position (model vs lab + command)
# ------------------------------------------------------------
'''
fig = plt.figure()
fig.suptitle("Triple carts - Plot 3", fontsize=13)

plt.plot(t_sim_eff, x_hist[:, 2], label="Modelled position", linewidth=2)
plt.plot(t_lab,     x3_lab,       label="Lab position",     linewidth=2, alpha=0.8)
plt.plot(t_sim_eff, r_signal, 'k--', linewidth=1.2, label="Reference")

plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Cart 3 Position (m)")
plt.title("Cart 3 Position: Model vs Lab for gain set 2 (LQR)")
plt.legend()
plt.show()


'''
# ------------------------------------------------------------
# Voltage comparison (Model vs commanded vs actual)
# ------------------------------------------------------------
fig = plt.figure()

plt.plot(t_lab,     commanded_voltage, label="Lab Commanded Voltage",  linewidth=1.5, alpha=0.7)
plt.plot(t_lab,     actual_voltage,    label="Lab Actual Voltage",     linewidth=2,   alpha=0.9)

# Voltage limits
plt.axhline(V_limit,  color='r', linestyle='--', linewidth=1)
plt.axhline(-V_limit, color='r', linestyle='--', linewidth=1)

plt.text(t_lab[0],  V_limit,  "limit", color='r', va='bottom')
plt.text(t_lab[0], -V_limit,  "limit", color='r', va='top')



plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Voltage (V)")
plt.title("Motor Voltage: Commanded vs Actual")
plt.legend()
plt.show()
"""

# ------------------------------------------------------------
# Slew rate comparison (Model vs actual)
# ------------------------------------------------------------
du_model     = np.diff(u_hist) / dt
actual_slew  = np.diff(actual_voltage) / dt

fig = plt.figure()
fig.suptitle("Last lot of stuff", fontsize=13)

plt.plot(t_sim_eff[:-1], du_model,    label="Model Slew",        linewidth=2)
plt.plot(t_lab[:-1],     actual_slew, label="Lab Actual Slew",   linewidth=2, alpha=0.8)

plt.axhline(slew_limit,  color='r', linestyle='--', linewidth=1)
plt.axhline(-slew_limit, color='r', linestyle='--', linewidth=1)

plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Slew Rate (V/s)")
plt.title("Voltage Slew Rate: Model vs Lab (Actual)")
plt.legend()
plt.show()

# Slew error (model vs actual)
fig = plt.figure()
plt.plot(t_sim_eff[:-1], du_model - actual_slew, label="Slew Error (Model - Actual)", linewidth=1.5)
plt.grid(True)
plt.xlabel("Time (s)")
plt.ylabel("Slew Error (V/s)")
plt.title("Slew Rate Error (Model vs Actual)")
plt.legend()
plt.show()
"""