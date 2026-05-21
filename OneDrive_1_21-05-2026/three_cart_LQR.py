import numpy as np
from scipy import linalg
import matplotlib.pyplot as plt

# ============================================================
#  PARAMETERS
# ============================================================
m1 = 1.608; m2 = 0.75; m3 = 0.75
k  = 175.0
c2 = 3.68;  c3 = 3.68
alpha  = 12.45
km     = 0.00176
kg_rat = 3.71
R      = 1.4
r      = 0.0184

# ============================================================
#  DERIVED MOTOR TERMS
# ============================================================
ce   = (km**2 * kg_rat**2) / (R * r**2)
beta = alpha * (km * kg_rat) / (R * r)

# ============================================================
#  A AND B MATRICES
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
C_track = np.array([[0, 0, 1, 0, 0, 0]])   # observe Cart 3 position only

# ============================================================
#  CONTROLLABILITY CHECK
# ============================================================
def controllability_matrix(A, B):
    n = A.shape[0]
    cols = [B]
    for i in range(1, n):
        cols.append(A @ cols[-1])
    return np.hstack(cols)

Co = controllability_matrix(A, B1)
print(f'Controllability rank: {np.linalg.matrix_rank(Co)} (need 6)')

# ============================================================
#  LQR FUNCTION
#  Solves via continuous-time algebraic Riccati equation
# ============================================================
def lqr(A, B, Q, R):
    """Returns gain matrix K such that u = -Kx minimises J = integral(xQx + uRu)."""
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = linalg.inv(R) @ B.T @ P
    return K

def tracking_gain(A, B1, K, C_track):
    """N = -1 / (C_track * inv(A - B1*K) * B1)"""
    A_cl = A - B1 @ K
    val  = C_track @ linalg.inv(A_cl) @ B1
    return float(-1.0 / val)

# ============================================================
#  SIMULATION WITH SLEW AND VOLTAGE LIMITS
# ============================================================
def simulate(A, B1, K, N, r_signal, t_sat,
             V_limit=12.0, slew_limit=30.0, dt=0.005):
    n      = A.shape[0]
    x      = np.zeros((n, 1))
    u_prev = 0.0
    x_hist = np.zeros((len(t_sat), n))
    u_hist = np.zeros(len(t_sat))

    for i in range(len(t_sat)):
        u_desired  = float(-K @ x) + N * r_signal[i]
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
#  SIMULATION SETTINGS
# ============================================================
V_limit    = 12.0
slew_limit = 30.0
dt         = 0.005
T_pulse    = 2.5
r_amp      = 0.25
t_sat      = np.arange(0, 15 + dt, dt)

# Square wave reference
r_signal = np.zeros(len(t_sat))
for i, t in enumerate(t_sat):
    if (t % (T_pulse * 2)) < T_pulse:
        r_signal[i] = r_amp

# ============================================================
#  THREE LQR DESIGNS
# ============================================================
print('\n--- Computing LQR designs ---')

# Set 1: Conservative
Q1 = np.diag([1, 1, 100, 0.1, 0.1, 2])
R1 = np.array([[0.5]])
K1 = lqr(A, B1, Q1, R1)
N1 = tracking_gain(A, B1, K1, C_track)

# Set 2: Moderate
Q2 = np.diag([1, 1, 300, 0.1, 0.1, 5])
R2 = np.array([[0.25]])
K2 = lqr(A, B1, Q2, R2)
N2 = tracking_gain(A, B1, K2, C_track)

# Set 3: Aggressive
Q3 = np.diag([1, 1, 600, 0.1, 0.1, 10])
R3 = np.array([[0.15]])
K3 = lqr(A, B1, Q3, R3)
N3 = tracking_gain(A, B1, K3, C_track)

lqr_sets = [
    (K1, N1, 'LQR Set 1 - Conservative', 'g'),
    (K2, N2, 'LQR Set 2 - Moderate',     'b'),
    (K3, N3, 'LQR Set 3 - Aggressive',   'r')
]

# ============================================================
#  PRINT POLES AND GAINS
# ============================================================
set_names = ['1-Con', '2-Mod', '3-Agg']
for idx, (K, N, label, _) in enumerate(lqr_sets):
    poles = linalg.eigvals(A - B1 @ K)
    print(f'\n=== {label} ===')
    print(f'Poles: {np.sort(poles)}')
    print(f'K = {K.flatten()}')
    print(f'N = {N:.4f}')

# ============================================================
#  SIMULATE ALL THREE SETS
# ============================================================
results = []
print('\n--- Simulation results ---')
for K, N, label, col in lqr_sets:
    x_hist, u_hist, max_v, max_slew = simulate(
        A, B1, K, N, r_signal, t_sat)
    results.append((x_hist, u_hist))
    print(f'\n{label}')
    print(f'  Max voltage: {max_v:.1f} V  (limit 12 V)')
    print(f'  Max slew:    {max_slew:.1f} V/s  (limit 30 V/s)')

# ============================================================
#  SUMMARY TABLE
# ============================================================
print('\n========= LQR — GAINS TO BRING TO LAB =========')
print(f"{'Set':<8}{'K1':>10}{'K2':>10}{'K3':>10}"
      f"{'K4':>10}{'K5':>10}{'K6':>10}{'N':>10}{'T(s)':>6}")
for idx, (K, N, label, _) in enumerate(lqr_sets):
    kv = K.flatten()
    print(f"{set_names[idx]:<8}"
          f"{kv[0]:>10.4f}{kv[1]:>10.4f}{kv[2]:>10.4f}"
          f"{kv[3]:>10.4f}{kv[4]:>10.4f}{kv[5]:>10.4f}"
          f"{N:>10.4f}{T_pulse:>6.1f}")

# ============================================================
#  PLOTTING HELPER FUNCTIONS
# ============================================================
def plot_comparison(results, sets_info, t_sat, r_signal):
    """Overlay comparison — Cart 3 position and voltage for all sets."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    fig.suptitle('LQR — Cart 3 response and voltage, all sets', fontsize=13)

    axes[0].plot(t_sat, r_signal * 1000, 'k--',
                 linewidth=1, label='Command')
    for (x_hist, u_hist), (K, N, label, col) in zip(results, sets_info):
        axes[0].plot(t_sat, x_hist[:, 2] * 1000,
                     color=col, linewidth=1.5, label=label)
    axes[0].set_ylabel('Cart 3 position (mm)')
    axes[0].set_title('Cart 3 response — all three LQR sets')
    axes[0].legend(loc='upper right', fontsize=9)
    axes[0].grid(True)

    axes[1].axhline( 12, color='r', linestyle='--', label='+12V limit')
    axes[1].axhline(-12, color='r', linestyle='--', label='-12V limit')
    for (x_hist, u_hist), (K, N, label, col) in zip(results, sets_info):
        axes[1].plot(t_sat, u_hist,
                     color=col, linewidth=1.5, label=label)
    axes[1].set_ylabel('Voltage (V)')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_title('Control voltage — all sets')
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].grid(True)

    plt.tight_layout()


def plot_individual(x_hist, u_hist, t_sat, r_signal, label):
    """Detailed three-subplot plot for one set."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    fig.suptitle(label, fontsize=13)

    # Cart 3 only
    axes[0].plot(t_sat, x_hist[:, 2] * 1000, 'b',
                 linewidth=1.5, label='Cart 3')
    axes[0].plot(t_sat, r_signal * 1000, 'k--',
                 linewidth=1, label='Command')
    axes[0].set_ylabel('Cart 3 (mm)')
    axes[0].set_title(f'{label} — Cart 3')
    axes[0].legend(fontsize=9)
    axes[0].grid(True)

    # All carts
    axes[1].plot(t_sat, x_hist[:, 0] * 1000, 'r',
                 linewidth=1.5, label='Cart 1')
    axes[1].plot(t_sat, x_hist[:, 1] * 1000, 'g',
                 linewidth=1.5, label='Cart 2')
    axes[1].plot(t_sat, x_hist[:, 2] * 1000, 'b',
                 linewidth=1.5, label='Cart 3')
    axes[1].plot(t_sat, r_signal * 1000, 'k--',
                 linewidth=1, label='Command')
    axes[1].set_ylabel('Position (mm)')
    axes[1].set_title('All carts')
    axes[1].legend(fontsize=9)
    axes[1].grid(True)

    # Voltage
    max_v    = np.max(np.abs(u_hist))
    max_slew = np.max(np.abs(np.diff(u_hist) / dt))
    axes[2].plot(t_sat, u_hist, 'k', linewidth=1.5)
    axes[2].axhline( 12, color='r', linestyle='--', label='+12V limit')
    axes[2].axhline(-12, color='r', linestyle='--', label='-12V limit')
    axes[2].set_ylabel('Voltage (V)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_title(f'Voltage — Max = {max_v:.1f} V,  '
                      f'Slew = {max_slew:.1f} V/s')
    axes[2].legend(fontsize=9)
    axes[2].grid(True)

    plt.tight_layout()


# ============================================================
#  GENERATE ALL FIGURES
# ============================================================

# Figure 1: overlay comparison
plot_comparison(results, lqr_sets, t_sat, r_signal)

# Figures 2-4: individual detailed plots
for (x_hist, u_hist), (K, N, label, col) in zip(results, lqr_sets):
    plot_individual(x_hist, u_hist, t_sat, r_signal, label)

plt.show()
