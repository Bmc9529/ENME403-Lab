import numpy as np
from scipy import linalg
from scipy.signal import place_poles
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
#  TRACKING GAIN FUNCTION
# ============================================================
def tracking_gain(A, B1, K, C_track):
    """N = -1 / (C_track * inv(A - B1*K) * B1)"""
    A_cl = A - B1 @ K
    val  = C_track @ linalg.inv(A_cl) @ B1
    return float(-1.0 / val)

# ============================================================
#  POLE PLACEMENT FUNCTION
# ============================================================
def pp_gain(A, B1, poles, C_track):
    """Compute K and N for given pole locations using place_poles."""
    result = place_poles(A, B1, poles)
    K      = result.gain_matrix
    N      = tracking_gain(A, B1, K, C_track)
    return K, N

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
#  THREE POLE PLACEMENT DESIGNS
#  Strategy: use complex poles near natural frequencies (~25j, ~13j)
#  and increase the real part magnitude to add damping.
#  This works WITH the spring dynamics rather than against them.
# ============================================================
print('\n--- Computing pole placement designs ---')

# Set A: Conservative — real part -2, gentle damping
p_A = np.array([-2+25j, -2-25j, -2+13j, -2-13j, -3+0j, -4+0j])
K_A, N_A = pp_gain(A, B1, p_A, C_track)
print(f'\n=== POLE PLACEMENT SET A: Conservative ===')
print(f'Desired poles: {p_A}')
print(f'Actual poles:  {np.sort(linalg.eigvals(A - B1 @ K_A))}')
print(f'K = {K_A.flatten()}')
print(f'N = {N_A:.4f}')

# Set B: Moderate — real part -4, moderate damping
p_B = np.array([-4+25j, -4-25j, -4+13j, -4-13j, -5+0j, -7+0j])
K_B, N_B = pp_gain(A, B1, p_B, C_track)
print(f'\n=== POLE PLACEMENT SET B: Moderate ===')
print(f'Desired poles: {p_B}')
print(f'Actual poles:  {np.sort(linalg.eigvals(A - B1 @ K_B))}')
print(f'K = {K_B.flatten()}')
print(f'N = {N_B:.4f}')

# Set C: Aggressive — real part -6, strong damping
p_C = np.array([-6+25j, -6-25j, -6+13j, -6-13j, -8+0j, -10+0j])
K_C, N_C = pp_gain(A, B1, p_C, C_track)
print(f'\n=== POLE PLACEMENT SET C: Aggressive ===')
print(f'Desired poles: {p_C}')
print(f'Actual poles:  {np.sort(linalg.eigvals(A - B1 @ K_C))}')
print(f'K = {K_C.flatten()}')
print(f'N = {N_C:.4f}')

pp_sets = [
    (K_A, N_A, 'PP Set A - Conservative', 'g'),
    (K_B, N_B, 'PP Set B - Moderate',     'b'),
    (K_C, N_C, 'PP Set C - Aggressive',   'r')
]

# ============================================================
#  SIMULATE ALL THREE SETS
# ============================================================
results = []
print('\n--- Simulation results ---')
for K, N, label, col in pp_sets:
    x_hist, u_hist, max_v, max_slew = simulate(
        A, B1, K, N, r_signal, t_sat)
    results.append((x_hist, u_hist))
    print(f'\n{label}')
    print(f'  Max voltage: {max_v:.1f} V  (limit 12 V)')
    print(f'  Max slew:    {max_slew:.1f} V/s  (limit 30 V/s)')

# ============================================================
#  SUMMARY TABLE
# ============================================================
print('\n========= POLE PLACEMENT — GAINS TO BRING TO LAB =========')
print(f"{'Set':<8}{'K1':>10}{'K2':>10}{'K3':>10}"
      f"{'K4':>10}{'K5':>10}{'K6':>10}{'N':>10}{'T(s)':>6}")
set_names = ['A', 'B', 'C']
for idx, (K, N, label, _) in enumerate(pp_sets):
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
    fig.suptitle('Pole Placement — Cart 3 response and voltage, all sets',
                 fontsize=13)

    axes[0].plot(t_sat, r_signal * 1000, 'k--',
                 linewidth=1, label='Command')
    for (x_hist, u_hist), (K, N, label, col) in zip(results, sets_info):
        axes[0].plot(t_sat, x_hist[:, 2] * 1000,
                     color=col, linewidth=1.5, label=label)
    axes[0].set_ylabel('Cart 3 position (mm)')
    axes[0].set_title('Cart 3 response — all three pole placement sets')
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


def plot_individual(x_hist, u_hist, t_sat, r_signal, label, dt):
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
plot_comparison(results, pp_sets, t_sat, r_signal)

# Figures 2-4: individual detailed plots
for (x_hist, u_hist), (K, N, label, col) in zip(results, pp_sets):
    plot_individual(x_hist, u_hist, t_sat, r_signal, label, dt)

plt.show()
