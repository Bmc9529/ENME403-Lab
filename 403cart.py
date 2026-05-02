import numpy as np
import matplotlib.pyplot as plt
import control

np.set_printoptions(precision=2)


M1 = 1.618 #[kg] pendulum mass

# the mass of M2 and M3 will be one or the other, not in between these values.
M2MIN = M3MIN = 0.75 #[kg] minimum cart mass
M2MAX = M3MAX = 1.25 #[kg] maximum cart mass


SPRING_CONST = 175 #[N/m] spring stiffness
C1 = 0 #[N*s/m] cart damping
C2 = C3 = 3.68 #[N*s/m] pendulum damping
ALPHA = 12.45 # fiddle factor - experimentally derived
R_MOTOR = 1.4 #[ohms] motor resistance
r = 0.0184 #[m] motor radius
K_G = 3.71 #gear ratio
K_M = 0.00176 #v*s / rad motor torque constant


# desired position is one of these reference positions
rMIN = 0.25 #[m] minimum reference position
rMAX = 0.5 #[m] maximum reference position

# Reference pulse settings
STEP_START_TIME = 0.5  # [s] keep reference at 0 until this time
T = 2                # [s] random pulse period
RNG_SEED = 403         # set seed for repeatable random pulses
SETTLE_BAND = 0.01     # [m] must settle within +/-10 mm
SETTLE_HORIZON = 12.0  # [s] search window for settling-time sweep
SETTLE_DT = 0.005      # [s] time resolution for settling-time sweep

DESIGN_M2 = M2MIN
DESIGN_M3 = M3MIN


def build_state_space(m2, m3):
    m_inv = np.linalg.inv(np.array([[M1, 0, 0],
                                     [0, m2, 0],
                                     [0, 0, m3]]))

    a_tl = np.zeros((3, 3))
    a_tr = np.eye(3)
    a_bl = np.array([[-SPRING_CONST / M1, SPRING_CONST / M1, 0],
                     [SPRING_CONST / m2, -2 * SPRING_CONST / m2, SPRING_CONST / m2],
                     [0, SPRING_CONST / m3, -SPRING_CONST / m3]
                     ])

    a_br = np.array([[-(C1 + K_M * K_M * K_G * K_G / (R_MOTOR * r * r)) / M1, 0, 0],
                     [0, -C2 / m2, 0],
                     [0, 0, -C3 / m3]]) @ m_inv

    a = np.block([[a_tl, a_tr], [a_bl, a_br]])
    b = np.array([[0], [0], [0], [ALPHA * K_M * K_G / (R_MOTOR * r * M1)], [0], [0]])

    return a, b

A, B = build_state_space(DESIGN_M2, DESIGN_M3)


C_N = np.array([[0, 0, 1, 0, 0, 0]])

U_MAX = 12.0           # [V]
DU_MAX = 30.0          # [V/s]
R_LQR_FIXED = np.array([[1.0]])

integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def compute_nbar(a, b, k):
    return (-np.linalg.inv(C_N @ np.linalg.inv(a - b @ k) @ b)).item()


def settling_time_x3_for_transition(sys_cl, a_cl, b, n_gain, r_from, r_to, t_eval, band):
    x_ss_from = -np.linalg.solve(a_cl, b * n_gain * r_from).flatten()
    u_const = np.full_like(t_eval, r_to)
    t_resp, y_resp = control.forced_response(sys_cl, T=t_eval, U=u_const, X0=x_ss_from)

    err = np.abs(y_resp[2] - r_to)
    for i in range(len(t_resp)):
        if np.all(err[i:] <= band):
            return float(t_resp[i])
    return np.inf


def robust_min_period(K_gain, N_gain):
    mass_cases = [
        (M2MIN, M3MIN),
        (M2MIN, M3MAX),
        (M2MAX, M3MIN),
        (M2MAX, M3MAX),
    ]
    step_levels = np.array([-rMAX / 2, -rMIN / 2, rMIN / 2, rMAX / 2])
    t_eval = np.arange(0.0, SETTLE_HORIZON + SETTLE_DT, SETTLE_DT)

    worst_time = -np.inf
    worst_info = None

    for m2, m3 in mass_cases:
        a_case, b_case = build_state_space(m2, m3)
        a_cl_case = a_case - b_case @ K_gain

        # Skip unstable cases for this fixed controller.
        if np.max(np.real(np.linalg.eigvals(a_cl_case))) >= 0:
            return np.inf, {
                "m2": m2,
                "m3": m3,
                "r_from": None,
                "r_to": None,
                "unstable": True,
            }

        sys_case = control.ss(a_cl_case, b_case * N_gain, np.eye(6), np.zeros((6, 1)))

        for r_from in step_levels:
            for r_to in step_levels:
                if np.isclose(r_from, r_to):
                    continue

                t_settle = settling_time_x3_for_transition(
                    sys_case, a_cl_case, b_case, N_gain, r_from, r_to, t_eval, SETTLE_BAND
                )

                if t_settle > worst_time:
                    worst_time = t_settle
                    worst_info = {
                        "m2": m2,
                        "m3": m3,
                        "r_from": r_from,
                        "r_to": r_to,
                        "unstable": False,
                    }

    return worst_time, worst_info


def evaluate_candidate(q_diag, t, r_step, mass_cases, slew_valid_mask):
    q = np.diag(q_diag)
    r_lqr = R_LQR_FIXED

    try:
        k_gain, p_mat, poles = control.lqr(A, B, q, r_lqr)
        n_gain = compute_nbar(A, B, k_gain)
    except Exception:
        return None

    total_cost = 0.0
    max_u = 0.0
    max_du = 0.0

    for m2_case, m3_case in mass_cases:
        a_case, b_case = build_state_space(m2_case, m3_case)
        a_cl_case = a_case - b_case @ k_gain

        if np.max(np.real(np.linalg.eigvals(a_cl_case))) >= 0:
            return None

        sys_case = control.ss(a_cl_case, b_case * n_gain, np.eye(6), np.zeros((6, 1)))
        t_resp, y_resp = control.forced_response(sys_case, T=t, U=r_step)

        u = (-k_gain @ y_resp + n_gain * r_step).flatten()
        du = np.gradient(u, t_resp)

        case_max_u = np.max(np.abs(u))
        if np.any(slew_valid_mask):
            case_max_du = np.max(np.abs(du[slew_valid_mask]))
        else:
            case_max_du = np.max(np.abs(du))
        max_u = max(max_u, case_max_u)
        max_du = max(max_du, case_max_du)

        e3 = y_resp[2] - r_step
        # Primary objective: minimize x3 tracking error only.
        total_cost += integrate(e3 ** 2, t_resp)

    u_violation = max(0.0, max_u - U_MAX)
    du_violation = max(0.0, max_du - DU_MAX)
    feasible = (u_violation <= 0.0) and (du_violation <= 0.0)
    violation_score = (u_violation / U_MAX) + (du_violation / DU_MAX)

    return {
        'Q': q,
        'R': r_lqr,
        'K': k_gain,
        'P': p_mat,
        'poles': poles,
        'N': n_gain,
        'cost': total_cost,
        'max_u': max_u,
        'max_du': max_du,
        'u_violation': u_violation,
        'du_violation': du_violation,
        'violation_score': violation_score,
        'feasible': feasible,
    }

# Simulate with a random pulse reference for optimization and plotting.
t = np.linspace(0, 10, 1000)

# Random pulse reference: 0 until STEP_START_TIME, then new random level every T.
# 250 mm and 500 mm commanded pulses correspond to +/-125 mm and +/-250 mm about zero.
pulse_levels = np.array([-rMAX / 2, -rMIN / 2, rMIN / 2, rMAX / 2])
r_step = np.zeros_like(t)
rng = np.random.default_rng(RNG_SEED)

active = t >= STEP_START_TIME
if np.any(active):
    period_index = np.floor((t[active] - STEP_START_TIME) / T).astype(int)
    n_periods = period_index.max() + 1
    random_levels = rng.choice(pulse_levels, size=n_periods)
    r_step[active] = random_levels[period_index]

mass_cases = [
    (M2MIN, M3MIN),
    (M2MAX, M3MIN),
    (M2MIN, M3MAX),
    (M2MAX, M3MAX),
]

q1_vals = [0.1, 0.3, 1.0, 3.0]
q2_vals = [0.1, 0.3, 1.0, 3.0]
q3_vals = [300.0, 1000.0, 3000.0, 8000.0, 15000.0]
q4_vals = [0.01, 0.05, 0.2, 0.8]
q5_vals = [0.01, 0.05, 0.2, 0.8]
q6_vals = [0.01, 0.05, 0.2, 0.8]

best_feasible = None
best_relaxed = None
tested = 0
feasible = 0

# Exclude a tiny window around reference jumps from slew evaluation,
# so du/dt is not dominated by ideal command discontinuities.
slew_valid_mask = np.ones_like(t, dtype=bool)
step_jump_idx = np.where(np.diff(r_step) != 0)[0] + 1
for idx in step_jump_idx:
    lo = max(0, idx - 1)
    hi = min(len(slew_valid_mask), idx + 2)
    slew_valid_mask[lo:hi] = False

for q1 in q1_vals:
    for q2 in q2_vals:
        for q3 in q3_vals:
            for q4 in q4_vals:
                for q5 in q5_vals:
                    for q6 in q6_vals:
                        tested += 1
                        candidate = evaluate_candidate(
                            [q1, q2, q3, q4, q5, q6],
                            t,
                            r_step,
                            mass_cases,
                            slew_valid_mask,
                        )
                        if candidate is None:
                            continue

                        if best_relaxed is None:
                            best_relaxed = candidate
                        else:
                            if candidate['violation_score'] < best_relaxed['violation_score']:
                                best_relaxed = candidate
                            elif (
                                np.isclose(candidate['violation_score'], best_relaxed['violation_score'])
                                and candidate['cost'] < best_relaxed['cost']
                            ):
                                best_relaxed = candidate

                        if candidate['feasible']:
                            feasible += 1
                            if best_feasible is None or candidate['cost'] < best_feasible['cost']:
                                best_feasible = candidate

best = best_feasible if best_feasible is not None else best_relaxed

if best is None:
    raise RuntimeError('No stabilizing controller candidates found in the search grid.')

K = best['K']
N = best['N']
P = best['P']
poles = best['poles']
Q = best['Q']
R_lqr = best['R']

print()
print(f'Tested candidates: {tested}')
print(f'Feasible candidates: {feasible}')
if not best['feasible']:
    print('Warning: No strictly feasible controller found; using least-violating candidate.')
    print(f"Constraint exceedance: |u|-U_MAX = {best['u_violation']:.3f} V, |du/dt|-DU_MAX = {best['du_violation']:.3f} V/s")
print('Best Q =')
print(Q)
print('Best R =')
print(R_lqr)
print('Best K =')
print(K)
print('Riccati P =')
print(P)
print('Closed-loop poles =')
print(poles)
print(f'N = {N:.4f}')
print(f'Max |u| across cases = {best["max_u"]:.3f} V')
print(f'Max |du/dt| across cases = {best["max_du"]:.3f} V/s')

t_min_robust, worst_case = robust_min_period(K, N)
print()
if np.isinf(t_min_robust):
    if worst_case and worst_case.get('unstable', False):
        print('Settling-time result: unstable for at least one mass corner case.')
    else:
        print('Settling-time result: did not settle within the search horizon.')
else:
    print(f'Robust settling time (x3 within +/-{SETTLE_BAND*1000:.0f} mm): {t_min_robust:.3f} s')
    print(
        'Worst-case transition: '
        f"M2={worst_case['m2']:.2f} kg, M3={worst_case['m3']:.2f} kg, "
        f"{worst_case['r_from']:.3f} -> {worst_case['r_to']:.3f} m"
    )

fig, axs = plt.subplots(3, 4, figsize=(20, 10), sharex=True)

for col, (m2_case, m3_case) in enumerate(mass_cases):
    a_case, b_case = build_state_space(m2_case, m3_case)
    a_cl_case = a_case - b_case @ K
    sys_case = control.ss(a_cl_case, b_case * N, np.eye(6), np.zeros((6, 1)))
    t_case, y_case = control.forced_response(sys_case, T=t, U=r_step)
    u_case = (-K @ y_case + N * r_step).flatten()

    axs[0, col].plot(t_case, y_case[0], linewidth=1.8, label='x1')
    axs[0, col].plot(t_case, y_case[1], linewidth=1.8, label='x2')
    axs[0, col].plot(t_case, y_case[2], linewidth=1.8, label='x3')
    axs[0, col].plot(t_case, r_step, color='k', linestyle='--', linewidth=1.2, label='ref')
    axs[0, col].set_title(f'M2={m2_case:.2f} kg, M3={m3_case:.2f} kg')
    axs[0, col].grid(True, alpha=0.3)
    if col == 0:
        axs[0, col].set_ylabel('Position [m]')
        axs[0, col].legend(loc='lower left', fontsize=8)

    axs[1, col].plot(t_case, y_case[3], linewidth=1.8, label='x1_dot')
    axs[1, col].plot(t_case, y_case[4], linewidth=1.8, label='x2_dot')
    axs[1, col].plot(t_case, y_case[5], linewidth=1.8, label='x3_dot')
    axs[1, col].grid(True, alpha=0.3)
    if col == 0:
        axs[1, col].set_ylabel('Velocity [m/s]')
        axs[1, col].legend(loc='lower left', fontsize=8)

    axs[2, col].plot(t_case, u_case, color='tab:red', linewidth=1.8, label='u(t)')
    axs[2, col].axhline(U_MAX, color='tab:gray', linestyle='--', linewidth=1.0)
    axs[2, col].axhline(-U_MAX, color='tab:gray', linestyle='--', linewidth=1.0)
    axs[2, col].grid(True, alpha=0.3)
    axs[2, col].set_xlabel('Time [s]')
    if col == 0:
        axs[2, col].set_ylabel('Cmd voltage [V]')
        axs[2, col].legend(loc='lower left', fontsize=8)

fig.suptitle('Optimized Closed-loop LQR Response Across Mass Corner Cases')
plt.tight_layout()
plt.show()

