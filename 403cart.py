import numpy as np
import matplotlib.pyplot as plt
import control
import pandas as pd

np.set_printoptions(precision=2)


def load_lab_data_controldesk(filepath):
    df = pd.read_csv(filepath, header=None, low_memory=False)

    name_row = None
    if (df.iloc[:, 0] == "path").any():
        name_row = df.index[df.iloc[:, 0] == "path"][0]
    elif (df.iloc[:, 0] == "trace_names").any():
        name_row = df.index[df.iloc[:, 0] == "trace_names"][0]
    else:
        raise ValueError("No trace names row found in CSV.")

    raw_names = df.iloc[name_row, 1:].astype(str).tolist()

    data_start = df.index[df.iloc[:, 0] == "trace_values"][0]
    data = df.iloc[data_start:, 1:].to_numpy(dtype=float)

    t_raw = data[:, 0]
    signals = data[:, 1:]
    names = raw_names[1:]

    valid = ~np.isnan(t_raw)
    return t_raw[valid], names, signals[valid]


def find_signal(names, signals, key):
    key_upper = key.upper()
    for idx, name in enumerate(names):
        name_norm = str(name).replace('"', '').replace("'", "")
        name_upper = name_norm.upper()
        if key_upper in name_upper:
            if "_GAIN" in name_upper and "_GAIN" not in key_upper:
                continue
            return signals[:, idx]
    raise ValueError(f"Signal '{key}' not found in CSV.")


def get_signal(names, signals, keys):
    if isinstance(keys, str):
        keys = [keys]
    for key in keys:
        try:
            return find_signal(names, signals, key)
        except ValueError:
            continue
    raise ValueError(f"None of the signals {keys} found in CSV.")


def make_uniform_time(t_raw):
    dt = np.median(np.diff(t_raw))
    if dt <= 0:
        raise ValueError("Non-increasing time values in CSV.")
    return np.arange(t_raw[0], t_raw[-1] + 0.5 * dt, dt)


M1 = 1.618 #[kg] pendulum mass

# the mass of M2 and M3 will be one or the other, not in between these values.
M2MIN = M3MIN = 0.75 #[kg] minimum cart mass
M2MAX = M3MAX = 1.25 #[kg] maximum cart mass


SPRING_CONST = 175 #[N/m] spring stiffness
C1 = 0 #[N*s/m] cart damping
C2 = C3 = 3.68 #[N*s/m] pendulum damping
ALPHA = 12.45 # fiddle factor - experimentally derived
R = 1.4 #[ohms] motor resistance
r = 0.0184 #[m] motor radius
K_G = 3.71 #gear ratio
K_M = 0.00176 #v*s / rad motor torque constant


# desired position is one of these reference positions
rMIN = 0.25 #[m] minimum reference position
rMAX = 0.5 #[m] maximum reference position

# Reference pulse settings
STEP_START_TIME = 0.5  # [s] keep reference at 0 until this time
T = 1.5                # [s] random pulse period
RNG_SEED = 403         # set seed for repeatable random pulses

USE_CSV = True
CSV_PATH = "Copy_of_bmc200.csv"
MAX_TIME = 5

M_INV = np.linalg.inv(np.array([[M1, 0, 0],
                               [0, M2MIN, 0],
                               [0, 0, M3MIN]]))

A_tl = np.zeros((3,3))
A_tr = np.eye(3)
A_bl = np.array([[-SPRING_CONST/M1, SPRING_CONST/M1, 0], 
                 [SPRING_CONST/M2MIN, -2 * SPRING_CONST/M2MIN, SPRING_CONST/M2MIN],
                 [0, SPRING_CONST/M3MIN, -SPRING_CONST/M3MIN]
                 ])

A_br = np.array([[-(C1+K_M*K_M*K_G*K_G/(R*r*r))/M1, 0, 0], [0, -C2/M2MIN, 0], [0, 0, -C3/M3MIN]]) @ M_INV

A = np.block([[A_tl, A_tr], [A_bl, A_br]])

B = np.array([[0], [0], [0], [ALPHA*K_M*K_G/(R*r*M1)], [0], [0]])


C_N = np.array([[0, 0, 1, 0, 0, 0]])

R = np.eye(1)

Q = np.array([  
    [1,  0,  0,   0,  0,  0], #x1
    [0,  1,  0,   0,  0,  0], #x2
    [0,  0,  200, 0,  0,  0], #x3
    [0,  0,  0,   1,  0,  0], #x_dot1
    [0,  0,  0,   0,  1,  0], #x_dot2
    [0,  0,  0,   0,  0,  1]  #x_dot3
])

K, P, poles = control.lqr(A, B, Q, R)

print(K)

print()
print(P)
print()
print(poles)

N = (-np.linalg.inv(C_N @ np.linalg.inv(A - B @ K) @ B)).item()
print()
print(f"N = {N}")

# LQR closed-loop response (6 states)
A_cl = A - B @ K

D_all = np.zeros((6, 1))

sys_cl_all = control.ss(A_cl, B * N, np.eye(6), D_all)

t_lab = None
lab_names = None
lab_signals = None

c1p_lab = None
c2p_lab = None
c3p_lab = None
c1v_lab = None
c2v_lab = None
c3v_lab = None
commanded_voltage_lab = None
actual_voltage_lab = None
reference_command_lab = None

if USE_CSV:
    t_lab, lab_names, lab_signals = load_lab_data_controldesk(CSV_PATH)
    c1p_lab = get_signal(lab_names, lab_signals, "C1P")
    c2p_lab = get_signal(lab_names, lab_signals, "C2P")
    c3p_lab = get_signal(lab_names, lab_signals, "C3P")
    c1v_lab = get_signal(lab_names, lab_signals, "C1V")
    c2v_lab = get_signal(lab_names, lab_signals, "C2V")
    c3v_lab = get_signal(lab_names, lab_signals, "C3V")
    commanded_voltage_lab = get_signal(lab_names, lab_signals, "CMV")
    actual_voltage_lab = get_signal(lab_names, lab_signals, "RMV")
    reference_command_lab = get_signal(lab_names, lab_signals, "PC")

    lab_mask = t_lab <= MAX_TIME
    t_lab = t_lab[lab_mask]
    c1p_lab = c1p_lab[lab_mask]
    c2p_lab = c2p_lab[lab_mask]
    c3p_lab = c3p_lab[lab_mask]
    c1v_lab = c1v_lab[lab_mask]
    c2v_lab = c2v_lab[lab_mask]
    c3v_lab = c3v_lab[lab_mask]
    commanded_voltage_lab = commanded_voltage_lab[lab_mask]
    actual_voltage_lab = actual_voltage_lab[lab_mask]
    reference_command_lab = reference_command_lab[lab_mask]

    t_model = make_uniform_time(t_lab)
    r_step = np.interp(t_model, t_lab, reference_command_lab)
    t = t_model
else:
    t = np.linspace(0, MAX_TIME, 1000)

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

t_cl, y_cl = control.forced_response(sys_cl_all, T=t, U=r_step)
# Control effort: u(t) = -Kx(t) + N r(t)
u = (-K @ y_cl + N * r_step).flatten()

fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

# Positions x1, x2, x3
axs[0].plot(t_cl, y_cl[0], linewidth=2, label='x1 model')
axs[0].plot(t_cl, y_cl[1], linewidth=2, label='x2 model')
axs[0].plot(t_cl, y_cl[2], linewidth=2, label='x3 model')
axs[0].plot(t_cl, r_step, color='k', linestyle='--', linewidth=1.5, label='reference r(t)')
if USE_CSV:
    axs[0].plot(t_lab, c1p_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x1 lab')
    axs[0].plot(t_lab, c2p_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x2 lab')
    axs[0].plot(t_lab, c3p_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x3 lab')
axs[0].set_ylabel('Position [m]')
axs[0].set_title('Cart Positions vs Step Input')
axs[0].grid(True, alpha=0.3)
axs[0].legend()

# Velocities x1_dot, x2_dot, x3_dot
axs[1].plot(t_cl, y_cl[3], linewidth=2, label='x1_dot model')
axs[1].plot(t_cl, y_cl[4], linewidth=2, label='x2_dot model')
axs[1].plot(t_cl, y_cl[5], linewidth=2, label='x3_dot model')
if USE_CSV:
    axs[1].plot(t_lab, c1v_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x1_dot lab')
    axs[1].plot(t_lab, c2v_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x2_dot lab')
    axs[1].plot(t_lab, c3v_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x3_dot lab')
axs[1].set_ylabel('Velocity [m/s]')
axs[1].set_title('Cart Velocities vs Step Input')
axs[1].grid(True, alpha=0.3)
axs[1].legend()

# Control effort
axs[2].plot(t_cl, u, color='tab:red', linewidth=2, label='u(t)')
axs[2].set_ylabel('Control effort [V]')
axs[2].set_xlabel('Time [s]')
axs[2].set_title('Control Effort vs Time')
axs[2].grid(True, alpha=0.3)
# reference limits for control effort: ±30 V (dashed) and ±12 V (dotted)
axs[2].axhline(30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
axs[2].axhline(-30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
axs[2].axhline(12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)
axs[2].axhline(-12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)
axs[2].text(t_cl[0], 30, "±30 V limit", color='tab:purple', va='bottom')
axs[2].text(t_cl[0], 12, "±12 V limit", color='tab:olive', va='bottom')
axs[2].legend()

if USE_CSV:
    fig_v = plt.figure()
    plt.plot(t_cl, u, label="Model Voltage", linewidth=2)
    plt.plot(t_lab, commanded_voltage_lab, label="Lab Commanded Voltage", linewidth=1.5, alpha=0.7)
    plt.plot(t_lab, actual_voltage_lab, label="Lab Actual Voltage", linewidth=2, alpha=0.9)

    plt.axhline(12, color='r', linestyle='--', linewidth=1)
    plt.axhline(-12, color='r', linestyle='--', linewidth=1)

    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    plt.title("Motor Voltage: Model vs Lab")
    plt.legend()
    plt.show()

    du_model = np.gradient(u, t_cl)
    actual_slew = np.gradient(actual_voltage_lab, t_lab)

    fig_slew = plt.figure()
    plt.plot(t_cl, du_model, label="Model Slew", linewidth=2)
    plt.plot(t_lab, actual_slew, label="Lab Actual Slew", linewidth=2, alpha=0.8)

    plt.axhline(30, color='r', linestyle='--', linewidth=1)
    plt.axhline(-30, color='r', linestyle='--', linewidth=1)

    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Slew Rate (V/s)")
    plt.title("Voltage Slew Rate: Model vs Lab")
    plt.legend()
    plt.show()

fig.suptitle('Closed-loop LQR Response')
plt.tight_layout()
plt.show()

