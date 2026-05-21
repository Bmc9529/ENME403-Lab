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
DEFAULT_CSV_PATH = "Copy_of_bmc200.csv"
MAX_TIME = 5

GAIN_SETS = [
    {
        "label": "Set 1 - LQR Q=diag(1,1,500,1,1,1) R=1",
        "K": [7.82, 8.33, 6.26, 2.99, 0.98, 0.84],
        "N": 22.4,
        "csv_path": "Copy_of_bmc200.csv",
    },
    {
        "label": "Set 2 - Chat gains optimized",
        "K": [4.68, 6.9, 5.75, 2.17, 0.85, 0.75],
        "N": 17.3263,
        "csv_path": "Copy_of_bmc200_set2.csv",
    },
    {
        "label": "Set 3 - Poles all -16",
        "K": [976.26, -1870.81, 1052.81, 42.49, -23.25, 7.21],
        "N": 157.99,
        "csv_path": "Copy_of_bmc200_set3.csv",
    },
]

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


def load_cart_lab_data(csv_path, max_time):
    t_lab, lab_names, lab_signals = load_lab_data_controldesk(csv_path)
    c1p = get_signal(lab_names, lab_signals, "C1P")
    c2p = get_signal(lab_names, lab_signals, "C2P")
    c3p = get_signal(lab_names, lab_signals, "C3P")
    c1v = get_signal(lab_names, lab_signals, "C1V")
    c2v = get_signal(lab_names, lab_signals, "C2V")
    c3v = get_signal(lab_names, lab_signals, "C3V")
    commanded_voltage = get_signal(lab_names, lab_signals, "CMV")
    actual_voltage = get_signal(lab_names, lab_signals, "RMV")
    reference_command = get_signal(lab_names, lab_signals, "PC")

    if max_time is not None:
        lab_mask = t_lab <= max_time
        t_lab = t_lab[lab_mask]
        c1p = c1p[lab_mask]
        c2p = c2p[lab_mask]
        c3p = c3p[lab_mask]
        c1v = c1v[lab_mask]
        c2v = c2v[lab_mask]
        c3v = c3v[lab_mask]
        commanded_voltage = commanded_voltage[lab_mask]
        actual_voltage = actual_voltage[lab_mask]
        reference_command = reference_command[lab_mask]

    return {
        "t": t_lab,
        "c1p": c1p,
        "c2p": c2p,
        "c3p": c3p,
        "c1v": c1v,
        "c2v": c2v,
        "c3v": c3v,
        "commanded_voltage": commanded_voltage,
        "actual_voltage": actual_voltage,
        "reference": reference_command,
    }


def build_random_reference(t_vec):
    pulse_levels = np.array([-rMAX / 2, -rMIN / 2, rMIN / 2, rMAX / 2])
    r_vec = np.zeros_like(t_vec)
    rng = np.random.default_rng(RNG_SEED)

    active = t_vec >= STEP_START_TIME
    if np.any(active):
        period_index = np.floor((t_vec[active] - STEP_START_TIME) / T).astype(int)
        n_periods = period_index.max() + 1
        random_levels = rng.choice(pulse_levels, size=n_periods)
        r_vec[active] = random_levels[period_index]
    return r_vec


def simulate_gain_set(k_values, n_gain, t_vec, r_vec):
    k_mat = np.asarray(k_values, dtype=float).reshape(1, 6)
    a_cl = A - B @ k_mat
    sys_cl = control.ss(a_cl, B * n_gain, np.eye(6), D_all)
    t_cl, y_cl = control.forced_response(sys_cl, T=t_vec, U=r_vec)
    u = (-k_mat @ y_cl + n_gain * r_vec).flatten()
    return t_cl, y_cl, u


def plot_gain_set(label, t_cl, y_cl, u, r_vec, lab):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Triple cart - {label}")

    axes[0].plot(t_cl, y_cl[0], linewidth=2, label="Model x1")
    axes[0].plot(t_cl, y_cl[1], linewidth=2, label="Model x2")
    axes[0].plot(t_cl, y_cl[2], linewidth=2, label="Model x3")
    axes[0].plot(t_cl, r_vec, color="k", linestyle="--", linewidth=1.5, label="Reference")
    if lab is not None:
        axes[0].plot(lab["t"], lab["c1p"], linestyle="--", linewidth=1.5, alpha=0.8, label="Lab x1")
        axes[0].plot(lab["t"], lab["c2p"], linestyle="--", linewidth=1.5, alpha=0.8, label="Lab x2")
        axes[0].plot(lab["t"], lab["c3p"], linestyle="--", linewidth=1.5, alpha=0.8, label="Lab x3")
    axes[0].set_ylabel("Cart position (m)")
    axes[0].set_title("All cart positions")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(t_cl, u, color="tab:red", linewidth=2, label="Model voltage")
    if lab is not None:
        axes[1].plot(lab["t"], lab["commanded_voltage"], linewidth=1.5, alpha=0.7, label="Lab commanded")
        axes[1].plot(lab["t"], lab["actual_voltage"], linewidth=2, alpha=0.9, label="Lab actual")
    axes[1].axhline(12, color="r", linestyle="--", linewidth=1)
    axes[1].axhline(-12, color="r", linestyle="--", linewidth=1)
    axes[1].set_ylabel("Voltage (V)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Control voltage")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()


for gain_set in GAIN_SETS:
    lab_data = None
    if USE_CSV:
        csv_path = gain_set.get("csv_path") or DEFAULT_CSV_PATH
        lab_data = load_cart_lab_data(csv_path, MAX_TIME)
        t_model = make_uniform_time(lab_data["t"])
        r_step = np.interp(t_model, lab_data["t"], lab_data["reference"])
        t_vec = t_model
    else:
        t_vec = np.linspace(0, MAX_TIME, 1000)
        r_step = build_random_reference(t_vec)

    t_cl, y_cl, u = simulate_gain_set(gain_set["K"], gain_set["N"], t_vec, r_step)
    plot_gain_set(gain_set["label"], t_cl, y_cl, u, r_step, lab_data)

plt.show()


