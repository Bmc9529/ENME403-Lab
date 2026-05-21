import numpy as np
import matplotlib.pyplot as plt
import control
import pandas as pd

M_P = 0.215  # [kg] pendulum mass
M_C = 1.608  # [kg] cart mass
L = 0.314  # [m] effective pendulum half-length
I_0 = 7.06 * 10**-3  # [kg*m**2]
R = 0.16  # [ohms]
r = 0.0184  # [m]
K_G = 3.71
K_M = 0.0168  # [V*s / rad]
C = 0  # [N*s/m]
G = 9.81  # [m/s**2]

USE_CSV = True
DEFAULT_CSV_PATH = "Copy_of_aro186_lqr_1.csv"
MAX_TIME = 2.5

GAIN_SETS = [
    {
        "label": "LQR 1 - Lab gains",
        "K": [10.0, 30.16, 5.06, 5.49],
        "N": 10.0,
        "csv_path": "Copy_of_aro186_lqr_1.csv",
    },
    {
        "label": "LQR 2 - Gains set",
        "K": [29.46, 35.04, 10.34, 7.19],
        "N": 29.46,
        "csv_path": "Copy_of_aro186_lqr2.csv",
    },
    {
        "label": "LQR 3 - Gains set",
        "K": [6.89, 12.7, 0.72, 2.6],
        "N": 6.89,
        "csv_path": "Copy_of_aro186_lqr3.csv",
    },
]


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


A = np.array([
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, (-M_P**2 * L**2 * G) / ((M_C + M_P) * I_0 + M_C * M_P * L**2),
     ((I_0 + M_P * L**2) * (C * R * r**2 + K_M**2 * K_G**2)) /
     (((M_C + M_P) * I_0 + M_C * M_P * L**2) * R * r**2), 0],
    [0, ((M_C + M_P) * M_P * L * G) / ((M_C + M_P) * I_0 + M_C * M_P * L**2),
     -(M_P * L * (C * R * r**2 + K_M**2 * K_G**2)) /
     (((M_C + M_P) * I_0 + M_C * M_P * L**2) * R * r**2), 0]
])

B = np.array([
    [0],
    [0],
    [-(I_0 + M_P * L**2) * K_M * K_G /
     (((M_C + M_P) * I_0 + M_C * M_P * L**2) * R * r)],
    [M_P * L * K_M * K_G /
     (((M_C + M_P) * I_0 + M_C * M_P * L**2) * R * r)]
])

C_N = np.array([[1, 0, 0, 0]])

R_mat = np.eye(1)
Q = np.array([[200, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

K, P, poles = control.lqr(A, B, Q, R_mat)

print(K)
print()
print(P)
print()
print(poles)

N = (-np.linalg.inv(C_N @ np.linalg.inv(A - B @ K) @ B)).item()
print()
print(f"N = {N}")

D_all = np.zeros((4, 1))


def load_pendulum_lab_data(csv_path, max_time):
    t_lab, lab_names, lab_signals = load_lab_data_controldesk(csv_path)
    cart_pos = get_signal(lab_names, lab_signals, ["Cart_Position", "CP_Final"])
    cart_vel = get_signal(lab_names, lab_signals, ["Cart_Velocity", "CV_Final"])
    pend_pos = get_signal(lab_names, lab_signals, ["Pendulum_Position_Up", "PP_Final"])
    pend_vel = get_signal(lab_names, lab_signals, ["Pendulum_Velocity", "PV_Final"])
    motor_voltage = get_signal(lab_names, lab_signals, "Motor_Voltage")
    control_input = get_signal(lab_names, lab_signals, "Control_Input")

    if max_time is not None:
        lab_mask = t_lab <= max_time
        t_lab = t_lab[lab_mask]
        cart_pos = cart_pos[lab_mask]
        cart_vel = cart_vel[lab_mask]
        pend_pos = pend_pos[lab_mask]
        pend_vel = pend_vel[lab_mask]
        motor_voltage = motor_voltage[lab_mask]
        control_input = control_input[lab_mask]

    return {
        "t": t_lab,
        "cart_pos": cart_pos,
        "cart_vel": cart_vel,
        "pend_pos": pend_pos,
        "pend_vel": pend_vel,
        "motor_voltage": motor_voltage,
        "control_input": control_input,
    }


def simulate_gain_set(k_values, n_gain, t_vec, r_vec):
    k_mat = np.asarray(k_values, dtype=float).reshape(1, 4)
    a_cl = A - B @ k_mat
    sys_cl = control.ss(a_cl, B * n_gain, np.eye(4), D_all)
    t_cl, y_cl = control.forced_response(sys_cl, T=t_vec, U=r_vec)
    u = (-k_mat @ y_cl + n_gain * r_vec).flatten()
    return t_cl, y_cl, u


def plot_gain_set(label, t_cl, y_cl, u, r_vec, lab):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Inverted pendulum - {label}")

    axes[0].plot(t_cl, y_cl[0], linewidth=2, label="Model x")
    axes[0].plot(t_cl, r_vec, color="k", linestyle="--", linewidth=1.5, label="Reference")
    if lab is not None:
        axes[0].plot(lab["t"], lab["cart_pos"], linestyle="--", linewidth=1.5, alpha=0.8, label="Lab x")
    axes[0].set_ylabel("Cart position (m)")
    axes[0].set_title("Cart position")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(t_cl, y_cl[1], linewidth=2, label="Model theta")
    if lab is not None:
        axes[1].plot(lab["t"], lab["pend_pos"], linestyle="--", linewidth=1.5, alpha=0.8, label="Lab theta")
    axes[1].set_ylabel("Pendulum angle (rad)")
    axes[1].set_title("Pendulum angle")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(t_cl, u, color="tab:red", linewidth=2, label="Model voltage")
    if lab is not None:
        axes[2].plot(lab["t"], lab["control_input"], linewidth=1.5, alpha=0.7, label="Lab control input")
        axes[2].plot(lab["t"], lab["motor_voltage"], linewidth=2, alpha=0.9, label="Lab motor voltage")
    axes[2].axhline(12, color="r", linestyle="--", linewidth=1)
    axes[2].axhline(-12, color="r", linestyle="--", linewidth=1)
    axes[2].set_ylabel("Voltage (V)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_title("Control voltage")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()


for gain_set in GAIN_SETS:
    lab_data = None
    if USE_CSV:
        csv_path = gain_set.get("csv_path") or DEFAULT_CSV_PATH
        lab_data = load_pendulum_lab_data(csv_path, MAX_TIME)
        t_model = make_uniform_time(lab_data["t"])
        t_vec = t_model
        r_vec = 0.1 * np.ones_like(t_vec)
    else:
        t_vec = np.linspace(0, MAX_TIME, 1000)
        r_vec = 0.1 * np.ones_like(t_vec)

    t_cl, y_cl, u = simulate_gain_set(gain_set["K"], gain_set["N"], t_vec, r_vec)
    plot_gain_set(gain_set["label"], t_cl, y_cl, u, r_vec, lab_data)

plt.show()
