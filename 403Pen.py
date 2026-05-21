import numpy as np
import matplotlib.pyplot as plt
import control
import pandas as pd

M_P = 0.215 #[kg] pendulum mass
M_C = 1.608 #[kg] cart mass
L = 0.314 #[m] effective peduLum haLf-Length
I_0 = 7.06 * 10**-3 #kg*m**2]
R = 0.16 #[ohms]
r = 0.0184 #[m] 
K_G = 3.71  
K_M = 0.0168 #v*s / rad
C = 0 #N*s/m
G = 9.81 #m/s**2

USE_CSV = True
CSV_PATH = "Copy_of_aro186_lqr_1.csv"
MAX_TIME = 2.5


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

# desired_poLes = (s + 3) #change

# k = np.array([[k_1, k_2, k_3, k_4]])

A = np.array([
    [0, 0,                                                                                          1,                                                                                    0],
    [0, 0,                                                                                          0,                                                                                    1],
    [0, (-M_P**2 * L**2 * G) / ((M_C + M_P)*I_0 + M_C*M_P*L**2),          ((I_0 + M_P*L**2)*(C*R*r**2 + K_M**2*K_G**2)) / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R*r**2),               0],
    [0, ((M_C + M_P)*M_P*L*G) / ((M_C + M_P)*I_0 + M_C*M_P*L**2),        -(M_P*L*(C*R*r**2 + K_M**2*K_G**2)) / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R*r**2),                          0]
])

B = np.array([
    [0],
    [0],
    [-(I_0 + M_P*L**2)*K_M*K_G / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R*r)],
    [M_P*L*K_M*K_G / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R*r)]
])

C = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

C_N = np.array([[1, 0, 0, 0]])

R = np.eye(1)

Q = np.array([[200, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

K, P, poles = control.lqr(A, B, Q, R)

# Q = np.array([
#     [1.e+02, 0.e+00, 0.e+00, 0.e+00],
#     [0.e+00, 2.e+02, 0.e+00, 0.e+00],
#     [0.e+00, 0.e+00, 1.e-01, 0.e+00],
#     [0.e+00, 0.e+00, 0.e+00, 1.e-01]
# ])

# K = np.array([[10.,         30.1567555,   5.0585504,   5.49344337]])


print(K)

print()
print(P)
print()
print(poles)

N = (-np.linalg.inv(C_N @ np.linalg.inv(A - B @ K) @ B)).item()
print()
print(f"N = {N}")

# LQR closed-loop response of x (first state)
A_cl = A - B @ K

D_all = np.zeros((4, 1))

sys_cl_all = control.ss(A_cl, B * N, np.eye(4), D_all)

t_lab = None
lab_names = None
lab_signals = None

cart_pos_lab = None
cart_vel_lab = None
pend_pos_lab = None
pend_vel_lab = None
motor_voltage_lab = None
control_input_lab = None

if USE_CSV:
    t_lab, lab_names, lab_signals = load_lab_data_controldesk(CSV_PATH)
    cart_pos_lab = get_signal(lab_names, lab_signals, ["Cart_Position", "CP_Final"])
    cart_vel_lab = get_signal(lab_names, lab_signals, ["Cart_Velocity", "CV_Final"])
    pend_pos_lab = get_signal(lab_names, lab_signals, ["Pendulum_Position_Up", "PP_Final"])
    pend_vel_lab = get_signal(lab_names, lab_signals, ["Pendulum_Velocity", "PV_Final"])
    motor_voltage_lab = get_signal(lab_names, lab_signals, "Motor_Voltage")
    control_input_lab = get_signal(lab_names, lab_signals, "Control_Input")

    lab_mask = t_lab <= MAX_TIME
    t_lab = t_lab[lab_mask]
    cart_pos_lab = cart_pos_lab[lab_mask]
    cart_vel_lab = cart_vel_lab[lab_mask]
    pend_pos_lab = pend_pos_lab[lab_mask]
    pend_vel_lab = pend_vel_lab[lab_mask]
    motor_voltage_lab = motor_voltage_lab[lab_mask]
    control_input_lab = control_input_lab[lab_mask]

    t_model = make_uniform_time(t_lab)
    t = t_model
    r = 0.1 * np.ones_like(t)
else:
    t = np.linspace(0, MAX_TIME, 1000)
    r = 0.1 * np.ones_like(t)

t_cl, y_cl = control.forced_response(sys_cl_all, T=t, U=r)
# Control effort: u(t) = -Kx(t) + N r(t)
u = (-K @ y_cl + N * r).flatten()

fig, axs = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
state_labels = ['x [m]', 'theta [rad]', 'x_dot [m/s]', 'theta_dot [rad/s]']
axes = axs.flatten()

for i, ax in enumerate(axes[:4]):
    ax.plot(t_cl, y_cl[i], linewidth=2)
    if i == 0:
        ax.axhline(0.1, color='k', linestyle='--', linewidth=1, label='x reference (0.1)')
        ax.legend()
    ax.set_ylabel(state_labels[i])
    ax.grid(True, alpha=0.3)

if USE_CSV:
    axes[0].plot(t_lab, cart_pos_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x lab')
    axes[0].legend()
    axes[1].plot(t_lab, pend_pos_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='theta lab')
    axes[1].legend()
    axes[2].plot(t_lab, cart_vel_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='x_dot lab')
    axes[2].legend()
    axes[3].plot(t_lab, pend_vel_lab, linestyle='--', linewidth=1.5, alpha=0.8, label='theta_dot lab')
    axes[3].legend()

# Fifth plot: control effort
axes[4].plot(t_cl, u, color='tab:red', linewidth=2, label='u(t)')
axes[4].set_ylabel('u [V]')
axes[4].set_xlabel('Time [s]')
axes[4].grid(True, alpha=0.3)
axes[4].legend()

if USE_CSV:
    axes[4].plot(t_lab, control_input_lab, linewidth=1.5, alpha=0.7, label='lab control input')
    axes[4].plot(t_lab, motor_voltage_lab, linewidth=2, alpha=0.9, label='lab motor voltage')
    axes[4].legend()

# reference limits for control effort: ±30 V (dashed) and ±12 V (dotted)
axes[4].axhline(30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
axes[4].axhline(-30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
axes[4].axhline(12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)
axes[4].axhline(-12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)
axes[4].text(t_cl[0], 30, "±30 V limit", color='tab:purple', va='bottom')
axes[4].text(t_cl[0], 12, "±12 V limit", color='tab:olive', va='bottom')

# Hide unused sixth panel
axes[5].axis('off')

axs[1, 0].set_xlabel('Time [s]')
axs[1, 1].set_xlabel('Time [s]')
fig.suptitle('Closed-loop LQR Step Response (4 states + control effort)')
plt.tight_layout()
plt.show()

