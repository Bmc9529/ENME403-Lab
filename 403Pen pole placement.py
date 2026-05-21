import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button
import control
import pandas as pd

np.set_printoptions(precision=3, suppress=True)

M_P = 0.215  # [kg] pendulum mass
M_C = 1.608  # [kg] cart mass
L = 0.314  # [m] effective pendulum half-length
I_0 = 7.06 * 10**-3  # [kg*m**2]
R_motor = 0.16  # [ohms]
r = 0.0184  # [m] motor radius
K_G = 3.71  # gear ratio
K_M = 0.0168  # [V*s/rad]
C = 0  # [N*s/m]
G = 9.81  # [m/s**2]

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

A = np.array([
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, (-M_P**2 * L**2 * G) / ((M_C + M_P)*I_0 + M_C*M_P*L**2), ((I_0 + M_P*L**2)*(C*R_motor*r**2 + K_M**2*K_G**2)) / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R_motor*r**2), 0],
    [0, ((M_C + M_P)*M_P*L*G) / ((M_C + M_P)*I_0 + M_C*M_P*L**2), -(M_P*L*(C*R_motor*r**2 + K_M**2*K_G**2)) / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R_motor*r**2), 0]
])

B = np.array([
    [0],
    [0],
    [-(I_0 + M_P*L**2)*K_M*K_G / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R_motor*r)],
    [M_P*L*K_M*K_G / (((M_C + M_P)*I_0 + M_C*M_P*L**2)*R_motor*r)]
])

C_N = np.array([[1, 0, 0, 0]])

OPEN_LOOP_POLES = np.linalg.eigvals(A)
DEFAULT_DESIRED_POLES = np.array([-1.5, -2, -3, -4], dtype=complex)


def sort_poles(poles):
    poles = np.asarray(poles, dtype=complex).flatten()
    order = np.lexsort((np.imag(poles), np.real(poles)))
    return poles[order]


def format_complex(value):
    value = complex(value)
    real_part = 0.0 if abs(value.real) < 1e-12 else value.real
    imag_part = 0.0 if abs(value.imag) < 1e-12 else value.imag
    if imag_part == 0.0:
        return f"{real_part:.6g}"
    sign = "+" if imag_part >= 0 else "-"
    return f"{real_part:.6g}{sign}{abs(imag_part):.6g}j"


def parse_complex(text):
    value = text.strip().replace("I", "j").replace("i", "j")
    value = value.replace("+-", "-").replace("-+", "-")
    if not value:
        raise ValueError("empty input")
    return complex(value)


def compute_n(a_cl, b, c_n):
    solution = np.linalg.solve(a_cl, b)
    val = (c_n @ solution).item()
    gain = -1.0 / float(val)
    return gain


def compute_feedback_gain(target_poles):
    poles = np.asarray(target_poles, dtype=complex).flatten()
    unique_poles = np.unique(poles)
    if unique_poles.size < poles.size:
        return control.acker(A, B, poles)
    return control.place(A, B, poles)


def response_from_controller(k_gain, n_gain):
    a_cl = A - B @ k_gain
    sys_cl_all = control.ss(a_cl, B * n_gain, np.eye(4), np.zeros((4, 1)))
    t_cl, y_cl = control.forced_response(sys_cl_all, T=t, U=r_step)
    u = (-k_gain @ y_cl + n_gain * r_step).flatten()
    return a_cl, t_cl, y_cl, u


def set_textbox_value(textbox, value):
    global updating_widgets
    updating_widgets = True
    try:
        textbox.set_val(value)
    finally:
        updating_widgets = False


def lightweight_rendercursor(self):
    """Reduce TextBox typing lag by deferring canvas redraws."""
    fig = self.ax.get_figure(root=True)
    if fig._get_renderer() is None:
        fig.canvas.draw()

    text = self.text_disp.get_text()
    widthtext = text[:self.cursor_index]

    bb_text = self.text_disp.get_window_extent()
    self.text_disp.set_text(widthtext or ",")
    bb_widthtext = self.text_disp.get_window_extent()

    if bb_text.y0 == bb_text.y1:
        bb_text.y0 -= bb_widthtext.height / 2
        bb_text.y1 += bb_widthtext.height / 2
    elif not widthtext:
        bb_text.x1 = bb_text.x0
    else:
        bb_text.x1 = bb_text.x0 + bb_widthtext.width

    self.cursor.set(
        segments=[[(bb_text.x1, bb_text.y0), (bb_text.x1, bb_text.y1)]],
        visible=True,
    )
    self.text_disp.set_text(text)

    fig.canvas.draw_idle()


def lightweight_click(self, event):
    """Focus the textbox quickly without expensive character hit testing."""
    if self.ignore(event):
        return
    if not self.ax.contains(event)[0]:
        self.stop_typing()
        return
    if not self.eventson:
        return
    if event.canvas.mouse_grabber != self.ax:
        event.canvas.grab_mouse(self.ax)
    if not self.capturekeystrokes:
        self.begin_typing()
    self.cursor_index = len(self.text)
    self._rendercursor()


def lightweight_stop_typing(self):
    """Hide the caret without forcing a blocking redraw."""
    if self.capturekeystrokes:
        self._on_stop_typing()
        self._on_stop_typing = None
        notifysubmit = True
    else:
        notifysubmit = False
    self.capturekeystrokes = False
    self.cursor.set_visible(False)
    self.ax.get_figure(root=True).canvas.draw_idle()
    if notifysubmit and self.eventson:
        self._observers.process('submit', self.text)


TextBox._rendercursor = lightweight_rendercursor
TextBox._click = lightweight_click
TextBox.stop_typing = lightweight_stop_typing


def update_pole_plot(a_cl, target_poles):
    closed_loop_poles = sort_poles(np.linalg.eigvals(a_cl))
    desired_poles = sort_poles(target_poles)

    closed_offsets = np.column_stack((np.real(closed_loop_poles), np.imag(closed_loop_poles)))
    desired_offsets = np.column_stack((np.real(desired_poles), np.imag(desired_poles)))
    open_offsets = np.column_stack((np.real(OPEN_LOOP_POLES), np.imag(OPEN_LOOP_POLES)))

    pole_closed_scatter.set_offsets(closed_offsets)
    pole_desired_scatter.set_offsets(desired_offsets)
    pole_open_scatter.set_offsets(open_offsets)

    all_real = np.concatenate((np.real(closed_loop_poles), np.real(desired_poles)))
    all_imag = np.concatenate((np.imag(closed_loop_poles), np.imag(desired_poles)))
    real_margin = max(1.0, 0.15 * max(1.0, np.max(np.abs(all_real))))
    imag_margin = max(1.0, 0.15 * max(1.0, np.max(np.abs(all_imag))))
    pole_ax.set_xlim(np.min(all_real) - real_margin, np.max(all_real) + real_margin)
    pole_ax.set_ylim(np.min(all_imag) - imag_margin, np.max(all_imag) + imag_margin)
    return closed_loop_poles, desired_poles


def update_response_plot(a_cl, t_cl, y_cl, u):
    position_line.set_data(t_cl, y_cl[0])
    angle_line.set_data(t_cl, y_cl[1])
    reference_line.set_data(t_cl, r_step)

    velocity_line.set_data(t_cl, y_cl[2])
    angular_velocity_line.set_data(t_cl, y_cl[3])

    effort_line.set_data(t_cl, u)

    # also plot derivative of control effort (du/dt)
    try:
        u_dot = np.gradient(u, t_cl)
    except Exception:
        u_dot = np.gradient(u)
    effort_dot_line.set_data(t_cl, u_dot)

    position_ax.relim()
    position_ax.autoscale_view()
    velocity_ax.relim()
    velocity_ax.autoscale_view()
    # keep control effort viewport fixed at ±33
    effort_ax.relim()
    effort_ax.set_ylim(-33, 33)

    closed_loop_poles, _ = update_pole_plot(a_cl, desired_poles_state["values"])
    status_text.set_text(f"Closed-loop poles: {', '.join(format_complex(p) for p in closed_loop_poles)}")
    n_text.set_text(f"N = {N_current:.6g}")
    fig.canvas.draw_idle()


def apply_controller_from_poles(new_poles):
    global K_current, N_current, last_poles_str
    entered_poles = np.asarray(new_poles, dtype=complex).flatten()
    target_poles = sort_poles(entered_poles)
    k_gain = compute_feedback_gain(target_poles)
    a_cl = A - B @ k_gain
    n_gain = compute_n(a_cl, B, C_N)
    a_cl, t_cl, y_cl, u = response_from_controller(k_gain, n_gain)

    K_current = k_gain
    N_current = n_gain
    desired_poles_state["values"] = target_poles
    last_poles_str = [format_complex(p) for p in entered_poles]

    for idx, textbox in enumerate(pole_boxes):
        set_textbox_value(textbox, format_complex(entered_poles[idx]))
    for idx, textbox in enumerate(gain_boxes):
        set_textbox_value(textbox, f"{K_current.flatten()[idx]:.6g}")

    status_text.set_text(f"N = {N_current:.6g}")
    n_text.set_text(f"N = {N_current:.6g}")
    print(f"N = {N_current}")
    update_response_plot(a_cl, t_cl, y_cl, u)


def apply_controller_from_gains(new_gains):
    global K_current, N_current
    k_gain = np.asarray(new_gains, dtype=float).reshape(1, 4)
    a_cl = A - B @ k_gain
    closed_loop_poles = sort_poles(np.linalg.eigvals(a_cl))
    n_gain = compute_n(a_cl, B, C_N)
    a_cl, t_cl, y_cl, u = response_from_controller(k_gain, n_gain)

    K_current = k_gain
    N_current = n_gain
    desired_poles_state["values"] = closed_loop_poles

    for idx, textbox in enumerate(gain_boxes):
        set_textbox_value(textbox, f"{K_current.flatten()[idx]:.6g}")
    for idx, textbox in enumerate(pole_boxes):
        set_textbox_value(textbox, format_complex(closed_loop_poles[idx]))

    status_text.set_text(f"Closed-loop poles: {', '.join(format_complex(p) for p in closed_loop_poles)}")
    n_text.set_text(f"N = {N_current:.6g}")
    print(f"N = {N_current}")
    update_response_plot(a_cl, t_cl, y_cl, u)


def submit_gains():
    """Submit gain values and update controller."""
    global last_gains_str
    try:
        gains = []
        for textbox in gain_boxes:
            gains.append(float(parse_complex(textbox.text).real))
        apply_controller_from_gains(gains)
        last_gains_str = [f"{K_current.flatten()[i]:.6g}" for i in range(4)]
    except Exception as exc:
        status_text.set_text(f"Gains submit failed: {exc}")


def submit_poles():
    """Submit pole values and update controller."""
    try:
        poles = []
        for textbox in pole_boxes:
            poles.append(parse_complex(textbox.text))
        apply_controller_from_poles(poles)
    except Exception as exc:
        status_text.set_text(f"Poles submit failed: {exc}")


def reset_gains():
    """Reset gain textboxes to the last successfully applied state."""
    global updating_widgets
    try:
        updating_widgets = True
        for idx, textbox in enumerate(gain_boxes):
            if idx < len(last_gains_str):
                textbox.set_val(last_gains_str[idx])
    finally:
        updating_widgets = False


def reset_poles():
    """Reset pole textboxes to the last successfully applied state."""
    global updating_widgets
    try:
        updating_widgets = True
        for idx, textbox in enumerate(pole_boxes):
            if idx < len(last_poles_str):
                textbox.set_val(last_poles_str[idx])
    finally:
        updating_widgets = False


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
    r_step = 0.1 * np.ones_like(t)
else:
    t = np.linspace(0, MAX_TIME, 200)
    r_step = 0.1 * np.ones_like(t)

fig = plt.figure(figsize=(18, 12))
outer_gs = fig.add_gridspec(1, 2, width_ratios=[7, 3], wspace=0.12)

graphs_gs = outer_gs[0, 0].subgridspec(4, 1, hspace=0.4)
inputs_gs = outer_gs[0, 1].subgridspec(8, 2, hspace=0.35, wspace=0.25)

inputs_header = fig.add_subplot(inputs_gs[0, :])
inputs_header.set_axis_off()
inputs_header.text(0.25, 0.5, "Gains K", ha="center", va="center", fontsize=12, fontweight="bold")
inputs_header.text(0.75, 0.5, "Pole placement", ha="center", va="center", fontsize=12, fontweight="bold")

gain_labels = [f"K{i + 1}" for i in range(4)]
pole_labels = [f"p{i + 1}" for i in range(4)]

gain_boxes = []
pole_boxes = []

for row in range(4):
    gain_ax = fig.add_subplot(inputs_gs[row + 1, 0])
    pole_ax_input = fig.add_subplot(inputs_gs[row + 1, 1])
    gain_box = TextBox(gain_ax, gain_labels[row], initial="", label_pad=0.02)
    pole_box = TextBox(pole_ax_input, pole_labels[row], initial="", label_pad=0.02)
    gain_box.label.set_fontsize(9)
    pole_box.label.set_fontsize(9)
    gain_boxes.append(gain_box)
    pole_boxes.append(pole_box)

button_ax_submit_gains = fig.add_subplot(inputs_gs[5, 0])
button_ax_submit_poles = fig.add_subplot(inputs_gs[5, 1])

submit_gains_btn = Button(button_ax_submit_gains, "Submit Gains")
submit_poles_btn = Button(button_ax_submit_poles, "Submit Poles")

submit_gains_btn.on_clicked(lambda event: submit_gains())
submit_poles_btn.on_clicked(lambda event: submit_poles())

button_ax_reset_gains = fig.add_subplot(inputs_gs[6, 0])
button_ax_reset_poles = fig.add_subplot(inputs_gs[6, 1])

reset_gains_btn = Button(button_ax_reset_gains, "Reset Gains")
reset_poles_btn = Button(button_ax_reset_poles, "Reset Poles")

reset_gains_btn.on_clicked(lambda event: reset_gains())
reset_poles_btn.on_clicked(lambda event: reset_poles())

pole_ax = fig.add_subplot(graphs_gs[0, 0])
position_ax = fig.add_subplot(graphs_gs[1, 0])
velocity_ax = fig.add_subplot(graphs_gs[2, 0], sharex=position_ax)
effort_ax = fig.add_subplot(graphs_gs[3, 0], sharex=position_ax)

pole_ax.set_title("Pole Location Plane")
pole_ax.set_xlabel("Real axis")
pole_ax.set_ylabel("Imag axis")
pole_ax.axhline(0, color="0.45", linewidth=1)
pole_ax.axvline(0, color="0.45", linewidth=1)
pole_ax.grid(True, alpha=0.3)

open_loop_scatter = pole_ax.scatter([], [], marker="x", s=70, color="tab:gray", label="Open-loop poles")
closed_loop_scatter = pole_ax.scatter([], [], marker="o", s=70, color="tab:blue", label="Closed-loop poles")
desired_scatter = pole_ax.scatter([], [], marker="*", s=120, color="tab:orange", label="Desired poles")

pole_open_scatter = open_loop_scatter
pole_closed_scatter = closed_loop_scatter
pole_desired_scatter = desired_scatter

position_ax.set_ylabel("Position [m]")
position_ax.set_title("Cart Position vs Step Input")
position_ax.grid(True, alpha=0.3)

velocity_ax.set_ylabel("Angle [rad]")
velocity_ax.set_title("Pendulum Angle vs Step Input")
velocity_ax.grid(True, alpha=0.3)

effort_ax.set_ylabel("Control effort [V]")
effort_ax.set_xlabel("Time [s]")
effort_ax.set_title("Control Effort vs Time")
effort_ax.grid(True, alpha=0.3)

position_line = position_ax.plot([], [], linewidth=2, label="x")[0]
reference_line = position_ax.plot([], [], color="k", linestyle="--", linewidth=1.5, label="reference r(t)")[0]
angle_line = position_ax.plot([], [], linewidth=2, label="theta")[0]
if USE_CSV:
    position_ax.plot(t_lab, cart_pos_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x lab")
    position_ax.plot(t_lab, pend_pos_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="theta lab")
position_ax.legend(loc="best")

velocity_line = velocity_ax.plot([], [], linewidth=2, label="x_dot")[0]
angular_velocity_line = velocity_ax.plot([], [], linewidth=2, label="theta_dot")[0]
if USE_CSV:
    velocity_ax.plot(t_lab, cart_vel_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x_dot lab")
    velocity_ax.plot(t_lab, pend_vel_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="theta_dot lab")
velocity_ax.legend(loc="best")

# Control effort: main signal and its time-derivative
effort_line = effort_ax.plot([], [], color="tab:red", linewidth=2, label="u(t)")[0]
effort_dot_line = effort_ax.plot([], [], color="tab:blue", linewidth=2, label="du/dt")[0]
if USE_CSV:
    effort_ax.plot(t_lab, control_input_lab, linestyle="--", linewidth=1.5, alpha=0.7, label="control input")
    effort_ax.plot(t_lab, motor_voltage_lab, linestyle="--", linewidth=2, alpha=0.9, label="motor voltage")
# Horizontal limit lines at ±10 and ±30
effort_ax.axhline(10, color="0.45", linestyle="--", linewidth=1)
effort_ax.axhline(-10, color="0.45", linestyle="--", linewidth=1)
effort_ax.axhline(30, color="0.6", linestyle=":", linewidth=1)
effort_ax.axhline(-30, color="0.6", linestyle=":", linewidth=1)
# Fixed viewport ±33
effort_ax.set_ylim(-33, 33)
effort_ax.legend(loc="best")

desired_poles_state = {"values": sort_poles(DEFAULT_DESIRED_POLES)}
updating_widgets = False
last_gains_str = []
last_poles_str = []

K_current = compute_feedback_gain(desired_poles_state["values"])
A_cl_current = A - B @ K_current
N_current = compute_n(A_cl_current, B, C_N)

status_text = fig.text(0.01, 0.012, "Ready", ha="left", va="bottom", fontsize=10)
n_text = fig.text(0.99, 0.012, f"N = {N_current:.6g}", ha="right", va="bottom", fontsize=10, fontweight="bold")

gain_values = K_current.flatten()
updating_widgets = True
for idx, textbox in enumerate(gain_boxes):
    textbox.set_val(f"{gain_values[idx]:.6g}")
    last_gains_str.append(textbox.text)

for idx, textbox in enumerate(pole_boxes):
    textbox.set_val(format_complex(desired_poles_state["values"][idx]))
    last_poles_str.append(textbox.text)
updating_widgets = False

a_cl, t_cl, y_cl, u = response_from_controller(K_current, N_current)
open_offsets = np.column_stack((np.real(OPEN_LOOP_POLES), np.imag(OPEN_LOOP_POLES)))
closed_offsets = np.column_stack((np.real(sort_poles(np.linalg.eigvals(a_cl))), np.imag(sort_poles(np.linalg.eigvals(a_cl)))))
desired_offsets = np.column_stack((np.real(desired_poles_state["values"]), np.imag(desired_poles_state["values"])))
pole_open_scatter.set_offsets(open_offsets)
pole_closed_scatter.set_offsets(closed_offsets)
pole_desired_scatter.set_offsets(desired_offsets)

update_response_plot(a_cl, t_cl, y_cl, u)

print("Pole placement controller")
print()
print("K =")
print(K_current)
print()
print("Closed-loop poles =")
print(sort_poles(np.linalg.eigvals(a_cl)))
print()
print(f"N = {N_current}")

fig.suptitle("Pole-Placement Closed-Loop Response", fontsize=16, fontweight="bold")
plt.show()

