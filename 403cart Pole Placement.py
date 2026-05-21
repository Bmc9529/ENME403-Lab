import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button, RadioButtons
import control
import pandas as pd


# cart is 12V and 30V/s 

np.set_printoptions(precision=3, suppress=True)

USE_CSV = True
CSV_PATH = "Copy_of_bmc200_set2.csv"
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


M1 = 1.618  # [kg] pendulum mass

# the mass of M2 and M3 will be one or the other, not in between these values.
M2MIN = M3MIN = 0.75  # [kg] minimum cart mass
M2MAX = M3MAX = 1.25  # [kg] maximum cart mass

# current selected masses (start at minimum)
M2_current = M2MIN
M3_current = M3MIN


SPRING_CONST = 175  # [N/m] spring stiffness
C1 = 0  # [N*s/m] cart damping
C2 = C3 = 3.68  # [N*s/m] pendulum damping
ALPHA = 12.45  # fiddle factor - experimentally derived
MOTOR_RESISTANCE = 1.4  # [ohms] motor resistance
MOTOR_RADIUS = 0.0184  # [m] motor radius
K_G = 3.71  # gear ratio
K_M = 0.00176  # [V*s/rad] motor torque constant


# desired position is one of these reference positions
rMIN = 0.25  # [m] minimum reference position
rMAX = 0.5  # [m] maximum reference position

# Reference pulse settings
STEP_START_TIME = 0.5  # [s] keep reference at 0 until this time
T = 1.5  # [s] random pulse period
RNG_SEED = 403  # set seed for repeatable random pulses

M_INV = np.linalg.inv(np.array([[M1, 0, 0],
                               [0, M2MIN, 0],
                               [0, 0, M3MIN]]))

A_tl = np.zeros((3, 3))
A_tr = np.eye(3)
A_bl = np.array([[-SPRING_CONST / M1, SPRING_CONST / M1, 0],
                 [SPRING_CONST / M2MIN, -2 * SPRING_CONST / M2MIN, SPRING_CONST / M2MIN],
                 [0, SPRING_CONST / M3MIN, -SPRING_CONST / M3MIN]])

A_br = np.array([[-(C1 + K_M * K_M * K_G * K_G / (MOTOR_RESISTANCE * MOTOR_RADIUS * MOTOR_RADIUS)) / M1, 0, 0],
                 [0, -C2 / M2MIN, 0],
                 [0, 0, -C3 / M3MIN]]) @ M_INV

A = np.block([[A_tl, A_tr], [A_bl, A_br]])
B = np.array([[0], [0], [0], [ALPHA * K_M * K_G / (MOTOR_RESISTANCE * MOTOR_RADIUS * M1)], [0], [0]])
C_N = np.array([[0, 0, 1, 0, 0, 0]])

OPEN_LOOP_POLES = np.linalg.eigvals(A)
DEFAULT_DESIRED_POLES = np.array([-2 + 1.5j, -2 - 1.5j, -3 + 2j, -3 - 2j, -4, -5], dtype=complex)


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
    gain = -1.0 / float((c_n @ solution).item())
    return gain


def compute_feedback_gain(target_poles):
    poles = np.asarray(target_poles, dtype=complex).flatten()
    unique_poles = np.unique(poles)
    if unique_poles.size < poles.size:
        return control.acker(A, B, poles)
    return control.place(A, B, poles)


def response_from_controller(k_gain, n_gain):
    a_cl = A - B @ k_gain
    sys_cl_all = control.ss(a_cl, B * n_gain, np.eye(6), np.zeros((6, 1)))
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
    position_lines[0].set_data(t_cl, y_cl[0])
    position_lines[1].set_data(t_cl, y_cl[1])
    position_lines[2].set_data(t_cl, y_cl[2])
    reference_line.set_data(t_cl, r_step)

    velocity_lines[0].set_data(t_cl, y_cl[3])
    velocity_lines[1].set_data(t_cl, y_cl[4])
    velocity_lines[2].set_data(t_cl, y_cl[5])

    effort_line.set_data(t_cl, u)
    # plot time-derivative of control effort
    try:
        du_dt = np.gradient(u, t_cl)
    except Exception:
        du_dt = np.gradient(u, np.concatenate((t_cl, t_cl[-1:])))
    effort_dot_line.set_data(t_cl, du_dt)

    position_ax.relim()
    position_ax.autoscale_view()
    velocity_ax.relim()
    velocity_ax.autoscale_view()
    effort_ax.relim()
    effort_ax.autoscale_view()
    # update legend to include derivative line
    effort_ax.legend(loc="best")

    closed_loop_poles, _ = update_pole_plot(a_cl, desired_poles_state["values"])
    status_text.set_text(f"Closed-loop poles: {', '.join(format_complex(p) for p in closed_loop_poles)}")
    n_text.set_text(f"N = {N_current:.6g}")
    fig.canvas.draw_idle()


def recompute_system_matrices_and_refresh():
    """Recompute A (and dependent matrices) using current M2/M3 selections and
    refresh the closed-loop response using the existing gains `K_current`.
    """
    global M_INV, A_bl, A_br, A, B, N_current
    # use currently selected masses
    M_INV = np.linalg.inv(np.array([[M1, 0, 0], [0, M2_current, 0], [0, 0, M3_current]]))

    A_bl = np.array([[-SPRING_CONST / M1, SPRING_CONST / M1, 0],
                     [SPRING_CONST / M2_current, -2 * SPRING_CONST / M2_current, SPRING_CONST / M2_current],
                     [0, SPRING_CONST / M3_current, -SPRING_CONST / M3_current]])

    A_br = np.array([[-(C1 + K_M * K_M * K_G * K_G / (MOTOR_RESISTANCE * MOTOR_RADIUS * MOTOR_RADIUS)) / M1, 0, 0],
                     [0, -C2 / M2_current, 0],
                     [0, 0, -C3 / M3_current]]) @ M_INV

    A = np.block([[A_tl, A_tr], [A_bl, A_br]])

    B = np.array([[0], [0], [0], [ALPHA * K_M * K_G / (MOTOR_RESISTANCE * MOTOR_RADIUS * M1)], [0], [0]])

    # If gains exist, recompute closed-loop response with current gains
    try:
        a_cl = A - B @ K_current
    except NameError:
        return

    N_current = compute_n(a_cl, B, C_N)
    a_cl, t_cl, y_cl, u = response_from_controller(K_current, N_current)
    update_response_plot(a_cl, t_cl, y_cl, u)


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
    k_gain = np.asarray(new_gains, dtype=float).reshape(1, 6)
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
        last_gains_str = [f"{K_current.flatten()[i]:.6g}" for i in range(6)]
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


# Random pulse reference: 0 until STEP_START_TIME, then new random level every T.
# 250 mm and 500 mm commanded pulses correspond to +/-125 mm and +/-250 mm about zero.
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
    t = np.linspace(0, MAX_TIME, 200)
    pulse_levels = np.array([-rMAX / 2, -rMIN / 2, rMIN / 2, rMAX / 2])
    r_step = np.zeros_like(t)
    rng = np.random.default_rng(RNG_SEED)

    active = t >= STEP_START_TIME
    if np.any(active):
        period_index = np.floor((t[active] - STEP_START_TIME) / T).astype(int)
        n_periods = period_index.max() + 1
        random_levels = rng.choice(pulse_levels, size=n_periods)
        r_step[active] = random_levels[period_index]


fig = plt.figure(figsize=(18, 12))
outer_gs = fig.add_gridspec(1, 2, width_ratios=[7, 3], wspace=0.12)

graphs_gs = outer_gs[0, 0].subgridspec(4, 1, hspace=0.4)
inputs_gs = outer_gs[0, 1].subgridspec(10, 2, hspace=0.35, wspace=0.25)

inputs_header = fig.add_subplot(inputs_gs[0, :])
inputs_header.set_axis_off()
inputs_header.text(0.25, 0.5, "Gains K", ha="center", va="center", fontsize=12, fontweight="bold")
inputs_header.text(0.75, 0.5, "Pole placement", ha="center", va="center", fontsize=12, fontweight="bold")

gain_labels = [f"K{i + 1}" for i in range(6)]
pole_labels = [f"p{i + 1}" for i in range(6)]

gain_boxes = []
pole_boxes = []

for row in range(6):
    gain_ax = fig.add_subplot(inputs_gs[row + 1, 0])
    pole_ax_input = fig.add_subplot(inputs_gs[row + 1, 1])
    gain_box = TextBox(gain_ax, gain_labels[row], initial="", label_pad=0.02)
    pole_box = TextBox(pole_ax_input, pole_labels[row], initial="", label_pad=0.02)
    gain_box.label.set_fontsize(9)
    pole_box.label.set_fontsize(9)
    gain_boxes.append(gain_box)
    pole_boxes.append(pole_box)

button_ax_submit_gains = fig.add_subplot(inputs_gs[7, 0])
button_ax_submit_poles = fig.add_subplot(inputs_gs[7, 1])

submit_gains_btn = Button(button_ax_submit_gains, "Submit Gains")
submit_poles_btn = Button(button_ax_submit_poles, "Submit Poles")

submit_gains_btn.on_clicked(lambda event: submit_gains())
submit_poles_btn.on_clicked(lambda event: submit_poles())

button_ax_reset_gains = fig.add_subplot(inputs_gs[8, 0])
button_ax_reset_poles = fig.add_subplot(inputs_gs[8, 1])

reset_gains_btn = Button(button_ax_reset_gains, "Reset Gains")
reset_poles_btn = Button(button_ax_reset_poles, "Reset Poles")

reset_gains_btn.on_clicked(lambda event: reset_gains())
reset_poles_btn.on_clicked(lambda event: reset_poles())

# Store button references for testing
submit_btn = submit_gains_btn
reset_btn = submit_poles_btn

# Radio buttons to select M2 and M3 masses (Min / Max)
radio_ax_m2 = fig.add_subplot(inputs_gs[9, 0])
radio_ax_m3 = fig.add_subplot(inputs_gs[9, 1])
radio_ax_m2.set_title("M2 mass")
radio_ax_m3.set_title("M3 mass")

radio_m2 = RadioButtons(radio_ax_m2, ("Min", "Max"), active=0)
radio_m3 = RadioButtons(radio_ax_m3, ("Min", "Max"), active=0)

def _on_m2_change(label):
    global M2_current
    M2_current = M2MIN if label == "Min" else M2MAX
    recompute_system_matrices_and_refresh()

def _on_m3_change(label):
    global M3_current
    M3_current = M3MIN if label == "Min" else M3MAX
    recompute_system_matrices_and_refresh()

radio_m2.on_clicked(_on_m2_change)
radio_m3.on_clicked(_on_m3_change)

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
position_ax.set_title("Cart Positions vs Step Input")
position_ax.grid(True, alpha=0.3)

velocity_ax.set_ylabel("Velocity [m/s]")
velocity_ax.set_title("Cart Velocities vs Step Input")
velocity_ax.grid(True, alpha=0.3)

effort_ax.set_ylabel("Control effort [V]")
effort_ax.set_xlabel("Time [s]")
effort_ax.set_title("Control Effort vs Time")
effort_ax.grid(True, alpha=0.3)
# reference limits for control effort: ±30 V (dashed) and ±12 V (dotted)
effort_ax.axhline(30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
effort_ax.axhline(-30, color="tab:purple", linestyle="--", linewidth=1, alpha=0.8)
effort_ax.axhline(12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)
effort_ax.axhline(-12, color="tab:olive", linestyle=":", linewidth=1, alpha=0.8)

position_lines = [
    position_ax.plot([], [], linewidth=2, label="x1")[0],
    position_ax.plot([], [], linewidth=2, label="x2")[0],
    position_ax.plot([], [], linewidth=2, label="x3")[0],
]
reference_line = position_ax.plot([], [], color="k", linestyle="--", linewidth=1.5, label="reference r(t)")[0]
if USE_CSV:
    position_ax.plot(t_lab, c1p_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x1 lab")
    position_ax.plot(t_lab, c2p_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x2 lab")
    position_ax.plot(t_lab, c3p_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x3 lab")
position_ax.legend(loc="best")

velocity_lines = [
    velocity_ax.plot([], [], linewidth=2, label="x1_dot")[0],
    velocity_ax.plot([], [], linewidth=2, label="x2_dot")[0],
    velocity_ax.plot([], [], linewidth=2, label="x3_dot")[0],
]
if USE_CSV:
    velocity_ax.plot(t_lab, c1v_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x1_dot lab")
    velocity_ax.plot(t_lab, c2v_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x2_dot lab")
    velocity_ax.plot(t_lab, c3v_lab, linestyle="--", linewidth=1.5, alpha=0.8, label="x3_dot lab")
velocity_ax.legend(loc="best")

effort_line = effort_ax.plot([], [], color="tab:red", linewidth=2, label="u(t)")[0]
# derivative of control effort (du/dt)
effort_dot_line = effort_ax.plot([], [], color="tab:green", linewidth=1.5, label="du/dt [V/s]")[0]
if USE_CSV:
    effort_ax.plot(t_lab, commanded_voltage_lab, linestyle="--", linewidth=1.5, alpha=0.7, label="commanded")
    effort_ax.plot(t_lab, actual_voltage_lab, linestyle="--", linewidth=2, alpha=0.9, label="actual")
effort_ax.legend(loc="best")

desired_poles_state = {"values": sort_poles(DEFAULT_DESIRED_POLES)}
updating_widgets = False
last_gains_str = []
last_poles_str = []

K_current = control.place(A, B, desired_poles_state["values"])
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

