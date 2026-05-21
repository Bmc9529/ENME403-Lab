import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

def load_lab_data_triple(filepath, t_model):
    """
    Loader for Quanser triple-cart CSV/XLSX in WIDE format:
        Row 34: trace_names in col C→right
        Row 36+: time in col B, signals in col C→right

    Extracts:
        - C1P, C2P, C3P (cart positions)
        - CMV  → commanded motor voltage
        - RMV  → actual motor voltage (after hardware limits)
        - reference command (Column P)
        - cart3_offset (initial C3P)
        - all signals interpolated directly onto t_model
        - NO time shifting (t_raw is used as-is)

    Returns:
        t_lab,
        x1, x2, x3,
        commanded_voltage,
        commanded_slew,
        cart3_offset,
        reference_command,
        actual_voltage
    """

    # Load file
    if filepath.lower().endswith(".csv"):
        df = pd.read_csv(filepath, header=None)
    else:
        df = pd.read_excel(filepath, header=None)

    # ---------------------------------------------------------
    # Identify rows/columns
    # ---------------------------------------------------------
    row_names  = 33   # Excel row 34
    row_values = 35   # Excel row 36
    name_start_col = 2   # Column C

    # Extract trace names
    trace_names = df.iloc[row_names, name_start_col:].astype(str).tolist()
    n_signals = len(trace_names)

    # Extract time (column B)
    t_raw = df.iloc[row_values:, 1].to_numpy(dtype=float)

    # Extract signal matrix (columns C → end)
    raw_vals = df.iloc[row_values:, name_start_col:name_start_col + n_signals].to_numpy(dtype=float)

    # ---------------------------------------------------------
    # Helper to find column index by name
    # ---------------------------------------------------------
    def find(col):
        for idx, name in enumerate(trace_names):
            if col in name:
                return idx
        raise ValueError(f"{col} not found in trace_names")

    idx_C1P = find("C1P")
    idx_C2P = find("C2P")
    idx_C3P = find("C3P")
    idx_CMV = find("CMV")   # commanded voltage
    idx_RMV = find("RMV")   # actual voltage

    # ---------------------------------------------------------
    # Extract raw signals
    # ---------------------------------------------------------
    x1_raw = raw_vals[:, idx_C1P]
    x2_raw = raw_vals[:, idx_C2P]
    x3_raw = raw_vals[:, idx_C3P]

    commanded_raw = raw_vals[:, idx_CMV]
    actual_raw    = raw_vals[:, idx_RMV]

    # ---------------------------------------------------------
    # CART‑3 OFFSET (Column C, Row 36)
    # ---------------------------------------------------------
    cart3_offset = float(df.iloc[row_values, name_start_col + idx_C3P])

    # ---------------------------------------------------------
    # REFERENCE COMMAND (Column P)
    # ---------------------------------------------------------
    command_col = 15
    reference_raw = df.iloc[row_values:, command_col].to_numpy(dtype=float)

    # ---------------------------------------------------------
    # Interpolate everything directly onto t_model
    # ---------------------------------------------------------
    def interp_safe(t, y):
        f = interp1d(t, y, bounds_error=False, fill_value="extrapolate")
        return f(t_model)

    x1 = interp_safe(t_raw, x1_raw)
    x2 = interp_safe(t_raw, x2_raw)
    x3 = interp_safe(t_raw, x3_raw)

    commanded_voltage = interp_safe(t_raw, commanded_raw)
    actual_voltage    = interp_safe(t_raw, actual_raw)
    reference_command = interp_safe(t_raw, reference_raw)

    # ---------------------------------------------------------
    # Slew rate (from commanded voltage)
    # ---------------------------------------------------------
    dt = np.mean(np.diff(t_model))
    commanded_slew = np.diff(commanded_voltage) / dt

    # ---------------------------------------------------------
    # Return trimmed arrays (match t_model[:-1])
    # ---------------------------------------------------------
    return (
        t_model[:-1],
        x1[:-1],
        x2[:-1],
        x3[:-1],
        commanded_voltage[:-1],
        commanded_slew,
        cart3_offset,
        reference_command[:-1],
        actual_voltage[:-1]
    )
