import numpy as np
import matplotlib.pyplot as plt
import control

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

R_lqr = np.eye(1)

# Search ranges for diagonal Q = diag([q1, q2, q3, q4])
q1_vals = [50.0, 100.0, 200.0, 400.0, 800.0]
q2_vals = [20.0, 50.0, 100.0, 200.0, 400.0]
q3_vals = [0.1, 0.5, 1.0, 5.0, 10.0]
q4_vals = [0.1, 0.5, 1.0, 5.0, 10.0]

# Step-test setup and real-system limits
t = np.linspace(0, 10, 1000)
r_step = 0.1 * np.ones_like(t)
u_max_limit = 10.0      # V

C_x = np.array([[1, 0, 0, 0]])
D_all = np.zeros((4, 1))

best = None
tested = 0
feasible = 0

for q1 in q1_vals:
    for q2 in q2_vals:
        for q3 in q3_vals:
            for q4 in q4_vals:
                Q = np.diag([q1, q2, q3, q4])
                tested += 1

                try:
                    K, P, poles = control.lqr(A, B, Q, R_lqr)
                except Exception:
                    continue

                A_cl = A - B @ K

                # Precompensator for x-reference tracking:
                # Solve [A B; Cx 0] [Nx; Nu] = [0; 1], then N = Nu + K*Nx
                aug = np.block([
                    [A, B],
                    [C_x, np.zeros((1, 1))]
                ])
                rhs = np.vstack((np.zeros((4, 1)), np.array([[1.0]])))

                try:
                    sol = np.linalg.solve(aug, rhs)
                except np.linalg.LinAlgError:
                    continue

                N_x = sol[:4]
                N_u = sol[4:]
                N = (N_u + K @ N_x).item()

                sys_cl_all = control.ss(A_cl, B * N, np.eye(4), D_all)
                t_cl, x = control.forced_response(sys_cl_all, T=t, U=r_step)

                # Controller command (volts): u = -Kx + N*r
                u = (-K @ x + N * r_step).flatten()

                u_peak = np.max(np.abs(u))

                if u_peak > u_max_limit:
                    continue

                feasible += 1

                x_err = r_step - x[0]
                # Objective: prioritize x tracking, penalize pendulum motion and control effort.
                score = (
                    np.trapz(x_err**2, t_cl)
                    + 2.0 * np.trapz(x[1]**2, t_cl)
                    + 0.01 * np.trapz(u**2, t_cl)
                )

                if best is None or score < best["score"]:
                    best = {
                        "Q": Q,
                        "K": K,
                        "P": P,
                        "poles": poles,
                        "N": N,
                        "t": t_cl,
                        "x": x,
                        "u": u,
                        "u_peak": u_peak,
                        "score": score,
                    }

if best is None:
    raise RuntimeError(
        "No feasible Q found under |u| <= 10 V. "
        "Try expanding the Q search ranges or increasing R_lqr."
    )

print(f"Tested candidates: {tested}")
print(f"Feasible candidates: {feasible}")
print()
print("Best Q:")
print(best["Q"])
print()
print("Best K:")
print(best["K"])
print()
print("Riccati P:")
print(best["P"])
print()
print("Closed-loop poles:")
print(best["poles"])
print()
print(f"N = {best['N']}")
print(f"Peak |u| = {best['u_peak']:.3f} V")

fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
state_labels = ['x [m]', 'theta [rad]', 'x_dot [m/s]', 'theta_dot [rad/s]']

for i, ax in enumerate(axs.flatten()):
    ax.plot(best["t"], best["x"][i], linewidth=2)
    if i == 0:
        ax.axhline(0.1, color='k', linestyle='--', linewidth=1, label='x reference (0.1)')
        ax.legend()
    ax.set_ylabel(state_labels[i])
    ax.grid(True, alpha=0.3)

axs[1, 0].set_xlabel('Time [s]')
axs[1, 1].set_xlabel('Time [s]')
fig.suptitle('Best Feasible LQR Step Response (all states)')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(best["t"], best["u"], linewidth=2, label='u(t)')
plt.axhline(10.0, color='r', linestyle='--', linewidth=1, label='u limit (+/-10 V)')
plt.axhline(-10.0, color='r', linestyle='--', linewidth=1)
plt.xlabel('Time [s]')
plt.ylabel('Control input u [V]')
plt.title('Best Feasible Controller Command')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

