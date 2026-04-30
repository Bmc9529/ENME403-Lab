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

t_cl, y_cl = control.forced_response(sys_cl_all, T=t, U=r_step)
# Control effort: u(t) = -Kx(t) + N r(t)
u = (-K @ y_cl + N * r_step).flatten()

fig, axs = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

# Positions x1, x2, x3
axs[0].plot(t_cl, y_cl[0], linewidth=2, label='x1')
axs[0].plot(t_cl, y_cl[1], linewidth=2, label='x2')
axs[0].plot(t_cl, y_cl[2], linewidth=2, label='x3')
axs[0].plot(t_cl, r_step, color='k', linestyle='--', linewidth=1.5, label='reference r(t)')
axs[0].set_ylabel('Position [m]')
axs[0].set_title('Cart Positions vs Step Input')
axs[0].grid(True, alpha=0.3)
axs[0].legend()

# Velocities x1_dot, x2_dot, x3_dot
axs[1].plot(t_cl, y_cl[3], linewidth=2, label='x1_dot')
axs[1].plot(t_cl, y_cl[4], linewidth=2, label='x2_dot')
axs[1].plot(t_cl, y_cl[5], linewidth=2, label='x3_dot')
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
axs[2].legend()

fig.suptitle('Closed-loop LQR Response')
plt.tight_layout()
plt.show()

