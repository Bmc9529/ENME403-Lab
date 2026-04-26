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

t = np.linspace(0, 10, 1000)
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

# Fifth plot: control effort
axes[4].plot(t_cl, u, color='tab:red', linewidth=2, label='u(t)')
axes[4].set_ylabel('u [V]')
axes[4].set_xlabel('Time [s]')
axes[4].grid(True, alpha=0.3)
axes[4].legend()

# Hide unused sixth panel
axes[5].axis('off')

axs[1, 0].set_xlabel('Time [s]')
axs[1, 1].set_xlabel('Time [s]')
fig.suptitle('Closed-loop LQR Step Response (4 states + control effort)')
plt.tight_layout()
plt.show()

