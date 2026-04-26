import numpy as np
import sympy as sp

s, k_1, k_2, k_3, k_4 = sp.symbols('s, k_1, k_2, k_3, k_4')

m_p = 0.215 #[kg] pendulum mass
m_c = 1.608 #[kg] cart mass
l = 0.314 #[m] effective pedulum half-length
i_0 = 7.06 * 10**-3 #kg*m**2]
R = 0.16 #[ohms]
r = 0.0184 #[m] 
k_g = 3.71  
k_m = 0.0168 #v*s / rad
C = 0 #N*s/m
g = 9.81 #m/s**2

desired_poles = (s + 3) #change

k = sp.Matrix([[k_1, k_2, k_3, k_4]])

A = sp.Matrix([
    [0, 0,                                                                                          1,                                                                                    0],
    [0, 0,                                                                                          0,                                                                                    1],
    [0, (-m_p**2 * l**2 * g) / ((m_c + m_p)*i_0 + m_c*m_p*l**2),          ((i_0 + m_p*l**2)*(C*R*r**2 + k_m**2*k_g**2)) / (((m_c + m_p)*i_0 + m_c*m_p*l**2)*R*r**2),               0],
    [0, ((m_c + m_p)*m_p*l*g) / ((m_c + m_p)*i_0 + m_c*m_p*l**2),        -(m_p*l*(C*R*r**2 + k_m**2*k_g**2)) / (((m_c + m_p)*i_0 + m_c*m_p*l**2)*R*r**2),                          0]
])

B = sp.Matrix([
    [0],
    [0],
    [-(i_0 + m_p*l**2)*k_m*k_g / (((m_c + m_p)*i_0 + m_c*m_p*l**2)*R*r)],
    [m_p*l*k_m*k_g / (((m_c + m_p)*i_0 + m_c*m_p*l**2)*R*r)]
])

x = (A - B*k)
I = sp.eye(4)

x_1 = s*I - x

alpha = (s*I - A).det()

print(alpha)

