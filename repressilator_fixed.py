import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

alpha = 50      # Maximum protein production rate
d = 1.0         # Protein degradation rate
n = 2.0         # Hill coefficient


def repressilator(t, P):
    P1, P2, P3 = P
    dP1_dt = -d * P1 + alpha / (1 + P3**n)
    dP2_dt = -d * P2 + alpha / (1 + P1**n)
    dP3_dt = -d * P3 + alpha / (1 + P2**n)
    return np.array([dP1_dt, dP2_dt, dP3_dt])

# Time range for simulation
t_start = 0
t_end = 100
t_points = np.linspace(t_start, t_end, 1000)
t_span = (0,100)
# Initial protein concentrations
P0 = [10, 0, 0]

# Runge-Kutta 4th-order method
def rk4_solver(f, t_span, y0, t_eval):
    t0, t_end = t_span
    t_values = np.array(t_eval)
    dt = t_values[1] - t_values[0]  # Assumes uniform spacing in t_eval
    y_values = [np.array(y0)]  # Store initial conditions

    y = np.array(y0, dtype=float)  # Ensure y is a numpy array (and not a list)
    for t in t_values[:-1]:
        # Compute RK4 increments, ensure k1, k2, k3, k4 are NumPy arrays
        k1 = f(t, y)
        k2 = f(t + dt / 2, y + dt * k1 / 2)
        k3 = f(t + dt / 2, y + dt * k2 / 2)
        k4 = f(t + dt, y + dt * k3)

        # Ensure that k1, k2, k3, k4 are NumPy arrays
        k1 = np.array(k1, dtype=float)
        k2 = np.array(k2, dtype=float)
        k3 = np.array(k3, dtype=float)
        k4 = np.array(k4, dtype=float)

        # Update the solution using the weighted average of the 4 increments
        y_next = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        y_values.append(y_next)
        y = y_next  # Update for the next step

    return t_values, np.array(y_values)






t, solution = rk4_solver(repressilator, t_span, P0, t_points)

# Extract protein concentrations
P1, P2, P3 = solution.T

# Plot the results
plt.figure(figsize=(12, 6))
plt.plot(t, P1, label='Protein P1', color='blue')
plt.plot(t, P2, label='Protein P2', color='orange')
plt.plot(t, P3, label='Protein P3', color='green')
plt.title('Repressilator Dynamics', fontsize=16)
plt.xlabel('Time', fontsize=14)
plt.ylabel('Protein Concentration', fontsize=14)
plt.legend(fontsize=12)
plt.grid()
plt.show()
