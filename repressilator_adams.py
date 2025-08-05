import numpy as np
import matplotlib.pyplot as plt

# Parameters for the repressilator
alpha = 50
beta = 5
n = 2
t_end = 100
dt = 0.1


def repressilator_rhs(P):
    P1, P2, P3 = P
    dP1 = alpha * (1 + beta / (1 + P3 ** n)) - P1
    dP2 = alpha * (1 + beta / (1 + P1 ** n)) - P2
    dP3 = alpha * (1 + beta / (1 + P2 ** n)) - P3
    return np.array([dP1, dP2, dP3])

def euler_method(rhs, y0, t0, dt):
    return y0 + dt * rhs(y0)

def adams_bashforth_solver(rhs, y0, t_end, dt):
    t_values = np.arange(0, t_end, dt)
    y_values = [y0]


    y1 = euler_method(rhs, y0, t_values[0], dt)
    y_values.append(y1)


    for t in t_values[2:]:
        f1 = rhs(y_values[-1])
        f2 = rhs(y_values[-2])

        #  update
        y_next = y_values[-1] + dt / 2 * (3 * f1 - f2)
        y_values.append(y_next)

    return t_values, np.array(y_values)


P0 = np.array([1.0, 2.0, 0.5])
t, P = adams_bashforth_solver(repressilator_rhs, P0, t_end, dt)



plt.figure(figsize=(10, 6))
plt.plot(t, P[:, 0], label="P1", color="blue")
plt.plot(t, P[:, 1], label="P2", color="orange")
plt.plot(t, P[:, 2], label="P3", color="green")
plt.xlabel("Time")
plt.ylabel("Protein Concentrations")
plt.title("Repressilator Dynamics using Multistep Method")
plt.legend()
plt.grid()
plt.show()
