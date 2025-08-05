import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt


alpha = 50
beta = 5
n = 2
t_end = 100
dt = 0.01


#
def repressilator_rhs(P):
    P1, P2, P3 = P
    dP1 = alpha * (1 + beta / (1 + P3 ** n)) - P1
    dP2 = alpha * (1 + beta / (1 + P1 ** n)) - P2
    dP3 = alpha * (1 + beta / (1 + P2 ** n)) - P3
    return np.array([dP1, dP2, dP3])


# 2-stage DIRK Butcher tableau
gamma = 1 - 1 / np.sqrt(2)
A = np.array([[gamma, 0], [1 - gamma, gamma]])
b = np.array([1 / 2, 1 / 2])
c = np.array([gamma, 1])


# DIRK solver
def dirk_solver(rhs, y0, t_end, dt):
    t_values = np.arange(0, t_end, dt)
    y_values = [y0]

    for t in t_values[:-1]:
        y_n = y_values[-1]
        stages = np.zeros((len(b), len(y0)))

        for i in range(len(b)):
            def stage_equation(Yi):
                rhs_sum = sum(A[i, j] * rhs(stages[j]) for j in range(i))
                return Yi - y_n - dt * rhs(y_n + rhs_sum)

            sol = root(stage_equation, y_n)
            stages[i] = sol.x


        y_next = y_n + dt * sum(b[i] * rhs(stages[i]) for i in range(len(b)))
        y_values.append(y_next)

    return t_values, np.array(y_values)



P0 = np.array([1.0, 2.0, 0.5])


t, P = dirk_solver(repressilator_rhs, P0, t_end, dt)


plt.figure(figsize=(10, 6))
plt.plot(t, P[:, 0], label="P1", color="blue")
plt.plot(t, P[:, 1], label="P2", color="orange")
plt.plot(t, P[:, 2], label="P3", color="green")
plt.xlabel("Time")
plt.ylabel("Protein Concentrations")
plt.title("Repressilator Dynamics")
plt.legend()
plt.grid()
plt.show()
