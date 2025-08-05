import numpy as np
import matplotlib.pyplot as plt


def repressilator(t, y, alpha, beta):

    X1, X2, X3 = y
    dX1_dt = alpha / (1 + X3**beta) - X1
    dX2_dt = alpha / (1 + X1**beta) - X2
    dX3_dt = alpha / (1 + X2**beta) - X3
    return np.array([dX1_dt, dX2_dt, dX3_dt])


def rk4_adaptive_step(fun, t0, y0, t_end, h0, alpha, beta, tol=1e-5):
    t = t0
    y = np.array(y0)
    h = h0
    t_values = [t]
    y_values = [y]

    while t < t_end:
        if t + h > t_end:
            h = t_end - t


        k1 = h * fun(t, y, alpha, beta)
        k2 = h * fun(t + h / 2, y + k1 / 2, alpha, beta)
        k3 = h * fun(t + h / 2, y + k2 / 2, alpha, beta)
        k4 = h * fun(t + h, y + k3, alpha, beta)

        y_rk4 = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


        h_half = h / 2
        k1_half = h_half * fun(t, y, alpha, beta)
        k2_half = h_half * fun(t + h_half / 2, y + k1_half / 2, alpha, beta)
        k3_half = h_half * fun(t + h_half / 2, y + k2_half / 2, alpha, beta)
        k4_half = h_half * fun(t + h_half, y + k3_half, alpha, beta)

        y_half_step = y + (k1_half + 2 * k2_half + 2 * k3_half + k4_half) / 6

        k1_half2 = h_half * fun(t + h_half, y_half_step, alpha, beta)
        k2_half2 = h_half * fun(t + 3 * h_half / 2, y_half_step + k1_half2 / 2, alpha, beta)
        k3_half2 = h_half * fun(t + 3 * h_half / 2, y_half_step + k2_half2 / 2, alpha, beta)
        k4_half2 = h_half * fun(t + h, y_half_step + k3_half2, alpha, beta)

        y_two_half_steps = y_half_step + (k1_half2 + 2 * k2_half2 + 2 * k3_half2 + k4_half2) / 6


        error = np.linalg.norm(y_two_half_steps - y_rk4, ord=np.inf)


        if error > tol:
            h = h * 0.9 * (tol / error)**0.25
            continue
        else:
            h = h * 0.9 * (tol / error)**0.2

        t += h
        y = y_two_half_steps
        t_values.append(t)
        y_values.append(y)

    return np.array(t_values), np.array(y_values)


alpha = 10  # Transcription rate
beta = 2    # Hill coefficient
y0 = [1.0, 0.0, 0.0]  # Initial protein concentrations
t0 = 0
t_end = 50
h0 = 0.1


t_values, y_values = rk4_adaptive_step(repressilator, t0, y0, t_end, h0, alpha, beta)


plt.figure(figsize=(10, 6))
plt.plot(t_values, y_values[:, 0], label='P1')
plt.plot(t_values, y_values[:, 1], label='P2')
plt.plot(t_values, y_values[:, 2], label='P3')
plt.xlabel('Time')
plt.ylabel('Concentration')
plt.title('Repressilator Dynamics with Adaptive step size RK4)')
plt.legend()
plt.grid()
plt.show()
