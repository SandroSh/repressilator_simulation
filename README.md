# Repressilator Simulation

This project simulates the dynamics of a repressilator — a synthetic genetic oscillator — using various numerical integration methods for solving systems of ordinary differential equations (ODEs).

---

## Project Structure

| File Name                      | Description                                                     |
|-------------------------------|-----------------------------------------------------------------|
| `repressilator_rk4.py`        | Adaptive RK4 method with dynamic step size                      |
| `repressilator_ab2.py`        | Adams-Bashforth 2-step multistep solver                         |
| `repressilator_fixed_rk4.py`  | Fixed-step RK4 implementation with uniform time steps           |
| `repressilator_dirk.py`       | DIRK (Diagonally Implicit Runge-Kutta) 2-stage solver           |

---

## 1. Adaptive RK4 Method (`repressilator_rk4.py`)

This script uses a classical RK4 solver with adaptive step size for efficient and accurate integration.

**Highlights:**

- Dynamically adjusts step size to control local error
- Suitable for stiff and non-stiff systems
- Produces smooth oscillatory solutions

### Example:

```bash
python repressilator_rk4.py
