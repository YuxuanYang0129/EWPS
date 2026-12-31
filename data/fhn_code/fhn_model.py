"""Globally coupled FitzHugh-Nagumo network of 101 units (Materials and Methods).

dx_i/dt = x_i (a - x_i)(x_i - 1) - y_i + k sum_j (x_j - x_i),   dy_i/dt = b_i x_i - c y_i
A state is a vector (x_1..x_101, y_1..y_101); an ensemble has shape (members, 202).
"""
import numpy as np

N = 101
A, C, K = -0.02651, 0.02, 0.00128
B = np.linspace(0.006, 0.014, N)
CHANNEL_STD = np.array([0.0989144816994667, 0.016598975285887718])     # climatological std of x and y
STEP = 0.1                                                             # RK4 step (t.u.)


def tendency(state, a=A, b=B, c=C, k=K):
    """Right-hand side for an ensemble; parameters may be arrays of shape (members, 1), b also (members, 101)."""
    x, y = state[:, :N], state[:, N:]
    coupling = k * (np.sum(x, axis=1, keepdims=True) - N * x)
    return np.concatenate((x * (a - x) * (x - 1.0) - y + coupling, b * x - c * y), axis=1)


def integrate(state, duration, **parameters):
    """Fourth-order Runge-Kutta integration of an ensemble over `duration` t.u."""
    h = STEP
    for _ in range(int(round(duration / h))):
        k1 = tendency(state, **parameters)
        k2 = tendency(state + 0.5 * h * k1, **parameters)
        k3 = tendency(state + 0.5 * h * k2, **parameters)
        k4 = tendency(state + h * k3, **parameters)
        state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return state
