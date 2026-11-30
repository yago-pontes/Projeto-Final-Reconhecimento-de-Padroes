import numpy as np

# PICP — Prediction Interval Coverage Probability
def picp(y, intervalos):
    y = np.asarray(y)
    L = np.asarray(intervalos[0])
    U = np.asarray(intervalos[1])

    return np.mean((y >= L) & (y <= U))


# ACE — Average Coverage Error
def ace(y, intervalos, alpha=0.05):
    return abs(picp(y, intervalos) - (1 - alpha))


# MPIW — Mean Prediction Interval Width
def mpiw(intervalos):
    L = np.asarray(intervalos[0])
    U = np.asarray(intervalos[1])

    return np.mean(U - L)


# PINAW — Prediction Interval Normalized Average Width
def pinaw(y, intervalos):
    R = np.max(y) - np.min(y)

    if R == 0:
        return np.nan

    return mpiw(intervalos) / R
