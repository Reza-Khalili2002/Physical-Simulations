import numpy as np
import matplotlib.pyplot as plt

################################
# Parameters
################################
itr = 10**6
h = 1e-4

rho = 25.0
beta = 8.0 / 3.0
sigma = 10.0

################################
# Poincaré time period
################################
Tx = 0.3359

################################
# Initial conditions
################################
x0, y0, z0 = 1.0, 0.0, 0.0

################################
# Preallocate arrays
################################
x = np.empty(itr + 1)
y = np.empty(itr + 1)
z = np.empty(itr + 1)

x[0], y[0], z[0] = x0, y0, z0

################################
# Lorenz System
################################
for i in range(itr):
    k1x = sigma * (y[i] - x[i])
    k1y = x[i] * (rho - z[i]) - y[i]
    k1z = x[i] * y[i] - beta * z[i]

    x1 = x[i] + 0.5 * h * k1x
    y1 = y[i] + 0.5 * h * k1y
    z1 = z[i] + 0.5 * h * k1z

    k2x = sigma * (y1 - x1)
    k2y = x1 * (rho - z1) - y1
    k2z = x1 * y1 - beta * z1

    x2 = x[i] + 0.5 * h * k2x
    y2 = y[i] + 0.5 * h * k2y
    z2 = z[i] + 0.5 * h * k2z

    k3x = sigma * (y2 - x2)
    k3y = x2 * (rho - z2) - y2
    k3z = x2 * y2 - beta * z2

    x3 = x[i] + h * k3x
    y3 = y[i] + h * k3y
    z3 = z[i] + h * k3z

    k4x = sigma * (y3 - x3)
    k4y = x3 * (rho - z3) - y3
    k4z = x3 * y3 - beta * z3

    x[i+1] = x[i] + (h / 6) * (k1x + 2*k2x + 2*k3x + k4x)
    y[i+1] = y[i] + (h / 6) * (k1y + 2*k2y + 2*k3y + k4y)
    z[i+1] = z[i] + (h / 6) * (k1z + 2*k2z + 2*k3z + k4z)

################################
# Poincaré Section
################################
T_end = itr * h
n = int(T_end / Tx)

indices = np.round(np.arange(n) * Tx / h).astype(int)
indices = indices[indices <= itr]

X_p = x[indices]
Y_p = y[indices]
Z_p = z[indices]

print("Total Poincaré points:", len(indices))

################################
# Plots
################################

# 3D Attractor
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot(x, y, z, color='black', linewidth=0.3)
ax.set_title("Lorenz Attractor")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()

# 3D Poincaré Section
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot(X_p, Y_p, Z_p, '.', color='black', markersize=2)
ax.set_title("Lorenz Attractor - Poincaré Section (Time)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()

# 2D Poincaré Section
plt.plot(X_p, Y_p, '.', markersize=2, color='black')
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

plt.plot(Y_p, Z_p, '.', markersize=2, color='black')
plt.xlabel("Y")
plt.ylabel("Z")
plt.show()

plt.plot(X_p, Z_p, '.', markersize=2, color='black')
plt.xlabel("X")
plt.ylabel("Z")
plt.show()
