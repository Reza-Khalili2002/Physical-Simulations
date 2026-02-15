import numpy as np
import matplotlib.pyplot as plt

##################################
# Parameters
##################################
itr = 10**6
h = 1e-4

sigma = 10.0
rho = 25.0
beta = 8.0 / 3.0

##################################
# Allocate arrays
##################################
x = np.zeros(itr + 1)
y = np.zeros(itr + 1)
z = np.zeros(itr + 1)

##################################
# Initial parameters
##################################
x[0], y[0], z[0] = 1.0, 0.0, 0.0

##################################
# Lorenz equations
##################################

"""
dx/dt = sigma(y-x) = f
dy/dt = x(rho-z)-y = g
dz/dt = xy-beta(z) = h
"""

def lorenz(x, y, z):
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return dx, dy, dz

##################################
# Runge–Kutta Integration
##################################
for i in range(itr):
    k1x, k1y, k1z = lorenz(x[i], y[i], z[i])
    k2x, k2y, k2z = lorenz(
        x[i] + 0.5 * h * k1x,
        y[i] + 0.5 * h * k1y,
        z[i] + 0.5 * h * k1z
    )
    k3x, k3y, k3z = lorenz(
        x[i] + 0.5 * h * k2x,
        y[i] + 0.5 * h * k2y,
        z[i] + 0.5 * h * k2z
    )
    k4x, k4y, k4z = lorenz(
        x[i] + h * k3x,
        y[i] + h * k3y,
        z[i] + h * k3z
    )

    x[i+1] = x[i] + (h / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
    y[i+1] = y[i] + (h / 6.0) * (k1y + 2*k2y + 2*k3y + k4y)
    z[i+1] = z[i] + (h / 6.0) * (k1z + 2*k2z + 2*k3z + k4z)

print(f"x={x[-1]:.6f}\ny={y[-1]:.6f}\nz={z[-1]:.6f}")

##################################
# Plots
##################################
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot(x, y, z, color='black', linewidth=0.3)
ax.set_title("Lorenz Attractor")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
plt.show()

t = np.linspace(0, itr*h, itr+1)

plt.plot(t, x, linewidth=0.4, color='black')
plt.xlabel("Time")
plt.ylabel("X")
plt.show()

plt.plot(t, y, linewidth=0.4, color='black')
plt.xlabel("Time")
plt.ylabel("Y")
plt.show()

plt.plot(t, z, linewidth=0.4, color='black')
plt.xlabel("Time")
plt.ylabel("Z")
plt.show()

plt.plot(x, y, linewidth=0.4, color='black')
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

plt.plot(y, z, linewidth=0.4, color='black')
plt.xlabel("Y")
plt.ylabel("Z")
plt.show()

plt.plot(x, z, linewidth=0.4, color='black')
plt.xlabel("X")
plt.ylabel("Z")
plt.show()
