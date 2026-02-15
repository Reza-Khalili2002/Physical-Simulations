import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

length = 200
time = 100000


def mean(x):
    tot = 0
    for i in range(len(x)):
        tot += x[i]
    avg = tot / len(x)
    return avg


def w(x):
    xx = []
    for i in range(len(x)):
        xx.append(x[i] ** 2)

    w = np.sqrt(mean(xx) - (mean(x) ** 2))
    return w


def rand_deposition(length, time):
    x = []
    y = []
    h = [0] * length
    color = []

    for i in range(time):

        n = np.random.randint(0, length)
        h[n] += 1
        x.append(n)
        y.append(h[n])

        if i <= (time / 4):
            color.append('black')
        elif i <= (time / 2):
            color.append('red')
        elif i <= (3 * time / 4):
            color.append('orange')
        else:
            color.append('yellow')

    return x, y, h, color


x, y, h, color = rand_deposition(length, time)

plt.figure(figsize=(10, 5))
plt.title(f"Random Deposition - number of particles {time}")
plt.xlabel('Length')
plt.ylabel('Height')
plt.scatter(x, y, marker='s', color=color, s=1.95)
plt.show()

t = 5
log_w = []
log_t = []

while t <= time:
    hh = rand_deposition(length, t)[2]
    log_t.append(np.log(t))
    log_w.append(np.log(w(hh)))
    t *= 2

plt.scatter(log_t, log_w, s=2)

x = np.array(log_t)
y = np.array(log_w)

slope, intercept, r_value, p_value, std_err = linregress(x, y)
y_pred = slope * x + intercept
plt.scatter(x, y, color='black', label='Data points', s=5)
plt.plot(x, y_pred, color='red', label=f'Regression line: y = {slope:.3f}x + {intercept:.3f}')
plt.title("log(w)-log(t)")
plt.xlabel('log(t)')
plt.ylabel('log(w)')
plt.legend()
plt.show()
