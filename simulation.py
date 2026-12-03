import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
           

# --- Physical Constants & Parameters ---
G = 6.67430e-11         # N m^2 / kg^2
M = 5.972e24            # kg (Earth mass)
R_E = 6.371e6           # m (Earth radius)
m_sat = 1000.0          # kg (Satellite mass)
h = 10.0                        # time step (s)

mu = G * M              # Standard gravitational parameter

def run_satellite_simulation(vx0, vy0, x0, y0, h, duration):
    # State vector Y = [x, y, vx, vy]
    Y = np.array([x0, y0, vx0, vy0], dtype=float)
    
    t_list = [0.0]
    traj_x = [Y[0]]
    traj_y = [Y[1]]
    vx_list = [Y[2]]
    vy_list = [Y[3]]
    
    t = 0.0
    steps = int(duration / h)
    
    def derivatives(state):
        x, y, vx, vy = state
        r = np.sqrt(x**2 + y**2)
        ax = -mu * x / (r**3)
        ay = -mu * y / (r**3)
        return np.array([vx, vy, ax, ay])

    # RK4 Integration Loop
    for _ in range(steps):
        # Check for Earth surface impact
        r_current = np.sqrt(Y[0]**2 + Y[1]**2)
        if r_current <= R_E:
            print(f"Warning: Satellite impacted Earth at t = {t/3600:.2f} hours!")
            break
            
        k1 = derivatives(Y)
        k2 = derivatives(Y + 0.5 * h * k1)
        k3 = derivatives(Y + 0.5 * h * k2)
        k4 = derivatives(Y + h * k3)
        
        Y += (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        t += h
        
        t_list.append(t)
        traj_x.append(Y[0])
        traj_y.append(Y[1])
        vx_list.append(Y[2])
        vy_list.append(Y[3])
        
    return np.array(t_list), np.array(traj_x), np.array(traj_y), np.array(vx_list), np.array(vy_list)



duration_24h = 24 * 3600.0
h_default = 10.0
x_init = 6.871e6
y_init = 0.0
vx_init = 0.0
vy_init = 8000.0

t, x, y, vx, vy = run_satellite_simulation(vx_init, vy_init, x_init, y_init, h_default, duration_24h)

#energy calculations

r = np.sqrt(x**2 + y**2)
v = np.sqrt(vx**2 + vy**2)
K = 0.5 * m_sat * v**2
U = -mu * m_sat / r
E = K + U
L_z = m_sat * (x * vy - y * vx)

r_min = np.min(r)
r_max = np.max(r)
eccentricity = (r_max - r_min) / (r_max + r_min)
v_min = np.min(v)
v_max = np.max(v)

i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
t_cross = t[i] - y[i] * (t[i+1] - t[i]) / (y[i+1] - y[i])
T_num = np.mean(np.diff(np.concatenate(([0.0], t_cross))))
a = -mu * m_sat / (2 * E[0])
T_kepler = 2 * np.pi * np.sqrt(a**3 / mu)

print("===  ORBITAL CHARACTERISTICS (v_y = 8000 m/s) ===")
print(f"Perigee distance (r_min): {r_min / 1e3:.3f} km")
print(f"Apogee distance (r_max):  {r_max / 1e3:.3f} km")
print(f"Period (numerical):       {T_num:.2f} s")
print(f"Period (Kepler):          {T_kepler:.2f} s")
print(f"Minimum speed:            {v_min:.3f} m/s")
print(f"Maximum speed:            {v_max:.3f} m/s")
print(f"Orbital Eccentricity (e): {eccentricity:.5f}\n")

def f(Y):
    x, y, vx, vy = Y
    r3 = np.hypot(x, y)**3
    return np.array([vx, vy, -mu*x/r3, -mu*y/r3])

# 1. Solve the orbit first (RK4), here for about 3 orbits
Y = np.array([6.871e6, 0.0, 0.0, 8000.0])
states = [Y]
for _ in range(int(86400 / h)):
    k1 = f(Y)
    k2 = f(Y + h*k1/2)
    k3 = f(Y + h*k2/2)
    k4 = f(Y + h*k3)
    Y = Y + h*(k1 + 2*k2 + 2*k3 + k4)/6
    states.append(Y)
    if np.hypot(Y[0], Y[1]) <= R_E:
        break
    
states = np.array(states)
x, y = states[:, 0]/1e3, states[:, 1]/1e3          # km
v = np.hypot(states[:, 2], states[:, 3])/1e3       # km/s


# 2. Set up the figure
fig, ax = plt.subplots(1,3, figsize=(7, 7))
ax[0].add_patch(plt.Circle((0, 0), R_E/1e3, color='lightblue'))
pad = 1000
ax[0].set_xlim(x.min() - pad, x.max() + pad)
ax[0].set_ylim(y.min() - pad, y.max() + pad)
ax[0].set_aspect('equal')
ax[0].set_xlabel('x (km)')
ax[0].set_ylabel('y (km)')
ax[0].grid(True)
ax[0].set_title('Satellite Orbit')

ax[1].plot(t/3600, K / 1e9, 'g-')  # Plot kinetic energy (GJ)
ax[1].plot(t/3600, U / 1e9, 'r-')  # Plot potential energy (GJ)
ax[1].plot(t/3600, E / 1e9, 'b-')  # Plot total energy (GJ)
ax[1].legend(['Kinetic Energy', 'Potential Energy', 'Total Energy'])
ax[1].set_xlabel('Time (h)')
ax[1].set_title('Energy Evolution')
ax[1].grid(True)
marker1 = ax[1].axvline(0, color='k', lw=1)         # shows current time

ax[2].plot(t/3600, L_z, 'b-') # Plot angular momentum
ax[2].legend(['Angular momentum'])
ax[2].set_xlabel('Time(h)')
ax[2].set_title('Angular Momentum Evolution')
ax[2].grid(True)
marker2 = ax[2].axvline(0, color='k', lw=1)         # shows current time


trail, = ax[0].plot([], [], 'b--', lw=1)
sat,   = ax[0].plot([], [], 'ro', ms=8)
info = ax[0].text(0.02, 0.97, '', transform=ax[0].transAxes, va='top')


# 3. Update the picture for each frame
skip = 20   #steps per frame

def update(i):
    trail.set_data(x[:i+1], y[:i+1])
    sat.set_data([x[i]], [y[i]])
    alt = np.hypot(x[i], y[i]) - R_E/1e3
    marker1.set_xdata([t[i]/3600])
    marker2.set_xdata([t[i]/3600])
    info.set_text(f't = {i*h/3600:.2f} h\naltitude = {alt:.0f} km\nspeed = {v[i]:.2f} km/s')
    return trail, sat, info, marker1, marker2

ani = FuncAnimation(fig, update, frames=range(0, len(x), skip), interval=20, blit=True)
ani.save('orbit1.gif', writer='pillow', fps=30)

plt.tight_layout()
plt.grid(True)
plt.show()

