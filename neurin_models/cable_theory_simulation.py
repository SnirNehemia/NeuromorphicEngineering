import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ==========================================
# 1. Setup & Parameters (Optimized for Spatiotemporal Beauty)
# ==========================================
sns.set_theme(style="white", context="notebook", font_scale=1.2)

dt = 0.05         # Time step (ms): Reduced for smoother, higher-resolution curves
T = 160.0         # Total time (ms): Extended to show the return to rest
time = np.arange(0, T, dt)
n_steps = len(time)

# Biological Constants
E_L = -70.0       # Resting potential (mV)
V_th = -50.0      # Spike threshold (mV)
V_reset = -75.0   # Reset potential (mV): Dropped below resting to simulate realistic Afterhyperpolarization (AHP)
V_spike = 30.0    # Peak of spike (mV): Increased for better visual contrast on the heatmap
tau = 25.0        # Membrane time constant (ms): Slightly increased for a wider, more visible "wave"
R = 10.0          # Membrane resistance

# Cable Specifics
N_compartments = 10
g_axial = 25.0     # The "Sweet Spot": High enough to let the signal reach the soma, low enough to show a distinct delay

# Stimulus: A smooth, centered pulse
I_ext = np.zeros(n_steps)
I_ext[int(30/dt):int(120/dt)] = 5.0  # Injects 5.0 nA between 30ms and 120ms

# ==========================================
# 2. Simulate Spatiotemporal Cable Dynamics (Spatial Summation)
# ==========================================
v_cable = np.full((N_compartments, n_steps), E_L)

# We use a smaller multiplier, but apply it to multiple compartments
synaptic_weight = 1.5 

for i in range(1, n_steps):
    for j in range(N_compartments):
        dv = -(v_cable[j, i-1] - E_L)
        
        # Axial currents (flowing left and right)
        if j > 0: 
            dv += g_axial * (v_cable[j-1, i-1] - v_cable[j, i-1])
        if j < N_compartments - 1: 
            dv += g_axial * (v_cable[j+1, i-1] - v_cable[j, i-1])
            
        # SPATIAL SUMMATION: 
        # Inject current into the outer half of the dendrite (e.g., compartments 5 through 9)
        # This simulates multiple synapses firing simultaneously.
        if j >= N_compartments // 2:
            dv += R * (I_ext[i] * synaptic_weight)
            
        v_cable[j, i] = v_cable[j, i-1] + (dv / tau) * dt
        
    # Spike Generation ONLY at the Soma (compartment 0)
    if v_cable[0, i] >= V_th:
        v_cable[0, i-1] = V_spike  
        v_cable[0, i] = V_reset

        
# ==========================================
# 3. Plotting the Spatiotemporal Dynamics
# ==========================================
fig = plt.figure(figsize=(5, 10), dpi=50, layout="constrained")
fig.patch.set_facecolor('#ffffff')

gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 2.5])

# Panel A: Stimulus
ax0 = fig.add_subplot(gs[0])
ax0.plot(time, I_ext, color='#495057', lw=3)
ax0.set_title("1. Input Stimulus (Sustained pulse to distal dendrite)", fontweight='bold', loc='left')
ax0.set_ylabel("Current (nA)")
ax0.set_xlim(0, T)
ax0.set_ylim(-0.5, 6.0)
ax0.tick_params(axis='x', labelbottom=False)
sns.despine(ax=ax0, bottom=True)

# Panel B: Multi-trace Voltage Plot
ax1 = fig.add_subplot(gs[1], sharex=ax0)
colors = plt.cm.coolwarm(np.linspace(0.9, 0.1, N_compartments))

for j in reversed(range(N_compartments)):
    label = "Distal Input" if j == N_compartments - 1 else ("Soma (Spiking)" if j == 0 else None)
    lw = 3 if label else 1.5
    alpha = 1.0 if label else 0.6
    ax1.plot(time, v_cable[j, :], color=colors[j], lw=lw, alpha=alpha, label=label)

ax1.axhline(V_th, color='gray', linestyle='--', alpha=0.8, label="Threshold")
ax1.set_title("2. Voltage Decay & Spiking Over Time", fontweight='bold', loc='left')
ax1.set_ylabel("Membrane\nPot. (mV)")
ax1.legend(loc="upper right", frameon=True)
ax1.set_ylim(-75, 25) # Expanded to fit the +20mV spikes
ax1.tick_params(axis='x', labelbottom=False)
sns.despine(ax=ax1, bottom=True)

# Panel C: Spatiotemporal Heatmap
ax2 = fig.add_subplot(gs[2], sharex=ax0)
# vmin and vmax set so the spike (+20) appears as a distinct bright flash
im = ax2.imshow(v_cable, aspect='auto', cmap='magma', origin='lower',
                extent=[0, T, 0, N_compartments - 1], vmin=-70, vmax=20)

ax2.set_title("3. Spatiotemporal Heatmap: Traveling Wave & Soma Spikes", fontweight='bold', loc='left')
ax2.set_ylabel("Compartment\n(0 = Soma, 14 = Distal)")
ax2.set_xlabel("Time (ms)", fontweight='bold')
ax2.set_xlim(0, T)

cbar = fig.colorbar(im, ax=ax2, pad=0.02, aspect=15)
cbar.set_label('Voltage (mV)', rotation=270, labelpad=20)

plt.savefig("spatiotemporal_spiking.png", bbox_inches='tight', dpi=300)
plt.show()