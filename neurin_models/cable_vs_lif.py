import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ==========================================
# 1. Setup & Parameters
# ==========================================
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.3, palette="deep")

dt = 0.1          # Time step (ms)
T = 120.0         # Total time (ms)
time = np.arange(0, T, dt)
n_steps = len(time)

E_L = -70.0       # Resting potential (mV)
V_th = -50.0      # Spike threshold (mV)
V_reset = -70.0   # Reset potential (mV)
V_spike = 20.0    # Peak of spike for plotting
tau = 20.0        # Membrane time constant (ms)
R = 12.0          # Membrane resistance

# Stimulus: A massive sustained current pulse
I_ext = np.zeros(n_steps)
I_ext[int(20/dt):int(90/dt)] = 6.0  # Increased amplitude to force a cable spike

# ==========================================
# 2. Simulate Point Neuron (LIF)
# ==========================================
v_point = np.full(n_steps, E_L)

for i in range(1, n_steps):
    dv = (-(v_point[i-1] - E_L) + R * I_ext[i]) / tau * dt
    v_point[i] = v_point[i-1] + dv
    
    if v_point[i] >= V_th:
        v_point[i-1] = V_spike  
        v_point[i] = V_reset    

# ==========================================
# 3. Simulate Cable Theory (Multi-compartment)
# ==========================================
N_compartments = 4  # Reduced to simulate a shorter dendritic tree
g_axial = 8.0       # Increased to simulate a thicker dendrite (less internal resistance)

v_cable = np.full((N_compartments, n_steps), E_L)

# Multi-compartment models have more surface area and thus more total leak.
# We apply a scaling factor to the input so the cable can reach threshold 
# without ruining the Point Neuron's plot above it.
cable_current_multiplier = 1.8 

for i in range(1, n_steps):
    for j in range(N_compartments):
        dv = -(v_cable[j, i-1] - E_L)
        
        # Axial currents (from neighbors)
        if j > 0: 
            dv += g_axial * (v_cable[j-1, i-1] - v_cable[j, i-1])
        if j < N_compartments - 1: 
            dv += g_axial * (v_cable[j+1, i-1] - v_cable[j, i-1])
            
        # Inject boosted current ONLY at the distal dendrite
        if j == N_compartments - 1:
            dv += R * (I_ext[i] * cable_current_multiplier)
            
        v_cable[j, i] = v_cable[j, i-1] + (dv / tau) * dt
        
    # Check soma (compartment 0) for spike
    if v_cable[0, i] >= V_th:
        v_cable[0, i-1] = V_spike
        v_cable[0, i] = V_reset
# ==========================================
# 4. Plotting (Fixed Layout)
# ==========================================
fig = plt.figure(figsize=(5, 6), dpi=100, layout="constrained")
fig.patch.set_facecolor('#ffffff')

gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1.8, 1.8])

colors = sns.color_palette("deep")
color_stim = colors[7]       
color_point = colors[3]      
color_cable_soma = colors[0] 
color_cable_dend = colors[1] 

# Panel A: Stimulus
ax0 = fig.add_subplot(gs[0])
ax0.plot(time, I_ext, color=color_stim, lw=3)
ax0.set_title("Input Current (Massive pulse to distal dendrite)", fontweight='bold')
ax0.set_ylabel("Current (nA)")
ax0.set_xlim(0, 110)
ax0.set_ylim(-0.5, 6.0) # Adjusted for the new 5.0nA input
ax0.tick_params(axis='x', labelbottom=False)

# Panel B: Point Neuron
ax1 = fig.add_subplot(gs[1], sharex=ax0)
ax1.plot(time, v_point, color=color_point, lw=2.5, label="Point Neuron (LIF)")
ax1.axhline(V_th, color='gray', linestyle='--', alpha=0.8, label="Spike Threshold")
ax1.set_title("Level 1 Abstraction: The Point Neuron", fontweight='bold')
ax1.set_ylabel("Membrane\nPot. (mV)")
ax1.legend(loc="upper right", frameon=True, fontsize='medium')
ax1.set_ylim(-75, 30) 
ax1.tick_params(axis='x', labelbottom=False)
ax1.text(22, 5, "High-Frequency\nSpike Train!", color=color_point, fontweight='bold', fontsize=14)

# Panel C: Cable Theory
ax2 = fig.add_subplot(gs[2], sharex=ax0)
ax2.plot(time, v_cable[-1, :], color=color_cable_dend, lw=2, alpha=0.7, linestyle='--', label="Distal Dendrite (Input Site)")
ax2.plot(time, v_cable[0, :], color=color_cable_soma, lw=3, label="Soma (Output Site)")
ax2.axhline(V_th, color='gray', linestyle='--', alpha=0.8)
ax2.set_title("Level 2 Abstraction: Spatial Cable Theory", fontweight='bold')
ax2.set_ylabel("Membrane\nPot. (mV)")
ax2.set_xlabel("Time (ms)", fontweight='bold')
ax2.legend(loc="upper right", frameon=True, fontsize='medium') 
ax2.set_ylim(-75, 45) # Expanded to fit the massive distal depolarization
ax2.set_xlim(0, 110)
ax2.text(50, -45, "Soma filters the input,\nfiring a delayed, single spike.", color=color_cable_soma, fontweight='bold', fontsize=14)

sns.despine(fig=fig, bottom=False, left=False)

plt.savefig("neuromorphic_single_spike.png", bbox_inches='tight', dpi=300)
plt.show()