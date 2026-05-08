import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ==========================================
# 1. Setup & Parameters (Matched to Cable Model)
# ==========================================
sns.set_theme(style="white", context="notebook", font_scale=1.2)

dt = 0.05         
T = 160.0         
time = np.arange(0, T, dt)
n_steps = len(time)

# Biological Constants
E_L = -70.0       
V_th = -50.0      
V_reset = -75.0   
V_spike = 30.0    
tau = 25.0        
R = 10.0          

# Stimulus: Matched smooth, centered pulse
I_ext = np.zeros(n_steps)
I_ext[int(30/dt):int(120/dt)] = 5.0  

# ==========================================
# 2. Simulate Point Neuron (LIF)
# ==========================================
# Instead of a matrix, a point neuron is just a 1D array
v_point = np.full(n_steps, E_L)

for i in range(1, n_steps):
    # Standard LIF equation (no axial leak!)
    dv = (-(v_point[i-1] - E_L) + R * I_ext[i]) / tau * dt
    v_point[i] = v_point[i-1] + dv
    
    if v_point[i] >= V_th:
        v_point[i-1] = V_spike  
        v_point[i] = V_reset    

# To plot it as a heatmap, we reshape it into a 1-row matrix (1 x n_steps)
v_heatmap_matrix = v_point.reshape(1, -1)

# ==========================================
# 3. Plotting the 1D Dynamics
# ==========================================
fig = plt.figure(figsize=(5, 10), dpi=50, layout="constrained")
fig.patch.set_facecolor('#ffffff')

gs = gridspec.GridSpec(3, 1, height_ratios=[1, 2, 2.5])

# Panel A: Stimulus
ax0 = fig.add_subplot(gs[0])
ax0.plot(time, I_ext, color='#495057', lw=3)
ax0.set_title("1. Input Stimulus (Sustained pulse)", fontweight='bold', loc='left')
ax0.set_ylabel("Current (nA)")
ax0.set_xlim(0, T)
ax0.set_ylim(-0.5, 6.0)
ax0.tick_params(axis='x', labelbottom=False)
sns.despine(ax=ax0, bottom=True)

# Panel B: Voltage Plot
ax1 = fig.add_subplot(gs[1], sharex=ax0)
ax1.plot(time, v_point, color='#d62828', lw=3, label="Point Neuron")
ax1.axhline(V_th, color='gray', linestyle='--', alpha=0.8, label="Threshold")
ax1.set_title("2. Voltage Over Time (Uniform)", fontweight='bold', loc='left')
ax1.set_ylabel("Membrane\nPot. (mV)")
ax1.legend(loc="upper right", frameon=True)
ax1.set_ylim(-75, 25) 
ax1.tick_params(axis='x', labelbottom=False)
sns.despine(ax=ax1, bottom=True)

# Panel C: "Spatiotemporal" Heatmap
ax2 = fig.add_subplot(gs[2], sharex=ax0)
# We plot the 1-row matrix. It will stretch to fill the vertical space.
im = ax2.imshow(v_heatmap_matrix, aspect='auto', cmap='magma', origin='lower',
                extent=[0, T, 0, 1], vmin=-70, vmax=20)

ax2.set_title("3. 'Spatiotemporal' Heatmap: Zero Dimensions", fontweight='bold', loc='left')
ax2.set_ylabel("Compartment\n(Single Point)")
ax2.set_xlabel("Time (ms)", fontweight='bold')
ax2.set_xlim(0, T)
ax2.set_yticks([]) # Hide y-ticks since there are no multiple compartments

cbar = fig.colorbar(im, ax=ax2, pad=0.02, aspect=15)
cbar.set_label('Voltage (mV)', rotation=270, labelpad=20)

# Add text to emphasize the abstraction
ax2.text(T/2, 0.5, "Whole neuron charges simultaneously\n(No spatial delay)", 
         color='white', fontsize=16, fontweight='bold', ha='center', va='center', alpha=0.9)

plt.savefig("point_neuron_heatmap.png", bbox_inches='tight', dpi=300)
plt.show()