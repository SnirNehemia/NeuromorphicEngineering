import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ==========================================
# 1. Setup & Parameters
# ==========================================
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.2)

dt = 0.1          
T = 150.0         
time = np.arange(0, T, dt)
n_steps = len(time)

E_L = -70.0       
V_th = -50.0      
V_reset = -75.0   
V_spike = 20.0    
tau_m = 20.0      
R = 12.0          

# ==========================================
# 2. Input Models: Artificial vs Biological
# ==========================================

# Model A: Artificial Lab Injection (Square Pulse)
I_square = np.zeros(n_steps)
I_square[int(20/dt):int(100/dt)] = 2.2  

# Model B: Biological Synaptic Input (Spike Train)
I_synaptic = np.zeros(n_steps)
spike_times = [20, 35, 50, 65, 80, 95] # A burst of presynaptic spikes
tau_syn = 5.0      # Synaptic decay time (ms)
syn_weight = 3.5   # Strength of each spike

# Generate the exponential decay for each spike
for t_spike in spike_times:
    spike_idx = int(t_spike / dt)
    t_decay = time[spike_idx:] - t_spike
    I_synaptic[spike_idx:] += syn_weight * np.exp(-t_decay / tau_syn)

# ==========================================
# 3. Simulate Neurons
# ==========================================
def simulate_neuron(I_input):
    v = np.full(n_steps, E_L)
    for i in range(1, n_steps):
        dv = (-(v[i-1] - E_L) + R * I_input[i]) / tau_m * dt
        v[i] = v[i-1] + dv
        
        if v[i] >= V_th:
            v[i-1] = V_spike  
            v[i] = V_reset    
    return v

v_square = simulate_neuron(I_square)
v_synaptic = simulate_neuron(I_synaptic)

# ==========================================
# 4. Plotting
# ==========================================
fig = plt.figure(figsize=(5, 5), dpi=50, layout="constrained")
fig.patch.set_facecolor('#ffffff')

gs = gridspec.GridSpec(4, 1, height_ratios=[1, 2, 1, 2])

# Colors
color_square = '#495057'
color_syn = '#2a9d8f'
color_v_sq = '#e76f51'
color_v_syn = '#264653'

# Panel 1: Artificial Current
ax0 = fig.add_subplot(gs[0])
ax0.plot(time, I_square, color=color_square, lw=2.5)
ax0.set_title("Artificial: Continuous Current Injection", fontweight='bold')
ax0.set_ylabel("Current\n(nA)")
ax0.set_ylim(-0.5, 5.0)
ax0.tick_params(axis='x', labelbottom=False)

# Panel 2: Artificial Voltage Response
ax1 = fig.add_subplot(gs[1], sharex=ax0)
ax1.plot(time, v_square, color=color_v_sq, lw=2.5)
ax1.axhline(V_th, color='gray', linestyle='--', alpha=0.8)
ax1.set_ylabel("Membrane\nPot. (mV)")
ax1.set_ylim(-80, 25)
ax1.tick_params(axis='x', labelbottom=False)
ax1.text(25, -30, "Smooth, continuous charging", color=color_v_sq, fontsize=12, fontweight='bold')

# Panel 3: Biological Synaptic Current
ax2 = fig.add_subplot(gs[2], sharex=ax0)
# Mark the incoming spikes as vertical ticks at the top
for t in spike_times:
    ax2.axvline(t, ymin=0.8, ymax=1.0, color='red', lw=1.5, alpha=0.6)
ax2.plot(time, I_synaptic, color=color_syn, lw=2.5)
ax2.set_title("Biological: Discrete Presynaptic Spikes", fontweight='bold')
ax2.set_ylabel("Current\n(nA)")
ax2.set_ylim(-0.5, 5.0)
ax2.tick_params(axis='x', labelbottom=False)

# Panel 4: Biological Voltage Response (Temporal Summation)
ax3 = fig.add_subplot(gs[3], sharex=ax0)
ax3.plot(time, v_synaptic, color=color_v_syn, lw=2.5)
ax3.axhline(V_th, color='gray', linestyle='--', alpha=0.8, label="Spike Threshold")
ax3.set_ylabel("Membrane\nPot. (mV)")
ax3.set_xlabel("Time (ms)", fontweight='bold')
ax3.set_ylim(-80, 25)
ax3.legend(loc="upper left")
ax3.text(25, -30, "The 'Staircase': Temporal Summation", color=color_v_syn, fontsize=12, fontweight='bold')

sns.despine(fig=fig, bottom=False, left=False)
plt.savefig("temporal_summation.png", bbox_inches='tight', dpi=300)
plt.show()