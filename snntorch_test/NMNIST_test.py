import torch
import torch.nn as nn
import snntorch as snn
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

import tonic
import tonic.transforms as transforms
from torch.utils.data import DataLoader

# ==========================================
# 1. Hyperparameters & Dummy Data Setup
# ==========================================
num_steps = 25 # 50       # Time steps for the SNN / Event stream
batch_size = 1
# N-MNIST dimensions: 2 polarities * 34 width * 34 height
input_size = 2 * 34 * 34  # 2312 neurons
hidden_size = 100
num_classes = 10
beta = 0.9           # LIF membrane decay

# 1. Transform: Bin the continuous events into 50 discrete time steps
sensor_size = tonic.datasets.NMNIST.sensor_size # N-MNIST is (34, 34, 2)
transform = transforms.ToFrame(sensor_size=sensor_size, n_time_bins=num_steps)

# 2. Download and load the dataset
# (This will take a few minutes the first time to download the ~1GB dataset)
trainset = tonic.datasets.NMNIST(save_to='./data', train=True, transform=transform)
trainloader = DataLoader(trainset, batch_size=1, shuffle=True) 

# Fetch a single real sample for our visualization
snn_input, label = next(iter(trainloader))
snn_input = snn_input.float() # Shape: [Batch, Time, Polarity, X, Y]

# For the ANN, we simulate accumulating the events into a single dense frame
ann_input = snn_input.sum(dim=0) / num_steps 

# ==========================================
# 2. Network Architectures
# ==========================================
class DenseANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        # We explicitly return the hidden state for visualization
        hidden = self.relu(self.fc1(x)) 
        out = self.fc2(hidden)
        return hidden, out

class SpikingNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.lif2 = snn.Leaky(beta=beta)

    def forward(self, x_seq):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        
        spk1_rec, mem1_rec = [], []
        spk2_rec = []
        
        # SNNs process data sequentially over time
        for step in range(num_steps):
            # Flatten [Batch, Channels, X, Y] -> [Batch, 2312]
            flat_input = x_seq[:, step, ...].view(x_seq.size(0), -1) 
            
            cur1 = self.fc1(flat_input)
            spk1, mem1 = self.lif1(cur1, mem1)
            
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            
            spk1_rec.append(spk1)
            mem1_rec.append(mem1)
            spk2_rec.append(spk2)
            
        return torch.stack(spk1_rec), torch.stack(mem1_rec), torch.stack(spk2_rec)

# Instantiate models
ann = DenseANN()
snn_model = SpikingNN()

# ==========================================
# 3. Forward Pass & State Extraction
# ==========================================
# ANN Forward (Static)
ann_hidden, ann_out = ann(ann_input)
ann_probs = torch.softmax(ann_out, dim=1).detach().numpy().flatten()
ann_hidden_vis = ann_hidden.detach().numpy().reshape(10, 10) # Reshape for heatmap

# SNN Forward (Dynamic)
snn_spk1, snn_mem1, snn_spk2 = snn_model(snn_input)

# Convert SNN tensors to numpy for Matplotlib
snn_in_vis = snn_input.squeeze(1).numpy()       # [Time, Input]
snn_hidden_spikes = snn_spk1.squeeze(1).detach().numpy() # [Time, Hidden]
snn_out_spikes = snn_spk2.squeeze(1).detach().numpy()    # [Time, Classes]

# ==========================================
# 4. Matplotlib Animation Setup
# ==========================================
fig, axes = plt.subplots(3, 2, figsize=(12, 10))
fig.suptitle("Artificial Neural Network (Static) vs. Spiking Neural Network (Dynamic)", fontsize=16)

# Column Titles
axes[0, 0].set_title("ANN: Dense Accumulated Input", fontsize=12, fontweight='bold')
axes[0, 1].set_title("SNN: Sparse Event Stream", fontsize=12, fontweight='bold')

# --- Row 1: Inputs ---
# ANN Input is static, we can plot it once
axes[0, 0].imshow(ann_input.numpy().reshape(28, 28), cmap='gray')
axes[0, 0].axis('off')

# SNN Input image placeholder
snn_in_img = axes[0, 1].imshow(np.zeros((28, 28)), cmap='magma', vmin=0, vmax=1)
axes[0, 1].axis('off')

# --- Row 2: Hidden Layers ---
axes[1, 0].set_title("ANN: Continuous ReLU Activation", fontsize=10)
axes[1, 0].imshow(ann_hidden_vis, cmap='viridis')
axes[1, 0].axis('off')

axes[1, 1].set_title("SNN: Discrete Spike Raster", fontsize=10)
axes[1, 1].set_xlim(0, num_steps)
axes[1, 1].set_ylim(0, hidden_size)
axes[1, 1].set_xlabel("Time Step")
axes[1, 1].set_ylabel("Neuron Index")
snn_scatter = axes[1, 1].scatter([], [], s=5, c='red')

# --- Row 3: Outputs ---
axes[2, 0].set_title("ANN: Softmax Probabilities", fontsize=10)
axes[2, 0].bar(range(num_classes), ann_probs, color='blue')
axes[2, 0].set_xticks(range(num_classes))
axes[2, 0].set_ylim(0, 1.0)

axes[2, 1].set_title("SNN: Accumulated Spike Count", fontsize=10)
snn_bars = axes[2, 1].bar(range(num_classes), np.zeros(num_classes), color='orange')
axes[2, 1].set_xticks(range(num_classes))
axes[2, 1].set_ylim(0, num_steps) # Max possible spikes is num_steps

plt.tight_layout()

# ==========================================
# 5. Animation Loop
# ==========================================
def update(frame):
    # Update SNN Input (decaying trace for visual appeal)
    current_frame = snn_in_vis[frame].reshape(28, 28)
    snn_in_img.set_data(current_frame)
    
    # Update SNN Hidden Raster
    # Find active neurons up to current frame
    times, neurons = np.where(snn_hidden_spikes[:frame+1] == 1)
    snn_scatter.set_offsets(np.column_stack((times, neurons)))
    
    # Update SNN Output Accumulation
    current_counts = np.sum(snn_out_spikes[:frame+1], axis=0)
    for bar, count in zip(snn_bars, current_counts):
        bar.set_height(count)
        
    return snn_in_img, snn_scatter, *snn_bars

# Create animation
ani = animation.FuncAnimation(fig, update, frames=num_steps, interval=100, blit=False)

# Save video (Requires FFmpeg installed on your system)
# ani.save("snn_vs_ann.mp4", writer='ffmpeg', fps=10)

plt.show()