import torch
import matplotlib.pyplot as plt
import os
import numpy as np

def get_device():
    """ Returns the appropriate torch device. """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available(): # For Mac M1/M2/M3
        return torch.device('mps')
    else:
        return torch.device('cpu')

def save_comparison_plot(ground_truth, reconstruction, importance_map, mask, step, save_dir="results"):
    """
    Saves a visualization of the current state.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Ground Truth
    im0 = axes[0].imshow(ground_truth, cmap='viridis', vmin=0, vmax=1)
    axes[0].set_title("Ground Truth")
    axes[0].scatter(np.where(mask==1)[1], np.where(mask==1)[0], c='red', s=10, label='Sensors')
    plt.colorbar(im0, ax=axes[0])
    
    # Reconstruction
    im1 = axes[1].imshow(reconstruction, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title(f"Reconstruction (Step {step})")
    plt.colorbar(im1, ax=axes[1])
    
    # Error Map
    error = np.abs(ground_truth - reconstruction)
    im2 = axes[2].imshow(error, cmap='inferno', vmin=0, vmax=1)
    axes[2].set_title("Error Map")
    plt.colorbar(im2, ax=axes[2])
    
    # Importance Map
    im3 = axes[3].imshow(importance_map, cmap='magma')
    axes[3].set_title("ACESP Importance")
    plt.colorbar(im3, ax=axes[3])
    
    plt.savefig(os.path.join(save_dir, f"step_{step:03d}.png"))
    plt.close()
