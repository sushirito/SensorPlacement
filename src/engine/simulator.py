import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import math

from src.core.data import GaussianFieldGenerator
from src.core.model import RACER
from src.strategies.acesp import calculate_importance_map, select_next_point
from src.strategies.baselines import generate_epa_grid_mask
from src.utils.device import get_device, save_comparison_plot
from src.analysis.metrics import calculate_mse, calculate_ssim, calculate_emd

def save_epa_plot(field, mask, step, save_dir="simulation_results"):
    """ Saves visualization of EPA Grid """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(field, cmap='viridis', vmin=0, vmax=1)
    plt.title("Ground Truth")
    plt.colorbar()
    
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='gray', vmin=0, vmax=1)
    plt.title(f"EPA Systematic Sampling ({step} Sensors)")
    plt.scatter(np.where(mask==1)[1], np.where(mask==1)[0], c='red', s=20)
    
    plt.savefig(os.path.join(save_dir, f"epa_layout_{step}.png"))
    plt.close()

def run_simulation(model_path="racer_model.pth", max_sensors=1000, save_dir="simulation_results"):
    device = get_device()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model = RACER().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded.")
    else:
        print("Model file not found. Please run train.py first.")
        return

    model.eval()
    generator = GaussianFieldGenerator(size=64)
    
    # Generate True Field (Mixed Mode for realism)
    field_batch = generator.generate_batch(1, mode='mixed')
    field = field_batch[0]
    
    # ACESP Simulation
    print(f"Running ACESP Simulation up to {max_sensors} sensors...")
    
    num_initial = 10
    # Initial random mask
    mask_batch = generator.generate_batch_masks(1, min_sensors=num_initial, max_sensors=num_initial)
    mask = mask_batch[0]
    
    acesp_metrics = {"mse": [], "ssim": [], "emd": [], "sensors": []}
    
    current_sensors = num_initial
    pbar = tqdm(total=max_sensors - num_initial)
    
    while current_sensors <= max_sensors:
        # Prepare Input
        masked_input = generator.get_masked_input_batch(field[None, ...], mask[None, ...]) 
        input_tensor = torch.tensor(masked_input, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            reconstruction = model(input_tensor).squeeze().cpu().numpy()
            
        # Metrics
        mse = calculate_mse(field, reconstruction)
        ssim_val = calculate_ssim(field, reconstruction)
        emd = calculate_emd(field, reconstruction)
        
        acesp_metrics["mse"].append(mse)
        acesp_metrics["ssim"].append(ssim_val)
        acesp_metrics["emd"].append(emd)
        acesp_metrics["sensors"].append(current_sensors)
        
        if current_sensors in [10, 100, 500, 1000] or current_sensors == max_sensors:
            imp_map = calculate_importance_map(reconstruction, field)
            save_comparison_plot(field, reconstruction, imp_map, mask, current_sensors, save_dir)
            tqdm.write(f"ACESP Step {current_sensors}: MSE={mse:.4f}, SSIM={ssim_val:.4f}")
            
        if current_sensors >= max_sensors:
            break

        # ACESP Step
        imp_map = calculate_importance_map(reconstruction, field)
        r, c = select_next_point(imp_map, mask)
        mask[r, c] = 1.0
        current_sensors += 1
        pbar.update(1)
        
    pbar.close()

    # EPA Simulation
    print("\nRunning EPA Simulation...")
    epa_metrics = {"mse": [], "ssim": [], "emd": [], "sensors": []}
    
    # Define EPA checkpoints
    budgets = [10, 50, 100, 250, 500, 1000]
    # Filter budgets <= max_sensors
    budgets = [b for b in budgets if b <= max_sensors]
    
    for b in budgets:
        epa_mask = generate_epa_grid_mask(64, b)
        
        # Visualize EPA layout
        if b in [10, 100, 1000]:
            save_epa_plot(field, epa_mask, b, save_dir)
        
        masked_input = generator.get_masked_input_batch(field[None, ...], epa_mask[None, ...])
        input_tensor = torch.tensor(masked_input, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            reconstruction = model(input_tensor).squeeze().cpu().numpy()
            
        mse = calculate_mse(field, reconstruction)
        ssim_val = calculate_ssim(field, reconstruction)
        emd = calculate_emd(field, reconstruction)
        
        epa_metrics["mse"].append(mse)
        epa_metrics["ssim"].append(ssim_val)
        epa_metrics["emd"].append(emd)
        epa_metrics["sensors"].append(b)
        
        print(f"EPA Budget {b}: MSE={mse:.4f}, SSIM={ssim_val:.4f}")

    # Plot Metrics Comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(acesp_metrics["sensors"], acesp_metrics["mse"], label='ACESP', alpha=0.7)
    plt.scatter(epa_metrics["sensors"], epa_metrics["mse"], color='red', label='EPA', zorder=5)
    plt.xlabel('Sensors')
    plt.ylabel('MSE (Lower is Better)')
    plt.legend()
    plt.title('Mean Squared Error')
    
    plt.subplot(1, 3, 2)
    plt.plot(acesp_metrics["sensors"], acesp_metrics["ssim"], label='ACESP', alpha=0.7)
    plt.scatter(epa_metrics["sensors"], epa_metrics["ssim"], color='red', label='EPA', zorder=5)
    plt.xlabel('Sensors')
    plt.ylabel('SSIM (Higher is Better)')
    plt.title('Structural Similarity')
    
    plt.subplot(1, 3, 3)
    plt.plot(acesp_metrics["sensors"], acesp_metrics["emd"], label='ACESP', alpha=0.7)
    plt.scatter(epa_metrics["sensors"], epa_metrics["emd"], color='red', label='EPA', zorder=5)
    plt.xlabel('Sensors')
    plt.ylabel('EMD (Lower is Better)')
    plt.title('Earth Mover Distance')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "metrics_comparison.png"))
    print(f"Results saved to {save_dir}")
