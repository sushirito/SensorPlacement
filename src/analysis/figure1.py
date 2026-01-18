import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

from src.core.data import GaussianFieldGenerator
from src.core.model import RACER
from src.strategies.acesp import calculate_importance_map, select_next_point
from src.strategies.baselines import generate_epa_grid_mask
from src.utils.device import get_device
from src.analysis.metrics import calculate_mse, calculate_ssim, calculate_emd
import config

def run_monte_carlo_scaled(model, generator, severity, num_trials=20, max_sensors=1000, step_size=25):
    device = get_device()
    
    # We will sample at discrete steps to speed up
    # Steps: 10, 35, 60... up to 1000
    steps_to_record = list(range(10, max_sensors + 1, step_size))
    if steps_to_record[-1] != max_sensors:
        steps_to_record.append(max_sensors)
        
    num_steps = len(steps_to_record)
    
    # Storage
    acc_mse = np.zeros((num_trials, num_steps))
    acc_ssim = np.zeros((num_trials, num_steps))
    acc_emd = np.zeros((num_trials, num_steps))
    
    epa_acc_mse = np.zeros((num_trials, num_steps))
    epa_acc_ssim = np.zeros((num_trials, num_steps))
    epa_acc_emd = np.zeros((num_trials, num_steps))

    print(f"  Running MC for {severity} (N={num_trials}, Max={max_sensors})...")
    
    # Batch generate fields
    fields = generator.generate_batch(num_trials, severity=severity)
    
    for i in tqdm(range(num_trials), leave=False):
        field = fields[i]
        
        # ACESP Setup
        mask = generator.generate_batch_masks(1, min_sensors=10, max_sensors=10)[0]
        curr = 10
        
        # EPA Mask: Random Uniform
        mask_epa_random = generator.generate_batch_masks(1, min_sensors=10, max_sensors=10)[0]
        
        step_idx = 0
        
        # Advance sensor count
        while curr <= max_sensors:
            
            # Record if this is a checkpoint
            if curr in steps_to_record:
                # ACESP metrics
                inp = generator.get_masked_input_batch(field[None, ...], mask[None, ...])
                t = torch.tensor(inp, dtype=torch.float32).to(device)
                with torch.no_grad(): recon = model(t).squeeze().cpu().numpy()
                
                acc_mse[i, step_idx] = calculate_mse(field, recon)
                acc_ssim[i, step_idx] = calculate_ssim(field, recon)
                acc_emd[i, step_idx] = calculate_emd(field, recon)
                
                # EPA/Random metrics
                inp_e = generator.get_masked_input_batch(field[None, ...], mask_epa_random[None, ...])
                t_e = torch.tensor(inp_e, dtype=torch.float32).to(device)
                with torch.no_grad(): recon_e = model(t_e).squeeze().cpu().numpy()
                
                epa_acc_mse[i, step_idx] = calculate_mse(field, recon_e)
                epa_acc_ssim[i, step_idx] = calculate_ssim(field, recon_e)
                epa_acc_emd[i, step_idx] = calculate_emd(field, recon_e)
                
                step_idx += 1
            
            if curr >= max_sensors:
                break

            # Step ACESP
            imp = calculate_importance_map(recon, field)
            r, c = select_next_point(imp, mask)
            mask[r, c] = 1.0
            
            # Step Random (EPA Proxy)
            while True:
                rr, cc = np.random.randint(0, 64, 2)
                if mask_epa_random[rr, cc] == 0:
                    mask_epa_random[rr, cc] = 1.0
                    break
            
            curr += 1
            
    return steps_to_record, {
        'acesp': {'mse': acc_mse, 'ssim': acc_ssim, 'emd': acc_emd},
        'epa': {'mse': epa_acc_mse, 'ssim': epa_acc_ssim, 'emd': epa_acc_emd}
    }

def generate(model_path=config.TRAINING_SPECS['save_path'], save_path="fig1_metrics.png"):
    print("Generating Figure 1 (Scaled Metrics 10-1000)...")
    device = get_device()
    model = RACER().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("Model not found!")
        return
    model.eval()
    
    generator = GaussianFieldGenerator(size=64)
    scenarios = ['low', 'medium', 'high']
    titles = ['Trace', 'Moderate', 'Spill']
    metrics = ['mse', 'ssim', 'emd']
    metric_titles = ['MSE', 'SSIM', 'EMD']
    
    results = {}
    x_axis = None
    
    for scen in scenarios:
        x_steps, res = run_monte_carlo_scaled(model, generator, scen, num_trials=20, max_sensors=1000, step_size=20)
        results[scen] = res
        x_axis = x_steps
        
    # Plotting
    fig, axes = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
    
    for row, metric in enumerate(metrics):
        for col, scen in enumerate(scenarios):
            ax = axes[row, col]
            
            # Data
            # ACESP
            data_acesp = results[scen]['acesp'][metric]
            mu_a = data_acesp.mean(axis=0)
            std_a = data_acesp.std(axis=0)
            
            # EPA
            data_epa = results[scen]['epa'][metric]
            mu_e = data_epa.mean(axis=0)
            std_e = data_epa.std(axis=0)
            
            # Plot
            ax.plot(x_axis, mu_a, color='#1f77b4', label='ACESP', linewidth=2)
            ax.fill_between(x_axis, mu_a - std_a, mu_a + std_a, color='#1f77b4', alpha=0.2)
            
            ax.plot(x_axis, mu_e, color='#d62728', label='EPA', linewidth=2, linestyle='--')
            ax.fill_between(x_axis, mu_e - std_e, mu_e + std_e, color='#d62728', alpha=0.1)
            
            # Titles/Labels
            if row == 0:
                ax.set_title(titles[col], fontsize=16, fontweight='bold')
            if col == 0:
                ax.set_ylabel(metric_titles[row], fontsize=14, fontweight='bold')
                
            ax.grid(True, alpha=0.3)
            # Remove top and right spines for cleaner look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            if row == 0 and col == 0:
                ax.legend()
                
    plt.savefig(save_path, dpi=150)
    print(f"Figure 1 saved to {save_path}")

if __name__ == "__main__":
    generate()
