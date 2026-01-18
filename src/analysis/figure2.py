import torch
import numpy as np
import matplotlib.pyplot as plt
import os

from src.core.data import GaussianFieldGenerator
from src.core.model import RACER
from src.strategies.acesp import calculate_importance_map, select_next_point
from src.strategies.baselines import generate_epa_grid_mask
from src.utils.device import get_device
import config

def generate(model_path=config.TRAINING_SPECS['save_path'], save_path="fig2_scalability.png"):
    """
    Figure 2: Sensor Placement Strategy
    """
    print("Generating Figure 2")
    device = get_device()
    model = RACER().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("Model not found!")
        return
    model.eval()
    
    generator = GaussianFieldGenerator(size=64)
    
    # 1. Generate Complex Field
    best_field = None
    best_score = -1
    print("  Searching for complex field...")
    for _ in range(50):
        f = generator.generate_batch(1, severity='high')[0]
        score = np.var(f) * f.max()
        if score > best_score:
            best_score = score
            best_field = f
    field = best_field
    
    # Calculate Gradients for Vector Field (Quiver)
    # This visualizes the "slope" the model follows
    dy, dx = np.gradient(field)
    
    # Subsample for quiver (too many arrows = mess)
    step_q = 4
    Y, X = np.mgrid[0:64:step_q, 0:64:step_q]
    U = dx[0:64:step_q, 0:64:step_q]
    V = -dy[0:64:step_q, 0:64:step_q] # Flip Y for image coords
            
    # Steps
    steps = [100, 1000]
    
    # Run ACESP to 1000 to collect masks
    mask_acesp = generator.generate_batch_masks(1, min_sensors=10, max_sensors=10)[0]
    curr = 10
    acesp_masks = {} 
    
    while curr <= 1000:
        if curr in steps:
            acesp_masks[curr] = mask_acesp.copy()
            
        if curr >= 1000: break
        
        # Step
        inp = generator.get_masked_input_batch(field[None, ...], mask_acesp[None, ...])
        t = torch.tensor(inp, dtype=torch.float32).to(device)
        with torch.no_grad(): recon_curr = model(t).squeeze().cpu().numpy()
        
        imp = calculate_importance_map(recon_curr, field)
        r, c = select_next_point(imp, mask_acesp)
        mask_acesp[r, c] = 1.0
        curr += 1
        
    # Plotting
    # 2 Rows (ACESP, EPA) x 2 Columns
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    
    # Levels for clean contours
    levels = np.linspace(0.05, 1.0, 15)
    
    for i, step in enumerate(steps):
        ax0 = axes[0, i]
        

        cf = ax0.contourf(field, levels=levels, cmap='Oranges', alpha=0.9, extend='max')
    
        ax0.contour(field, levels=levels, colors='black', linewidths=0.5, alpha=0.3)
        

        ax0.quiver(X, Y, U, V, color='#444444', alpha=0.4, scale=25, width=0.003, headwidth=4)
        
        mask_a = acesp_masks[step]
        y, x = np.where(mask_a == 1)
    
        ms = 100 if step == 100 else 40
        ax0.scatter(x, y, marker='+', c='#D00000', s=ms, linewidth=2.5, label='Sensors') # Heavy Red
        
        ax0.set_title(f"{step} Sensors", fontsize=22, fontweight='bold', pad=15)
        if i == 0: 
            ax0.set_ylabel("ACESP\n(Targeting Gradients)", fontsize=18, fontweight='bold', labelpad=15)
        ax0.invert_yaxis()
        ax0.axis('off')

        ax1 = axes[1, i]
 
        ax1.contourf(field, levels=levels, cmap='Oranges', alpha=0.9, extend='max')
        ax1.contour(field, levels=levels, colors='black', linewidths=0.5, alpha=0.3)

        ax1.quiver(X, Y, U, V, color='#444444', alpha=0.4, scale=25, width=0.003, headwidth=4)
        
        mask_e = generate_epa_grid_mask(64, step)
        y_e, x_e = np.where(mask_e == 1)
        
        ax1.scatter(x_e, y_e, marker='+', c='#D00000', s=ms, linewidth=2.5)
        
        if i == 0: 
            ax1.set_ylabel("EPA\n(Blind Grid)", fontsize=18, fontweight='bold', labelpad=15)
        ax1.invert_yaxis()
        ax1.axis('off')

    plt.savefig(save_path, dpi=150)
    print(f"Figure 2 saved to {save_path}")

if __name__ == "__main__":
    generate()
