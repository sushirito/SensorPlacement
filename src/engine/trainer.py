import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm

from src.core.data import GaussianFieldGenerator
from src.core.model import RACER
from src.utils.device import get_device
import config

def train_racer(num_steps=config.TRAINING_SPECS['steps'], 
                batch_size=config.TRAINING_SPECS['batch_size'], 
                learning_rate=config.TRAINING_SPECS['learning_rate'], 
                save_path=config.TRAINING_SPECS['save_path']):
    
    device = get_device()
    print(f"Using device: {device}")
    print(f"Training for {num_steps} steps with batch size {batch_size}...")

    # Init
    generator = GaussianFieldGenerator(size=64)
    model = RACER().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    model.train()
    
    # Training Loop
    progress_bar = tqdm(range(num_steps), desc="Training Steps")
    
    mask_range = config.TRAINING_SPECS['mask_range']

    for step in progress_bar:
        fields = generator.generate_batch(batch_size, mode='mixed') # (B, 64, 64)
        
     
        masks = generator.generate_batch_masks(batch_size, min_sensors=mask_range[0], max_sensors=mask_range[1]) # (B, 64, 64)
        
        masked_input = generator.get_masked_input_batch(fields, masks) # (B, 2, 64, 64)
        
        batch_inputs = torch.tensor(masked_input, dtype=torch.float32).to(device)
        batch_targets = torch.tensor(fields, dtype=torch.float32).unsqueeze(1).to(device) # (B, 1, 64, 64)
        
        # Forward Pass
        optimizer.zero_grad()
        outputs = model(batch_inputs)
        
        # Loss Calculation
        loss = criterion(outputs, batch_targets)
        
        # Backward Pass
        loss.backward()
        optimizer.step()
        
        progress_bar.set_postfix({"Loss": f"{loss.item():.6f}"})
        
        if (step + 1) % 1000 == 0:
             torch.save(model.state_dict(), save_path)
             
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

if __name__ == "__main__":
    train_racer()
