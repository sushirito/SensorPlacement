import numpy as np

def generate_epa_grid_mask(size, num_sensors):
    """
    Generates a systematic grid mask and returns it.
    """
    mask = np.zeros((size, size), dtype=np.float32)
    if num_sensors <= 0:
        return mask
        
    # Calculate side length of the grid (sqrt of sensors)
    side = int(np.round(np.sqrt(num_sensors)))
    
    if side < 1: side = 1
    
    # Generate evenly spaced indices from 0 to size-1
    grid_indices = np.linspace(0, size - 1, side)
    grid_indices = np.round(grid_indices).astype(int)
    
    # Create mask
    for r in grid_indices:
        for c in grid_indices:
            mask[r, c] = 1.0
            
    return mask
