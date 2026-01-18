import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F

class GaussianFieldGenerator:
    """
    Generates synthetic arsenic concentration fields.
    Optimized for batch generation and realistic scenarios.
    """
    def __init__(self, size=64):
        self.size = size

    def generate_batch(self, batch_size, mode='mixed', severity=None):
        """
        Generates a batch of fields.
        
        Args:
            batch_size (int): Number of fields.
            mode (str): 'background', 'spill', or 'mixed'.
            severity (str): 'low', 'medium', 'high', or None (random).
                            Overrides 'mode' internal parameters to simulate specific conditions.
            
        Returns:
            np.ndarray: Batch (B, 64, 64).
        """
        fields = []
        for _ in range(batch_size):
            if severity:
                field = self._generate_scenario(severity)
            else:
                field = self._generate_single_field(mode)
            fields.append(field)
            
        return np.array(fields, dtype=np.float32)

    def _generate_scenario(self, severity):
        """ Generates fields based on explicit severity levels for poster figures. """
        white_noise = np.random.randn(self.size, self.size)
        
        if severity == 'low':
            # "Trace": Very smooth, low amplitude background only.
            sigma = np.random.uniform(8, 15)
            field = ndimage.gaussian_filter(white_noise, sigma=sigma)
            # Normalize to very low range
            field = (field - field.min()) / (field.max() - field.min()) * 0.15
            return field
            
        elif severity == 'medium':
            # "Moderate": Leaching, some variability, but no massive spikes.
            bg_sigma = np.random.uniform(5, 10)
            field = ndimage.gaussian_filter(white_noise, sigma=bg_sigma)
            # Normalize to mid range
            field = (field - field.min()) / (field.max() - field.min()) * 0.5
            
            # Add small fluctuations
            fluctuations = ndimage.gaussian_filter(np.random.randn(self.size, self.size), sigma=2)
            field += fluctuations * 0.1
            field = np.clip(field, 0, 0.6)
            return field
            
        elif severity == 'high':
            # "Spill/Industrial": Sharp hotspots reaching 1.0.
            # Background
            bg = ndimage.gaussian_filter(white_noise, sigma=8)
            bg = (bg - bg.min()) / (bg.max() - bg.min()) * 0.3
            
            # Hotspots
            num_spills = np.random.randint(2, 6)
            spills = np.zeros_like(bg)
            for _ in range(num_spills):
                y, x = np.random.randint(5, self.size-5, 2)
                temp = np.zeros_like(bg)
                temp[y, x] = 10.0
                # Sharp diffusion
                spill = ndimage.gaussian_filter(temp, sigma=np.random.uniform(1.5, 3.0))
                spills += spill
                
            # Normalize spills to hit ~1.0 peak
            if spills.max() > 0:
                spills = spills / spills.max() * 0.9 # Spills are dominant
                
            combined = bg + spills
            return np.clip(combined, 0, 1.0)
            
        else:
            return self._generate_single_field('mixed')

    def _generate_single_field(self, mode):

        # Background
        white_noise = np.random.randn(self.size, self.size)
        bg_sigma = np.random.uniform(5, 12)
        background = ndimage.gaussian_filter(white_noise, sigma=bg_sigma)
        
        bg_min, bg_max = background.min(), background.max()
        if bg_max > bg_min:
            background = (background - bg_min) / (bg_max - bg_min) * 0.3
        else:
            background = np.zeros_like(background)

        if mode == 'background':
            return background
            
        # Spills
        num_spills = np.random.randint(1, 5)
        spills = np.zeros((self.size, self.size))
        for _ in range(num_spills):
            y, x = np.random.randint(0, self.size, 2)
            temp = np.zeros((self.size, self.size))
            temp[y, x] = 10.0
            spill_blob = ndimage.gaussian_filter(temp, sigma=np.random.uniform(1.5, 4.0))
            spills += spill_blob
            
        if spills.max() > 0:
            spills = spills / spills.max()
            
        if mode == 'spill':
            return spills
            
        combined = background + spills
        return np.clip(combined, 0, 1)

    def generate_batch_masks(self, batch_size, min_sensors=5, max_sensors=50):
        masks = np.zeros((batch_size, self.size, self.size), dtype=np.float32)
        for i in range(batch_size):
            num_points = np.random.randint(min_sensors, max_sensors + 1)
            indices = np.random.choice(self.size * self.size, num_points, replace=False)
            rows = indices // self.size
            cols = indices % self.size
            masks[i, rows, cols] = 1.0
        return masks

    def get_masked_input_batch(self, fields, masks):
        masked_values = fields * masks
        return np.stack([masked_values, masks], axis=1)
