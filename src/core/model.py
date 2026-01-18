import torch
import torch.nn as nn
import torch.nn.functional as F

class RACER(nn.Module):
    """
    Recurrent Attention Convolutional Estimation for Reconstruction (RACER).
    Autoencoder-style architecture with LSTM and Self-Attention for spatial reconstruction.
    """
    def __init__(self, input_channels=2, hidden_dim=64, img_size=64):
        super(RACER, self).__init__()
        self.img_size = img_size
        self.hidden_dim = hidden_dim

        # Input: (B, 2, 64, 64) -> Output: (B, 64, 16, 16)
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1), # -> (32, 32, 32)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # -> (64, 16, 16)
            nn.ReLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1), # -> (hidden_dim, 16, 16)
            nn.ReLU()
        )

        # (B, hidden_dim, 16, 16) -> (B, 256, hidden_dim) where seq_len = 16*16 = 256
        self.seq_len = (img_size // 4) * (img_size // 4)

        # LSTM
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)

        # Self-Attention: (B, seq_len, hidden_dim)
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)

        # Decoder: Transposed Convolutions to upsample
        # Input: (B, hidden_dim, 16, 16) -> Output: (B, 1, 64, 64)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, 64, kernel_size=3, stride=2, padding=1, output_padding=1), # -> (64, 32, 32)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # -> (32, 64, 64)
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1), # -> (1, 64, 64)
            nn.Sigmoid() # Normalize to [0, 1]
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (B, 2, 64, 64). 
                              Channel 0: Variable values (with zeros elsewhere).
                              Channel 1: Mask (1 where sampled, 0 otherwise).
        Returns:
            torch.Tensor: Reconstructed field of shape (B, 1, 64, 64).
        """
        batch_size = x.size(0)

        features = self.encoder(x) # (B, hidden_dim, 16, 16)
        
        # Permute to (B, H*W, C) -> (B, 256, hidden_dim)
        features_flat = features.view(batch_size, self.hidden_dim, -1).permute(0, 2, 1)

        lstm_out, _ = self.lstm(features_flat) # (B, 256, hidden_dim)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        features_seq = lstm_out + attn_out

        # (B, 256, hidden_dim) -> (B, hidden_dim, 16, 16)
        features_spatial = features_seq.permute(0, 2, 1).view(batch_size, self.hidden_dim, self.img_size // 4, self.img_size // 4)

        reconstruction = self.decoder(features_spatial) # (B, 1, 64, 64)

        return reconstruction
