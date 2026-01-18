TRAINING_SPECS = {
    'steps': 5000,
    'batch_size': 32,
    'learning_rate': 1e-3,
    'save_path': "racer_model.pth",
    'mask_range': (5, 50) # Randomly sample 5 to 50 sensors during training
}

MODEL_SPECS = {
    'input_channels': 2,
    'hidden_dim': 64,
    'img_size': 64
}

DATA_SPECS = {
    'size': 64,
    'modes': ['mixed', 'background', 'spill']
}
