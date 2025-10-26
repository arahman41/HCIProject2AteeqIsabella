import torch
import os

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model parameters
img_height = 32
img_channels = 1  # Grayscale
hidden_size = 256
num_rnn_layers = 2

# Training parameters
batch_size = 32
num_epochs = 50
learning_rate = 0.001
learning_rate_adam = 0.001
learning_rate_sgd = 0.01
learning_rate_ft = 0.0001
weight_decay = 1e-4
grad_clip = 5.0

# Character set and mappings
charset = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
num_classes = len(charset)
char_to_idx = {char: idx for idx, char in enumerate(charset)}
idx_to_char = {idx: char for idx, char in enumerate(charset)}
blank_token = len(charset)  # CTC blank token

print(f"Character set: {charset}")
print(f"Blank token index: {blank_token}")

# Dataset paths
data_path = './dataset'

# If no dataset found, create the directory structure
if not os.path.exists(data_path):
    print(f"Dataset not found at {data_path}. Creating directory structure...")
    os.makedirs(os.path.join(data_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(data_path, 'val'), exist_ok=True)
    os.makedirs(os.path.join(data_path, 'test'), exist_ok=True)

def validate_config():
    """Validate all configuration parameters"""
    assert num_classes == len(charset), "num_classes must match charset length"
    assert blank_token == len(charset), "blank_token must be after character indices"
    assert img_height > 0, "img_height must be positive"
    print("Configuration validated")

validate_config()