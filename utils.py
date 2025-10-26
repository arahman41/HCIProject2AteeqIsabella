import torch
import numpy as np
from config import idx_to_char, blank_token


def decode_predictions(predictions, targets=None, target_lengths=None):
    """Convert model output to text using CTC greedy decoding - FIXED"""
    if predictions.dim() == 3:
        # Ensure correct shape: [seq_len, batch, num_classes]
        if predictions.size(0) != targets.size(0) if targets is not None else False:
            predictions = predictions.permute(1, 0, 2)

    _, max_indices = torch.max(predictions, 2)
    max_indices = max_indices.cpu().numpy()

    texts = []
    batch_size = max_indices.shape[1]

    for i in range(batch_size):
        indices = max_indices[:, i]

        # IMPROVED CTC decoding: remove duplicates and blank tokens
        decoded_indices = []
        prev_char = blank_token  # Start with blank

        for idx in indices:
            # Only add if not blank and different from previous
            if idx != blank_token:
                if idx != prev_char:
                    decoded_indices.append(idx)
            prev_char = idx

        text = ''.join([idx_to_char[idx] for idx in decoded_indices if idx in idx_to_char])
        texts.append(text)

    return texts


def calculate_accuracy(predictions, targets, target_lengths):
    """Calculate word accuracy with fixed decoding"""
    decoded_texts = decode_predictions(predictions)

    target_texts = []
    targets_np = targets.cpu().numpy()
    target_lengths_np = target_lengths.cpu().numpy()

    for i, length in enumerate(target_lengths_np):
        text = ''.join([idx_to_char[idx] for idx in targets_np[i, :length] if idx in idx_to_char])
        target_texts.append(text)

    correct = sum(1 for pred, target in zip(decoded_texts, target_texts) if pred == target)
    accuracy = correct / len(target_texts) if len(target_texts) > 0 else 0.0

    return accuracy, decoded_texts, target_texts


def save_checkpoint(model, optimizer, epoch, accuracy, filepath):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy
    }, filepath)


def load_checkpoint(model, optimizer, filepath):
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['accuracy']


def create_synthetic_image(text, img_height=32, img_width=128):
    """Create a synthetic image for testing"""
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    image = Image.new('L', (img_width, img_height), color=255)
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.load_default()
    except:
        font = None

    # Calculate text position to center it
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (img_width - text_width) // 2
    y = (img_height - text_height) // 2

    draw.text((x, y), text, fill=0, font=font)
    return image