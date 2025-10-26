import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from config import char_to_idx, img_height, blank_token
import glob


class TextRecognitionDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.samples = []

        print(f"Initializing dataset from: {root_dir}, split: {split}")

        # Look for dataset in the specified split directory
        split_dir = os.path.join(root_dir, split)
        if os.path.exists(split_dir):
            self._load_from_directory(split_dir)
        else:
            # If split directory doesn't exist, try to load from root with annotations
            self._load_with_annotations()

        if len(self.samples) == 0:
            raise FileNotFoundError(f"No images found for {split} split in {root_dir}. "
                                    f"Please ensure your dataset is properly organized.")

        print(f"Found {len(self.samples)} samples for {split} split")

        # Print some sample labels for debugging
        print("Sample labels from dataset:")
        for i in range(min(5, len(self.samples))):
            print(f"  {i + 1}. {self.samples[i][1]}")

    def _load_from_directory(self, directory):
        """Load images from directory structure"""
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']

        for ext in image_extensions:
            # Search recursively in the directory
            image_paths = glob.glob(os.path.join(directory, '**', ext), recursive=True)
            image_paths.extend(glob.glob(os.path.join(directory, '**', ext.upper()), recursive=True))

            for img_path in image_paths:
                label = self._extract_label_from_path(img_path)
                if label and self._is_valid_label(label):
                    self.samples.append((img_path, label))
                else:
                    print(f"Warning: Skipping {img_path} - invalid label '{label}'")

    def _load_with_annotations(self):
        """Try to load dataset using annotation files"""
        annotation_files = [
            os.path.join(self.root_dir, 'annotations.csv'),
            os.path.join(self.root_dir, 'labels.csv'),
            os.path.join(self.root_dir, 'annotation.txt'),
            os.path.join(self.root_dir, f'{self.split}_labels.csv'),
            os.path.join(self.root_dir, f'{self.split}.csv'),
            os.path.join(self.root_dir, '..', 'annotations.csv'),
        ]

        for ann_file in annotation_files:
            if os.path.exists(ann_file):
                print(f"Loading from annotation file: {ann_file}")
                self._load_annotation_file(ann_file)
                if len(self.samples) > 0:
                    break

    def _extract_label_from_path(self, img_path):
        """Extract text labels from filename (for text images)"""
        filename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(filename)[0]

        import re

        # For text datasets, look for alphabetic sequences
        # Common patterns: "hello", "Hello_world", "text-image", etc.

        # Try to extract alphabetic sequences
        text_sequences = re.findall(r'[A-Za-z]{2,}', name_without_ext)

        if text_sequences:
            # Return the longest text sequence found
            label = max(text_sequences, key=len)
            if len(label) >= 2 and len(label) <= 20:
                return label

        # If no good sequences, try cleaning the filename
        clean_label = ''.join(
            [c for c in name_without_ext if c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'])
        if len(clean_label) >= 2:
            return clean_label[:15]  # Limit length

        return None

    def _is_valid_label(self, label):
        """Check if label contains valid characters for text recognition"""
        if not label or len(label) == 0:
            return False

        # Allow both uppercase and lowercase letters + digits
        valid_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
        label_clean = ''.join(filter(lambda x: x in valid_chars, label))

        return len(label_clean) > 0 and len(label_clean) <= 20

    def _load_annotation_file(self, annotation_file):
        """Load dataset from CSV or TXT annotation file"""
        try:
            if annotation_file.endswith('.csv'):
                df = pd.read_csv(annotation_file)

                # Try to identify filename and label columns
                filename_col = None
                label_col = None

                for col in df.columns:
                    col_lower = col.lower()
                    if any(x in col_lower for x in ['file', 'image', 'path', 'name', 'filename']):
                        filename_col = col
                    elif any(x in col_lower for x in ['label', 'text', 'word', 'target', 'gt']):
                        label_col = col

                if filename_col and label_col:
                    for _, row in df.iterrows():
                        img_path = os.path.join(self.root_dir, str(row[filename_col]))
                        label = str(row[label_col])

                        if os.path.exists(img_path) and self._is_valid_label(label):
                            self.samples.append((img_path, label))
                        else:
                            print(f"Warning: Skipping {img_path} - file not found or invalid label '{label}'")

            elif annotation_file.endswith('.txt'):
                with open(annotation_file, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if line and not line.startswith('#'):
                            parts = line.split()
                            if len(parts) >= 2:
                                img_path = os.path.join(self.root_dir, parts[0])
                                label = ' '.join(parts[1:])

                                if os.path.exists(img_path) and self._is_valid_label(label):
                                    self.samples.append((img_path, label))
                                else:
                                    print(
                                        f"Warning: Skipping line {line_num} - file not found or invalid label '{label}'")

        except Exception as e:
            print(f"Error loading annotation file {annotation_file}: {e}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            # Load and process image
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image not found: {img_path}")

            image = Image.open(img_path).convert('L')  # Convert to grayscale

            # Apply transformations
            if self.transform:
                image = self.transform(image)

            # Convert label to numerical format - PRESERVE CASE!
            target = []
            for char in label:
                if char in char_to_idx:
                    target.append(char_to_idx[char])
                else:
                    # Skip characters not in vocabulary
                    continue

            if len(target) == 0:
                raise ValueError(f"No valid characters found in label: {label}")

            target_length = torch.tensor(len(target), dtype=torch.long)

            return image, torch.tensor(target, dtype=torch.long), target_length

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            # Re-raise the exception to see the actual error
            raise

    def get_sample_info(self, idx):
        """Get sample information for debugging"""
        img_path, label = self.samples[idx]
        return {
            'path': img_path,
            'label': label,
            'exists': os.path.exists(img_path)
        }


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences
    """
    images = []
    targets = []
    target_lengths = []

    for image, target, target_length in batch:
        images.append(image)
        targets.append(target)
        target_lengths.append(target_length)

    # Stack images (they should all be the same size after transform)
    images = torch.stack(images, 0)

    # Pad targets to the same length
    max_target_length = max(target_lengths)
    padded_targets = torch.zeros(len(targets), max_target_length, dtype=torch.long)

    for i, target in enumerate(targets):
        length = target_lengths[i]
        padded_targets[i, :length] = target[:length]

    target_lengths = torch.stack(target_lengths)

    return images, padded_targets, target_lengths


def get_data_loaders(batch_size=64, dataset_path='./dataset'):
    """
    Create data loaders for training, validation, and testing
    """
    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize((img_height, img_height * 4)),  # Fixed size for model
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
    ])

    # Try different possible dataset locations
    possible_paths = [
        dataset_path,
        './dataset',
        './data',
        '../dataset',
        '../../dataset',
        '/data/dataset',
        os.path.expanduser('~/dataset')
    ]

    actual_dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            actual_dataset_path = path
            print(f"Found dataset at: {actual_dataset_path}")
            break

    if actual_dataset_path is None:
        raise FileNotFoundError(
            "No dataset found. Please ensure your dataset is available in one of these locations:\n" +
            "\n".join(possible_paths) +
            "\n\nDataset structure should be:\n" +
            "dataset/\n" +
            "  train/\n" +
            "    image1.jpg\n" +
            "    image2.png\n" +
            "    ...\n" +
            "  val/\n" +
            "    image1.jpg\n" +
            "    ...\n" +
            "  test/\n" +
            "    image1.jpg\n" +
            "    ...\n" +
            "\nOr provide annotations.csv file with 'filename' and 'label' columns."
        )

    try:
        # Create datasets
        train_dataset = TextRecognitionDataset(actual_dataset_path, 'train', transform)
        val_dataset = TextRecognitionDataset(actual_dataset_path, 'val', transform)
        test_dataset = TextRecognitionDataset(actual_dataset_path, 'test', transform)

        # Create data loaders with custom collate function
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,  # Use 2 workers for faster loading
            collate_fn=collate_fn,
            pin_memory=True if torch.cuda.is_available() else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn,
            pin_memory=True if torch.cuda.is_available() else False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collate_fn,
            pin_memory=True if torch.cuda.is_available() else False
        )

        print(f"Data loaders created successfully:")
        print(f"  Training: {len(train_loader)} batches ({len(train_dataset)} samples)")
        print(f"  Validation: {len(val_loader)} batches ({len(val_dataset)} samples)")
        print(f"  Testing: {len(test_loader)} batches ({len(test_dataset)} samples)")

        return train_loader, val_loader, test_loader

    except Exception as e:
        print(f"Error creating data loaders: {e}")
        raise