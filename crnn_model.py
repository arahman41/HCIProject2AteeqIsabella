import torch
import torch.nn as nn
import torchvision.models as models
from config import num_classes, hidden_size, num_rnn_layers, blank_token


class CNNBackbone(nn.Module):
    def __init__(self, img_channel=1):
        super(CNNBackbone, self).__init__()

        # IMPROVED CNN with BatchNorm for stability
        self.conv_layers = nn.Sequential(
            # Layer 1
            nn.Conv2d(img_channel, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),

            # Layer 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),

            # Layer 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),

            # Layer 4
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),

            # Layer 5
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),

            # Layer 6
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),

            # Layer 7 - Additional layer for better features
            nn.Conv2d(512, 512, 2, padding=0),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
        )

        # PROPER WEIGHT INITIALIZATION
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.conv_layers(x)


class CRNN(nn.Module):
    def __init__(self, rnn_type='LSTM', use_pretrained_cnn=False):
        super(CRNN, self).__init__()
        self.use_pretrained_cnn = use_pretrained_cnn
        self.rnn_type = rnn_type

        if use_pretrained_cnn:
            self.cnn = self._create_pretrained_cnn()
            self.rnn_input_size = 512
        else:
            self.cnn = CNNBackbone()
            self.rnn_input_size = 512

        print(f"Model: {'Pretrained' if use_pretrained_cnn else 'Custom'} CNN, RNN input size: {self.rnn_input_size}")

        # RNN with 2 layers for better sequence modeling
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(self.rnn_input_size, hidden_size, 2,
                               batch_first=False, bidirectional=True)
        else:
            self.rnn = nn.GRU(self.rnn_input_size, hidden_size, 2,
                              batch_first=False, bidirectional=True)

        self.fc = nn.Linear(hidden_size * 2, num_classes + 1)

        # IMPROVED OUTPUT LAYER INITIALIZATION
        self._initialize_output_layer()

    def _initialize_output_layer(self):
        """Better initialization to prevent character collapse"""
        nn.init.xavier_uniform_(self.fc.weight)

        with torch.no_grad():
            # Stronger bias to favor characters over blanks initially
            self.fc.bias.data[blank_token] = -4.0  # Strong blank penalty

            # Small positive bias for characters, with some variation
            for i in range(num_classes + 1):
                if i != blank_token:
                    # Add some random variation to prevent all characters being equal
                    self.fc.bias.data[i] = 0.1 + 0.05 * torch.randn(1).item()

    def _create_pretrained_cnn(self):
        # Use ResNet18
        resnet = models.resnet18(pretrained=True)

        print("Creating pretrained ResNet18 backbone...")

        # Adapt first layer for grayscale
        original_conv = resnet.conv1
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        with torch.no_grad():
            # Initialize grayscale weights properly
            resnet.conv1.weight.data = original_conv.weight.data.mean(dim=1, keepdim=True)

        # Use layers up to layer3
        backbone = nn.Sequential(*list(resnet.children())[:6])

        # Adaptive pooling to get sequence format
        feature_processor = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
        )

        full_backbone = nn.Sequential(backbone, feature_processor)
        self.rnn_input_size = 128

        print("Pretrained ResNet18 backbone created successfully!")
        return full_backbone

    def forward(self, x):
        features = self.cnn(x)

        batch_size, channels, height, width = features.shape

        # Ensure we have the right dimensions for RNN
        if height != 1:
            features = nn.AdaptiveAvgPool2d((1, width))(features)

        features = features.squeeze(2)  # [batch, channels, width]
        features = features.permute(2, 0, 1)  # [width, batch, channels]

        # Handle channel dimension mismatch
        if features.size(-1) != self.rnn_input_size:
            if not hasattr(self, 'feature_adapter'):
                print(f"Creating feature adapter: {features.size(-1)} -> {self.rnn_input_size}")
                self.feature_adapter = nn.Linear(features.size(-1), self.rnn_input_size).to(features.device)
            features = self.feature_adapter(features)

        rnn_out, _ = self.rnn(features)
        output = self.fc(rnn_out)
        return output

    def validate_forward(self, input_shape=(1, 32, 128)):
        """Test if model can process sample input and check output distribution"""
        with torch.no_grad():
            test_input = torch.randn(1, *input_shape)
            output = self.forward(test_input)

            # Check output distribution
            probs = torch.softmax(output, dim=2)
            max_probs, _ = torch.max(probs, dim=2)
            min_probs, _ = torch.min(probs, dim=2)

            print(f"Model validation: Input {test_input.shape} -> Output {output.shape}")
            print(f"Output probability range: [{min_probs.mean().item():.4f}, {max_probs.mean().item():.4f}]")

            return output.shape


def create_model(rnn_type='LSTM', use_pretrained=False):
    model = CRNN(rnn_type=rnn_type, use_pretrained_cnn=use_pretrained)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Validate the model can process input
    try:
        output_shape = model.validate_forward()
        print(f"Model validation passed: Output shape {output_shape}")
    except Exception as e:
        print(f"Model validation failed: {e}")
        raise

    return model


def test_model_outputs():
    """Test if model produces reasonable outputs"""
    print("\n=== TESTING MODEL OUTPUTS ===")

    model = create_model(rnn_type='LSTM', use_pretrained=False)
    model.eval()

    with torch.no_grad():
        # Test with real data shape
        test_input = torch.randn(2, 1, 32, 128)
        output = model(test_input)

        # Analyze outputs
        probs = torch.softmax(output, dim=2)
        max_probs, max_indices = torch.max(probs, dim=2)

        print(f"Output shape: {output.shape}")
        print(f"Probability range: [{probs.min().item():.4f}, {probs.max().item():.4f}]")
        print(f"Max probabilities: [{max_probs.min().item():.4f}, {max_probs.max().item():.4f}]")

        # Check if outputs are reasonable (not uniform)
        if probs.max().item() > 0.1:
            print("Model outputs look reasonable")
        else:
            print("Model outputs are too uniform - check initialization")

        return output


if __name__ == "__main__":
    # Test the fixed model
    test_model_outputs()