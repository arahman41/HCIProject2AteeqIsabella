import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from config import device, img_height
from crnn_model import create_model
from utils import decode_predictions
import os
import glob


class VideoTextRecognizer:
    def __init__(self, model_path=None, rnn_type='LSTM'):
        self.device = device
        self.rnn_type = rnn_type

        # Find model if not specified
        if model_path is None or not os.path.exists(model_path):
            model_path = self._find_best_model()

        if model_path is None:
            raise FileNotFoundError("No trained model found. Please train a model first.")

        print(f"Loading model from: {model_path}")

        # Create model architecture
        self.model = create_model(rnn_type=rnn_type, use_pretrained=False)

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Try to load directly, but this might fail if architecture differs
            try:
                self.model.load_state_dict(checkpoint)
            except:
                # If direct loading fails, try to handle state dict keys
                new_state_dict = {}
                for k, v in checkpoint.items():
                    if k.startswith('module.'):
                        k = k[7:]  # Remove 'module.' prefix
                    new_state_dict[k] = v
                self.model.load_state_dict(new_state_dict)

        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")

        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Grayscale(),
            transforms.Resize((img_height, img_height * 4)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _find_best_model(self):
        """Find the best available model file"""
        patterns = ['best_*.pth', '*.pth', '*.pt']

        for pattern in patterns:
            files = glob.glob(pattern)
            if files:
                # Prefer models in this order: FineTuned, LSTM, GRU, others
                for prefix in ['FineTuned', 'LSTM', 'GRU']:
                    for file in files:
                        if prefix in file:
                            return file
                return files[0]  # Return first found

        return None

    def preprocess_frame(self, frame):
        """Preprocess frame for model input"""
        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = self.transform(frame_rgb)
            return image.unsqueeze(0)  # Add batch dimension
        except Exception as e:
            print(f"Error preprocessing frame: {e}")
            return None

    def recognize_text(self, image_tensor):
        """Recognize text from image tensor"""
        try:
            with torch.no_grad():
                outputs = self.model(image_tensor.to(self.device))
                predictions = decode_predictions(outputs)
            return predictions[0] if predictions else ""
        except Exception as e:
            print(f"Error in text recognition: {e}")
            return "ERROR"

    def draw_text_on_frame(self, frame, text, position=(10, 30)):
        """Draw text on frame with background"""
        if len(text) == 0:
            text = "No text detected"

        # Add background for better visibility
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        x, y = position
        cv2.rectangle(frame, (x - 5, y - 25), (x + text_size[0] + 5, y + text_size[1] - 5),
                      (0, 0, 0), -1)

        # Add text
        cv2.putText(frame, f'Text: {text}', position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame

    def process_video(self, video_path=0, output_path='output.mp4'):
        """Process video for text recognition"""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Error: Cannot open video source {video_path}")
            print("Trying different video source indices...")
            # Try different webcam indices
            for i in range(3):
                cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    print(f"Found video source at index {i}")
                    break
            else:
                print("No video sources found")
                return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Video source: {width}x{height} at {fps} FPS")

        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print("Video recognition started!")
        print("Controls:")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save current frame")
        print("  - Press 'p' to pause/resume")
        print("Tips for better recognition:")
        print("  - Ensure text is clear and well-lit")
        print("  - Hold text steady in frame")
        print("  - Use large, clear fonts")

        frame_count = 0
        recognized_text = "Initializing..."
        paused = False

        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video stream")
                    break

                # Process every 3rd frame for performance
                if frame_count % 3 == 0:
                    image_tensor = self.preprocess_frame(frame)
                    if image_tensor is not None:
                        try:
                            recognized_text = self.recognize_text(image_tensor)
                            if frame_count % 30 == 0:  # Print every 30 frames to reduce spam
                                print(f"Frame {frame_count}: {recognized_text}")
                        except Exception as e:
                            print(f"Recognition error at frame {frame_count}: {e}")
                            recognized_text = "ERROR"

                # Draw results
                frame = self.draw_text_on_frame(frame, recognized_text)

                # Add frame info
                cv2.putText(frame, f'Frame: {frame_count}', (10, height - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, f'Model: {self.rnn_type}', (width - 150, height - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                if paused:
                    cv2.putText(frame, 'PAUSED', (width // 2 - 50, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                # Show frame
                cv2.imshow('Text Recognition - Press Q to quit, P to pause', frame)
                out.write(frame)

            frame_count += 1

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f'captured_frame_{frame_count}.jpg'
                cv2.imwrite(filename, frame)
                print(f"Frame saved as '{filename}'")
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"Video processing completed! Output: {output_path}")

    def process_image_file(self, image_path):
        """Process a single image file"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Error: Could not load image from {image_path}")
                return None

            image_tensor = self.preprocess_frame(image)
            if image_tensor is not None:
                text = self.recognize_text(image_tensor)
                print(f"Recognized text: '{text}'")

                # Display the image with recognized text
                result_image = self.draw_text_on_frame(image, text)
                cv2.imshow('Text Recognition Result', result_image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

                return text
            return None
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return None


def test_with_image():
    """Test the recognizer with a static image"""
    print("Testing with static image...")

    # Create a test image
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255
    cv2.putText(img, 'TEST123', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.imwrite('test_image.jpg', img)

    recognizer = VideoTextRecognizer(rnn_type='LSTM')
    result = recognizer.process_image_file('test_image.jpg')
    return result


if __name__ == "__main__":
    # Test with image first
    test_result = test_with_image()

    if test_result:
        print("Image test successful! Starting video recognition...")
        # Then run video
        recognizer = VideoTextRecognizer(rnn_type='LSTM')
        recognizer.process_video(0)  # Webcam
    else:
        print("Image test failed. Please check your model and try again.")