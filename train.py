import torch
import torch.nn as nn
from tqdm import tqdm
from config import device, blank_token, idx_to_char
from utils import calculate_accuracy, save_checkpoint, decode_predictions


def train_model_proper(model, train_loader, val_loader, num_epochs, model_name, is_finetuned=False):
    """
    Proper training function with fixed CTC loss
    """
    model.to(device)

    # Better learning rates
    if is_finetuned:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # Increased LR

    # FIXED: CTC Loss with zero_infinity=False for stability
    criterion = nn.CTCLoss(blank=blank_token, zero_infinity=False, reduction='mean')

    # Learning rate scheduler - FIXED: removed verbose parameter
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    best_accuracy = 0.0
    patience_counter = 0
    max_patience = 100

    print(f"Starting training for {model_name}...")
    print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        batch_count = 0

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')

        for images, targets, target_lengths in progress_bar:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            # FIXED: Proper CTC loss formatting
            seq_len, batch_size, num_classes_plus_blank = outputs.shape

            # Input lengths for CTC (all sequences have same length)
            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=seq_len,
                dtype=torch.long,
                device=device
            )

            # Log softmax for CTC
            log_probs = torch.nn.functional.log_softmax(outputs, dim=2)

            # CTC loss expects: log_probs, targets, input_lengths, target_lengths
            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            if torch.isnan(loss):
                print("NaN loss detected, skipping batch")
                continue

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            train_loss += loss.item()
            batch_count += 1

            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'LR': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })

        if batch_count == 0:
            print("No batches processed this epoch")
            continue

        avg_train_loss = train_loss / batch_count
        scheduler.step(avg_train_loss)

        # Check if learning rate was reduced
        current_lr = optimizer.param_groups[0]['lr']
        if epoch > 0 and current_lr < 0.001:
            print(f"  Learning rate reduced to: {current_lr:.2e}")

        # Validation
        model.eval()
        total_correct = 0
        total_samples = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images = images.to(device)
                outputs = model(images)
                accuracy, pred_texts, target_texts = calculate_accuracy(outputs, targets, target_lengths)

                for pred, target in zip(pred_texts, target_texts):
                    total_samples += 1
                    if pred == target:
                        total_correct += 1
                    all_predictions.append(pred)
                    all_targets.append(target)

        val_accuracy = total_correct / total_samples if total_samples > 0 else 0.0

        # Analyze predictions
        unique_preds = list(set(all_predictions))
        blank_count = sum(1 for p in all_predictions if p == '')
        non_blank_ratio = (len(all_predictions) - blank_count) / len(all_predictions) if all_predictions else 0

        print(f'\nEpoch {epoch + 1}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Accuracy: {val_accuracy:.4f} ({total_correct}/{total_samples})')
        print(f'  Non-blank: {non_blank_ratio:.1%}')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.2e}')

        # Show prediction diversity
        if unique_preds:
            display_preds = [p for p in unique_preds if len(p) > 0][:6]
            print(f'  Predictions: {display_preds}')

        # Show a few samples
        if total_samples > 0:
            print(f'  Samples:')
            for i in range(min(3, len(all_predictions))):
                print(f'    "{all_predictions[i]}" -> "{all_targets[i]}"')

        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(model, optimizer, epoch, val_accuracy, f'best_{model_name}.pth')
            patience_counter = 0
            print(f'  ✓ New best model saved!')
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= max_patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

        print('-' * 60)

    print(f"Training completed. Best accuracy: {best_accuracy:.4f}")
    return best_accuracy


def compare_optimizers_proper(model_creator, train_loader, val_loader, num_epochs=10):
    """
    Proper optimizer comparison with fixed CTC loss
    """
    results = {}
    training_curves = {}

    optimizers_config = {
        'Adam': {
            'class': torch.optim.Adam,
            'lr': 0.001,
            'kwargs': {'weight_decay': 1e-4}
        },
        'SGD': {
            'class': torch.optim.SGD,
            'lr': 0.01,
            'kwargs': {'momentum': 0.9, 'nesterov': True}
        },
        'AdamW': {
            'class': torch.optim.AdamW,
            'lr': 0.001,
            'kwargs': {'weight_decay': 0.01}
        },
        'RMSprop': {
            'class': torch.optim.RMSprop,
            'lr': 0.001,
            'kwargs': {'alpha': 0.9, 'momentum': 0.9}
        }
    }

    for opt_name, config in optimizers_config.items():
        print(f"\n{'=' * 50}")
        print(f"=== Testing {opt_name} optimizer ===")
        print(f"{'=' * 50}")

        # Create fresh model for each optimizer
        model = model_creator()
        model.to(device)

        # Create optimizer
        optimizer = config['class'](model.parameters(), lr=config['lr'], **config['kwargs'])

        # FIXED: CTC Loss
        criterion = nn.CTCLoss(blank=blank_token, zero_infinity=False)

        best_accuracy = 0.0
        accuracy_history = []
        loss_history = []

        for epoch in range(num_epochs):
            # Training
            model.train()
            epoch_loss = 0.0
            batch_count = 0

            for images, targets, target_lengths in train_loader:
                images = images.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                optimizer.zero_grad()
                outputs = model(images)

                # FIXED: Proper CTC formatting
                seq_len, batch_size, _ = outputs.shape
                input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)

                log_probs = torch.nn.functional.log_softmax(outputs, dim=2)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    batch_count += 1

            avg_epoch_loss = epoch_loss / batch_count if batch_count > 0 else float('inf')
            loss_history.append(avg_epoch_loss)

            # Validation
            model.eval()
            total_correct = 0
            total_samples = 0
            with torch.no_grad():
                for images, targets, target_lengths in val_loader:
                    images = images.to(device)
                    outputs = model(images)
                    accuracy, pred_texts, target_texts = calculate_accuracy(outputs, targets, target_lengths)

                    for pred, target in zip(pred_texts, target_texts):
                        total_samples += 1
                        if pred == target:
                            total_correct += 1

            val_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
            accuracy_history.append(val_accuracy)

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy

            print(f'  Epoch {epoch + 1}: Loss: {avg_epoch_loss:.4f}, Acc: {val_accuracy:.4f}')

        results[opt_name] = best_accuracy
        training_curves[opt_name] = {
            'accuracy': accuracy_history,
            'loss': loss_history
        }

        print(f"\n{opt_name} Summary:")
        print(f"  Best Accuracy: {best_accuracy:.4f}")
        print(f"  Final Loss: {loss_history[-1]:.4f}")

    # Print comparison results
    print(f"\n{'=' * 60}")
    print("=== OPTIMIZER COMPARISON RESULTS ===")
    print(f"{'=' * 60}")

    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for opt_name, accuracy in sorted_results:
        print(f"{opt_name:8}: {accuracy:.4f} accuracy")

    return results, training_curves


def quick_optimizer_test(model_creator, train_loader, val_loader, num_epochs=5):
    """
    Quick optimizer test with fixed CTC loss
    """
    print("\n=== QUICK OPTIMIZER TEST (5 epochs) ===")

    optimizers_config = {
        'Adam': {'class': torch.optim.Adam, 'lr': 0.001},
        'SGD': {'class': torch.optim.SGD, 'lr': 0.01, 'momentum': 0.9},
        'AdamW': {'class': torch.optim.AdamW, 'lr': 0.001},
    }

    results = {}

    for opt_name, config in optimizers_config.items():
        print(f"\nTesting {opt_name}...")

        model = model_creator()
        model.to(device)

        if opt_name == 'SGD':
            optimizer = config['class'](model.parameters(), lr=config['lr'], momentum=config['momentum'])
        else:
            optimizer = config['class'](model.parameters(), lr=config['lr'])

        # FIXED: CTC Loss
        criterion = nn.CTCLoss(blank=blank_token, zero_infinity=False)

        best_accuracy = 0.0

        for epoch in range(num_epochs):
            model.train()
            # One training pass
            for images, targets, target_lengths in train_loader:
                images = images.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                optimizer.zero_grad()
                outputs = model(images)

                # FIXED: Proper CTC formatting
                seq_len, batch_size, _ = outputs.shape
                input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)

                log_probs = torch.nn.functional.log_softmax(outputs, dim=2)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

            # Quick validation
            model.eval()
            total_correct = 0
            total_samples = 0
            with torch.no_grad():
                for images, targets, target_lengths in val_loader:
                    images = images.to(device)
                    outputs = model(images)
                    accuracy, pred_texts, target_texts = calculate_accuracy(outputs, targets, target_lengths)

                    for pred, target in zip(pred_texts, target_texts):
                        total_samples += 1
                        if pred == target:
                            total_correct += 1

            val_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy

            print(f'  Epoch {epoch + 1}: Acc: {val_accuracy:.4f}')

        results[opt_name] = best_accuracy
        print(f"{opt_name} best: {best_accuracy:.4f}")

    return results


# For backward compatibility
compare_optimizers_simple = compare_optimizers_proper