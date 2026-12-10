from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .models import build_model


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += n

    return {'loss': loss_sum / count, 'accuracy': correct / count}


@torch.inference_mode()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    loss_sum, correct, count = 0.0, 0, 0
    targets, predictions, confidences = [], [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        confidence, predicted = logits.softmax(dim=1).max(dim=1)
        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (predicted == labels).sum().item()
        count += n
        targets.extend(labels.cpu().tolist())
        predictions.extend(predicted.cpu().tolist())
        confidences.extend(confidence.cpu().tolist())

    metrics = {'loss': loss_sum / count, 'accuracy': correct / count,
               'macro_f1': f1_score(targets, predictions, labels=list(range(num_classes)),
                                    average='macro', zero_division=0)}

    return metrics, np.asarray(targets), np.asarray(predictions), np.asarray(confidences)


def save_checkpoint(path, model, classes, config, epoch, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'classes': list(classes), 'config': dict(config), 'epoch': epoch,
        'metrics': {k: float(v) for k, v in metrics.items()},
    }, path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(checkpoint['config']['architecture'], len(checkpoint['classes']), pretrained=False)

    model.load_state_dict(checkpoint['state_dict'])
    model.to(device).eval()

    return model, checkpoint


def fit(model, train_loader, val_loader, device, classes, config, checkpoint_path):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    history, best_key = [], (-float('inf'), -float('inf'))
    for epoch in range(1, config['epochs'] + 1):
        train = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val, *_ = evaluate(model, val_loader, criterion, device, len(classes))
        row = {'epoch': epoch, 'train_loss': train['loss'], 'train_accuracy': train['accuracy'],
               'val_loss': val['loss'], 'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1']}
        history.append(row)
        print(f"{config['name']} | {epoch:02d}/{config['epochs']} | train loss={train['loss']:.4f} "
              f"acc={train['accuracy']:.4f} | val loss={val['loss']:.4f} acc={val['accuracy']:.4f} "
              f"F1={val['macro_f1']:.4f}", flush=True)
        key = (val['accuracy'], -val['loss'])
        if key > best_key:
            best_key = key
            save_checkpoint(checkpoint_path, model, classes, config, epoch, val)
    return history
