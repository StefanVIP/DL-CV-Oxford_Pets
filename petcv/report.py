from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, classification_report
from torch import nn
from torchvision import datasets

from .data import get_device, make_loaders, split_indices
from .engine import load_checkpoint, evaluate


def plot_eda(root='data', seed=42):
    data = datasets.OxfordIIITPet(root, split='trainval', target_types='category', download=True)
    train_idx, val_idx, labels = split_indices(root, seed)

    counts = pd.DataFrame({'class': data.classes,
                           'train': np.bincount(labels[train_idx], minlength=len(data.classes)),
                           'val': np.bincount(labels[val_idx], minlength=len(data.classes))})

    ax = counts.set_index('class').plot.bar(figsize=(14, 4), width=.8)
    ax.set(ylabel='Количество изображений', title='Распределение классов')
    plt.tight_layout()
    plt.show()

    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))

    for ax, idx in zip(axes.flat, rng.choice(train_idx, 12, replace=False)):
        image, label = data[int(idx)]
        ax.imshow(image)
        ax.set_title(f'{data.classes[label]}\n{image.width}×{image.height}', fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    plt.show()

    return counts


def plot_histories(output):
    output = Path(output)
    results = pd.read_csv(output / 'experiments.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for name in results['name']:
        history = pd.read_csv(output / f'{name}_history.csv')
        axes[0].plot(history.epoch, history.val_accuracy, label=name)
        axes[1].plot(history.epoch, history.val_loss, label=name)

    axes[0].set(title='Validation accuracy', xlabel='Эпоха', ylabel='Accuracy')
    axes[1].set(title='Validation loss', xlabel='Эпоха', ylabel='CrossEntropy')

    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)

    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png', dpi=130)
    plt.show()

    best = results.iloc[0]['name']
    history = pd.read_csv(output / f'{best}_history.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, metric in zip(axes, ['loss', 'accuracy']):
        for split in ['train', 'val']:
            ax.plot(history.epoch, history[f'{split}_{metric}'], label=split)
        ax.set(title=f'{best}: {metric}', xlabel='Эпоха')
        ax.legend()

    fig.tight_layout()
    fig.savefig(output / 'best_train_val.png', dpi=130)
    plt.show()


def analyze_validation(checkpoint_path, root='data', device_name='auto', workers=2):
    device = get_device(device_name)
    model, ckpt = load_checkpoint(checkpoint_path, device)
    config, classes = ckpt['config'], ckpt['classes']
    _, val_loader, actual_classes = make_loaders(root, device, config['batch_size'], workers,
                                                 config['seed'], config['augmentation'], config['image_size'])

    assert classes == actual_classes

    metrics, y, pred, confidence = evaluate(model, val_loader, nn.CrossEntropyLoss(), device, len(classes))

    output = Path(checkpoint_path).parent
    report = pd.DataFrame(classification_report(y, pred, labels=list(range(len(classes))),
                                                target_names=classes, output_dict=True, zero_division=0)).T
    report.to_csv(output / 'val_classification_report.csv')

    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(output / 'val_confusion_matrix.csv')
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap='Blues')

    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
           yticklabels=classes, xlabel='Прогноз', ylabel='Истинный класс', title='Validation confusion matrix')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.tick_params(axis='y', labelsize=7)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output / 'val_confusion_matrix.png', dpi=130)
    plt.show()

    confusions = pd.DataFrame([(classes[i], classes[j], int(cm[i, j]))
                               for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j]],
                              columns=['actual', 'predicted', 'count']).sort_values('count', ascending=False)
    confusions.to_csv(output / 'val_confusions.csv', index=False)
    # val_loader не перемешан: позиции прогнозов соответствуют val_loader.dataset.indices.
    wrong = np.flatnonzero(y != pred)
    selected = wrong[np.argsort(-confidence[wrong])][:12]

    if len(selected):
        raw = datasets.OxfordIIITPet(root, split='trainval', target_types='category', download=False)
        fig, axes = plt.subplots(3, 4, figsize=(13, 9))
        for ax in axes.flat:
            ax.axis('off')
        for ax, pos in zip(axes.flat, selected):
            image, label = raw[int(val_loader.dataset.indices[pos])]
            assert label == y[pos]
            ax.imshow(image)
            ax.set_title(f'True: {classes[y[pos]]}\nPred: {classes[pred[pos]]} ({confidence[pos]:.0%})', fontsize=8)

        fig.tight_layout()
        fig.savefig(output / 'val_errors.png', dpi=130)
        plt.show()

    return metrics, report.loc[classes].sort_values('f1-score'), confusions
