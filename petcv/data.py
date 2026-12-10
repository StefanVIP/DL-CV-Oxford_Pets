from pathlib import Path
import random

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SEED = 42


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Повторяемость в пределах одной среды; разные GPU могут отличаться.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def make_transform(train=False, augmentation=True, image_size=224):
    if train and augmentation:
        operations = [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    else:
        operations = [
            transforms.Resize(round(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
        ]
    return transforms.Compose(operations + [
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)
    ])


def split_indices(root, seed=SEED, val_size=0.2):
    # Порядок строк соответствует порядку OxfordIIITPet(split='trainval').
    annotation = Path(root) / 'oxford-iiit-pet' / 'annotations' / 'trainval.txt'
    labels = np.array([int(line.split()[1]) - 1 for line in annotation.read_text().splitlines() if line.strip()])

    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=val_size, random_state=seed,
        stratify=labels,
    )

    assert not set(train_idx) & set(val_idx)

    return train_idx, val_idx, labels


def make_loader(dataset, batch_size, workers, device, shuffle=False, seed=SEED):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == 'cuda',
        generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
    )


def make_loaders(root, device, batch_size=32, workers=2, seed=SEED,
                 augmentation=True, image_size=224):
    # Два экземпляра одного датасета нужны для разных transforms.
    train_data = datasets.OxfordIIITPet(root, split='trainval', target_types='category',
                                        transform=make_transform(True, augmentation, image_size), download=True)
    val_data = datasets.OxfordIIITPet(root, split='trainval', target_types='category',
                                      transform=make_transform(False, image_size=image_size), download=False)
    train_idx, val_idx, labels = split_indices(root, seed)

    assert len(labels) == len(train_data) == len(val_data)
    assert train_data.classes == val_data.classes

    train_loader = make_loader(Subset(train_data, train_idx), batch_size, workers, device, True, seed)
    val_loader = make_loader(Subset(val_data, val_idx), batch_size, workers, device, False, seed)

    return train_loader, val_loader, train_data.classes


def make_test_loader(root, device, classes, batch_size=32, workers=2, image_size=224):
    data = datasets.OxfordIIITPet(root, split='test', target_types='category',
                                  transform=make_transform(False, image_size=image_size), download=True)

    if data.classes != classes:
        raise ValueError('Порядок классов test отличается от train')

    return make_loader(data, batch_size, workers, device)


def get_device(name='auto'):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна. В Colab выберите GPU в настройках среды.')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS недоступен')

    return torch.device(name)
