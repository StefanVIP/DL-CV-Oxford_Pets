from pathlib import Path
import json
import shutil
import time

import pandas as pd
import torch
from torch import nn

from .data import get_device, make_loaders, seed_everything, SEED
from .engine import fit, load_checkpoint, evaluate
from .models import build_model

# Сравнение scratch/pretrained: одинаковая архитектура и гиперпараметры.
EXPERIMENTS = {
    'baseline': dict(architecture='simple_cnn', pretrained=False, augmentation=True,
                     comment='Небольшая CNN с нуля'),
    'resnet_scratch': dict(architecture='resnet18', pretrained=False, augmentation=True,
                           comment='Влияние архитектуры относительно baseline'),
    'resnet_pretrained': dict(architecture='resnet18', pretrained=True, augmentation=True,
                              comment='Влияние предобучения; fine-tuning всех слоёв'),
    'mobilenet_pretrained': dict(architecture='mobilenet_v3_small', pretrained=True, augmentation=True,
                                 comment='Более компактная готовая архитектура'),
    'resnet_no_aug': dict(architecture='resnet18', pretrained=True, augmentation=False,
                          comment='Влияние отключения аугментаций'),
    'resnet_more_decay': dict(architecture='resnet18', pretrained=True, augmentation=True, weight_decay=1e-2,
                              comment='Влияние более сильного weight decay'),
}


def run_experiments(root='data', output='artifacts', device_name='auto', epochs=10,
                    batch_size=32, workers=2, names=None, seed=SEED):
    if epochs < 1 or batch_size < 2 or workers < 0:
        raise ValueError('Некорректные настройки обучения')
    device = get_device(device_name)
    print('Device:', device, torch.cuda.get_device_name(0) if device.type == 'cuda' else '')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Не перезаписываем результаты прошлых запусков молча.
    if (output / 'experiments.csv').exists() or (output / 'checkpoints').exists():
        raise FileExistsError(f'Выберите новый output: {output} уже содержит эксперимент')
    names = list(EXPERIMENTS) if names is None else list(names)
    if not names or len(set(names)) != len(names) or any(n not in EXPERIMENTS for n in names):
        raise ValueError('Некорректный список экспериментов')
    rows = []
    for name in names:
        seed_everything(seed)
        config = dict(name=name, lr=3e-4, weight_decay=1e-4, epochs=epochs,
                      batch_size=batch_size, seed=seed, image_size=224, optimizer='AdamW')
        config.update(EXPERIMENTS[name])
        train_loader, val_loader, classes = make_loaders(root, device, batch_size, workers,
                                                        seed, config['augmentation'], config['image_size'])
        print(f'Train: {len(train_loader.dataset)}, val: {len(val_loader.dataset)}, classes: {len(classes)}')
        model = build_model(config['architecture'], len(classes), config['pretrained']).to(device)
        params = sum(p.numel() for p in model.parameters())
        path = output / 'checkpoints' / f'{name}.pt'
        start = time.perf_counter()
        history = fit(model, train_loader, val_loader, device, classes, config, path)
        elapsed = time.perf_counter() - start
        pd.DataFrame(history).to_csv(output / f'{name}_history.csv', index=False)
        # Проверка загрузки сохранённого checkpoint и повторной оценки val.
        del model
        restored, checkpoint = load_checkpoint(path, device)
        metrics, *_ = evaluate(restored, val_loader, nn.CrossEntropyLoss(), device, len(classes))
        for key, value in metrics.items():
            if abs(value - checkpoint['metrics'][key]) > 1e-4:
                raise RuntimeError(f'Метрика {key} после загрузки изменилась')
        rows.append({**config, 'parameters': params, 'best_epoch': checkpoint['epoch'],
                     'val_accuracy': metrics['accuracy'], 'val_macro_f1': metrics['macro_f1'],
                     'val_loss': metrics['loss'], 'train_seconds': round(elapsed, 1),
                     'checkpoint_bytes': path.stat().st_size, 'device': str(device)})
        pd.DataFrame(rows).to_csv(output / 'experiments.csv', index=False)
        del restored, train_loader, val_loader
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    results = pd.DataFrame(rows).sort_values(['val_accuracy', 'val_loss'], ascending=[False, True])
    results.to_csv(output / 'experiments.csv', index=False)
    winner = results.iloc[0]['name']
    shutil.copy2(output / 'checkpoints' / f'{winner}.pt', output / 'best_model.pt')
    (output / 'selection.json').write_text(json.dumps({'winner': winner, 'criterion': 'max val_accuracy; min val_loss on ties'}, indent=2))
    return results
