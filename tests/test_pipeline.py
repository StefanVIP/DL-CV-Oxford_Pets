import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from petcv.data import make_loaders, make_test_loader, make_transform, get_device
from petcv.engine import fit, evaluate, load_checkpoint, train_one_epoch
from petcv.models import build_model
from predict import predict_image


@pytest.fixture(scope='session', autouse=True)
def limit_threads():
    torch.set_num_threads(2)


@pytest.fixture
def fake_oxford(tmp_path):
    # Синтетические изображения и официальная структура аннотаций;
    # это тест интерфейса датасета, не проверка качества классификации.
    base = tmp_path / 'oxford-iiit-pet'
    (base / 'images').mkdir(parents=True)
    (base / 'annotations' / 'trimaps').mkdir(parents=True)
    rng = np.random.default_rng(42)

    for split, start, count in [('trainval', 0, 10), ('test', 10, 2)]:
        lines = []
        for label, name in enumerate(['Abyssinian', 'beagle', 'pug'], start=1):
            for i in range(start, start + count):
                image_id = f'{name}_{i}'
                Image.fromarray(rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)).save(
                    base / 'images' / f'{image_id}.jpg')
                lines.append(f'{image_id} {label} 1 1\n')
        (base / 'annotations' / f'{split}.txt').write_text(''.join(lines))

    return tmp_path


def test_data(fake_oxford):
    device = torch.device('cpu')
    train, val, classes = make_loaders(fake_oxford, device, batch_size=4, workers=0, image_size=64)

    assert (len(train.dataset), len(val.dataset), len(classes)) == (24, 6, 3)
    assert set(train.dataset.indices).isdisjoint(val.dataset.indices)
    assert len(set(train.dataset.indices) | set(val.dataset.indices)) == 30
    assert train.dataset.dataset.transform is not val.dataset.dataset.transform

    x, y = next(iter(train))

    assert x.shape == (4, 3, 64, 64) and y.dtype == torch.int64
    assert torch.equal(val.dataset[0][0], val.dataset[0][0])

    test = make_test_loader(fake_oxford, device, classes, batch_size=4, workers=0, image_size=64)

    assert len(test.dataset) == 6


@pytest.mark.parametrize('architecture', ['simple_cnn', 'resnet18', 'mobilenet_v3_small'])
def test_train_and_eval(architecture):
    torch.manual_seed(42)
    device = torch.device('cpu')
    model = build_model(architecture, 3).to(device)
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 0])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    before = next(model.parameters()).detach().clone()
    train = train_one_epoch(model, loader, optimizer, criterion, device)

    assert not torch.equal(before, next(model.parameters()))
    assert np.isfinite(train['loss'])

    metrics, targets, preds, confidence = evaluate(model, loader, criterion, device, 3)

    assert len(targets) == len(preds) == len(confidence) == 4
    assert 0 <= metrics['accuracy'] <= 1 and 0 <= metrics['macro_f1'] <= 1
    assert not model.training


def test_checkpoint(fake_oxford, tmp_path):
    device = torch.device('cpu')
    train, val, classes = make_loaders(fake_oxford, device, batch_size=4, workers=0, image_size=64)
    config = dict(name='smoke', architecture='simple_cnn', pretrained=False, lr=0.001,
                  weight_decay=0.0001, epochs=1, batch_size=4, image_size=64)
    model = build_model(config['architecture'], len(classes))
    path = tmp_path / 'model.pt'
    history = fit(model, train, val, device, classes, config, path)
    restored, checkpoint = load_checkpoint(path, device)
    x, _ = next(iter(val))

    model.eval()

    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x))

    metrics, *_ = evaluate(restored, val, nn.CrossEntropyLoss(), device, len(classes))

    assert metrics == checkpoint['metrics']
    assert history[0]['val_accuracy'] == metrics['accuracy']

    image, _ = datasets.OxfordIIITPet(fake_oxford, split='trainval')[0]
    result = predict_image(restored, image, classes, device, image_size=64)

    assert len(result) == 3 and sum(score for _, score in result) == pytest.approx(1, abs=1e-6)


def test_cuda_guard():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match='CUDA'):
            get_device('cuda')


def test_complete_runner(fake_oxford, tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from petcv.experiments import run_experiments
    from petcv.report import plot_histories, analyze_validation
    from evaluate_test import evaluate_test

    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    output = tmp_path / 'run'
    results = run_experiments(fake_oxford, output, 'cpu', epochs=1, batch_size=4, workers=0, names=['baseline'])

    assert results.iloc[0]['name'] == 'baseline'
    assert (output / 'best_model.pt').is_file()

    plot_histories(output)
    analyze_validation(output / 'best_model.pt', fake_oxford, 'cpu', 0)
    metrics = evaluate_test(output / 'best_model.pt', fake_oxford, 'cpu', 0)

    assert metrics['num_images'] == 6

    for name in ['experiments.csv', 'learning_curves.png', 'val_confusion_matrix.csv', 'test_metrics.json']:
        assert (output / name).is_file()
