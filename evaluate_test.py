import argparse
import json
from pathlib import Path
from torch import nn
from petcv.data import get_device, make_test_loader
from petcv.engine import load_checkpoint, evaluate


def evaluate_test(checkpoint_path, root='data', device_name='auto', workers=2):
    # Запускать после завершения выбора модели. Не подбирать по test.
    device = get_device(device_name)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint['config']
    loader = make_test_loader(root, device, checkpoint['classes'], config['batch_size'], workers, config['image_size'])
    metrics, *_ = evaluate(model, loader, nn.CrossEntropyLoss(), device, len(checkpoint['classes']))
    result = {'model': config['name'], 'num_images': len(loader.dataset), **metrics}
    path = Path(checkpoint_path).parent / 'test_metrics.json'

    path.write_text(json.dumps(result, indent=2))

    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='artifacts/best_model.pt')
    parser.add_argument('--data', default='data')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--workers', type=int, default=2)

    args = parser.parse_args()

    print(evaluate_test(args.checkpoint, args.data, args.device, args.workers))
