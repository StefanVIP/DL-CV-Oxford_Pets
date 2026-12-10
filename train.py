import argparse
from petcv.config import EXPERIMENTS
from petcv.experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description='Обучение классификаторов пород')

    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='artifacts')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--experiments', nargs='+', choices=list(EXPERIMENTS))

    args = parser.parse_args()
    results = run_experiments(args.data, args.output, args.device, args.epochs,
                              args.batch_size, args.workers, args.experiments)

    print(results[['name', 'best_epoch', 'val_accuracy', 'val_macro_f1', 'val_loss', 'parameters']].to_string(
        index=False))


if __name__ == '__main__':
    main()
