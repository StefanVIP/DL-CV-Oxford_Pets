import argparse

import torch
from PIL import Image

from petcv.data import get_device, make_transform
from petcv.engine import load_checkpoint


@torch.inference_mode()
def predict_image(model, image, classes, device, image_size=224, top_k=3):
    x = make_transform(False, image_size=image_size)(image.convert('RGB')).unsqueeze(0).to(device)
    probabilities = model(x).softmax(dim=1)[0]
    scores, indices = probabilities.topk(min(top_k, len(classes)))

    return [(classes[i], float(score)) for i, score in zip(indices.cpu().tolist(), scores.cpu().tolist())]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('image')
    parser.add_argument('--checkpoint', default='artifacts/best_model.pt')
    parser.add_argument('--device', default='auto')

    args = parser.parse_args()
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)

    with Image.open(args.image) as image:
        for label, score in predict_image(model, image, checkpoint['classes'], device,
                                          checkpoint['config']['image_size']):
            print(f'{label}: {score:.2%}')


if __name__ == '__main__':
    main()
