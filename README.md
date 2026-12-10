# DL / CV — Oxford-IIIT Pet

Учебный проект по многоклассовой классификации изображений на PyTorch. Задача — определить одну из 37 пород кошек и собак по фотографии. Цель работы — реализовать полный train/validation pipeline, сравнить несколько CNN-архитектур и оценить влияние transfer learning, аугментаций и регуляризации.

## Данные

Используется [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): 7 349 изображений, 37 классов (12 пород кошек и 25 пород собак). Данные загружаются автоматически через `torchvision.datasets.OxfordIIITPet`.

| Выборка | Изображений | Назначение |
|---|---:|---|
| Train | 2 944 | Обучение |
| Validation | 736 | Сравнение экспериментов и выбор checkpoint |
| Test | 3 669 | Независимая финальная оценка |

Официальный `trainval` разделён 80/20 со стратификацией по классам (`seed=42`). Для train проверены случайное кадрирование (`RandomResizedCrop`) и горизонтальное отражение. Для validation/test и эксперимента без аугментаций используются фиксированные resize и center crop. Все изображения приводятся к размеру 224×224 и нормализуются с параметрами ImageNet.

## Структура проекта

```text
.
├── petcv/
│   ├── __init__.py
│   ├── data.py                # Dataset, DataLoader, transforms, split, device
│   ├── models.py              # SimpleCNN, ResNet18, MobileNetV3 Small
│   ├── engine.py              # Train/validation loop и checkpoint
│   ├── experiments.py         # Конфигурации и запуск экспериментов
│   └── report.py              # EDA, графики и анализ ошибок
├── reports/
│   ├── CONCLUSIONS.md
│   ├── learning_curves.png
│   ├── val_confusion_matrix.png
│   └── val_errors.png
├── tests/
│   └── test_pipeline.py
├── DL_CV_Oxford_Pets.ipynb     # Исследование и запуск в Colab
├── train.py                   # CLI для обучения
├── evaluate_test.py           # Финальная оценка выбранной модели
├── predict.py                 # Inference одного изображения
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Запуск в Google Colab

1. Открыть ноутбук DL_CV_Oxford_Pets.ipynb по кнопке [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/StefanVIP/DL-CV-Oxford_Pets/blob/DL-CV/DL_CV_Oxford_Pets.ipynb)
2. Выбрать GPU в настройках среды выполнения.
3. Выполнить все ячейки ноутбука последовательно.

В Colab используется установленная CUDA-сборка PyTorch. При установке зависимостей нужно учитывать совместимость `torch` и `torchvision`. Фактически использованные версии сохраняются в `environment.json`.

Для быстрой проверки пайплайна можно установить `EPOCHS = 1`, а для полного сравнения использовать 10 эпох и новый каталог результатов.

## Локальный запуск

Выполнять команды из корня клонированного репозитория. Рекомендуется Python 3.11–3.13 и отдельное виртуальное окружение.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для CUDA при необходимости установить совместимые сборки PyTorch и torchvision согласно [официальной инструкции](https://pytorch.org/get-started/locally/), учитывая версии из `requirements.txt`.

Запуск всех шести экспериментов:

```bash
python train.py --device cuda --epochs 10 --batch-size 32 --output artifacts_run1
```

Для Apple Silicon доступен `--device mps`, для автоматического выбора устройства — `--device auto`, для CPU — `--device cpu`. Обучение на CPU может занимать значительно больше времени.

Проверка одного эксперимента:

```bash
python train.py --device auto --epochs 1 --experiments baseline --output artifacts_smoke
```

Оценка лучшей модели на официальной тестовой выборке (после завершения выбора по validation):

```bash
python evaluate_test.py --device cuda --checkpoint artifacts_run1/best_model.pt
```

Предсказание породы на отдельном изображении (top-3 класса):

```bash
python predict.py path/to/photo.jpg --checkpoint artifacts_run1/best_model.pt --device auto
```

Файл `best_model.pt` содержит обученные веса, название архитектуры, конфигурацию, список классов и метрики. Для inference повторное обучение не требуется. Загружать следует только доверенные checkpoint.

## Эксперименты и результаты

Подробный анализ экспериментов, матрица ошибок, примеры неверных предсказаний и итоговые выводы смотри в [reports/CONCLUSIONS.md](reports/CONCLUSIONS.md).

## Тестирование

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Тесты на небольших синтетических данных проверяют разбиение, формы входных и выходных тензоров, train/validation loop, сохранение и загрузку модели, inference и полный сценарий запуска. Для них не требуется загружать полный Oxford-IIIT Pet или веса ImageNet. Они проверяют работоспособность кода, а не качество классификации.

## Артефакты

При обучении создаются `experiments.csv`, истории обучения по эпохам, checkpoint каждого эксперимента, `best_model.pt` и `selection.json`. Ноутбук дополнительно формирует графики, отчёт по классам, матрицу ошибок, `test_metrics.json`, `environment.json` и компактный `report.zip`.

Датасет, веса, временные каталоги и виртуальное окружение не хранятся в Git. Каждый новый запуск следует сохранять в отдельный output-каталог, чтобы не перезаписывать предыдущие результаты.
