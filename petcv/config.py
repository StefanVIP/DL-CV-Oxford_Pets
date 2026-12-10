# Общие гиперпараметры обучения
DEFAULT_CONFIG = {
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'image_size': 224,
    'optimizer': 'AdamW',
}

# Конфигурации экспериментов
EXPERIMENTS = {
    'baseline': {
        'architecture': 'simple_cnn',
        'pretrained': False,
        'augmentation': True,
        'comment': 'Небольшая CNN с нуля',
    },

    'resnet_scratch': {
        'architecture': 'resnet18',
        'pretrained': False,
        'augmentation': True,
        'comment': 'Влияние архитектуры относительно baseline',
    },

    'resnet_pretrained': {
        'architecture': 'resnet18',
        'pretrained': True,
        'augmentation': True,
        'comment': 'Влияние предобучения; fine-tuning всех слоёв',
    },

    'mobilenet_pretrained': {
        'architecture': 'mobilenet_v3_small',
        'pretrained': True,
        'augmentation': True,
        'comment': 'Более компактная готовая архитектура',
    },

    'resnet_no_aug': {
        'architecture': 'resnet18',
        'pretrained': True,
        'augmentation': False,
        'comment': 'Влияние отключения аугментаций',
    },

    'resnet_more_decay': {
        'architecture': 'resnet18',
        'pretrained': True,
        'augmentation': True,
        'weight_decay': 1e-2,
        'comment': 'Влияние более сильного weight decay',
    },
}
