import numpy as np
import os

def get_dataset_paths(dataset_name):
    """
    Retorna os caminhos dos arquivos baseados no nome do dataset fornecido.
    Utiliza um dicionário centralizado.
    """
    dir_atual = os.getcwd()
    data_dir = os.path.join(dir_atual, "DGCG+/data", "Features-Labels-Lists")
    bin_path = os.path.join(dir_atual, "UDLF", "bin")

    # Mapeamento centralizado de configurações de caminho para cada dataset
    dataset_configs = {
        'flowers': {
            'list_name': "listFlowers.txt",
            'class_name': "labels.txt",
            'resnet_name': "cnn-last_linear-resnet152.npz",
            'senet_name': "cnn-last_linear-senet154.npz",
            'vit_name': "features_vit-b16_flowers.npy"
        },
        'cub200': {
            'list_name': "listCub.txt",
            'class_name': "labels_cub200.npy",
            'resnet_name': "cub200_resnet152.npy",
            'senet_name': "cub200_senet.npy",
            'vit_name': "features_vit_cub200.npy"
        },
        'pets': {
            'list_name': "pets_lists.txt",
            'class_name': "pets_labels.txt",
            'resnet_name': "pets_resnet.npy",
            'senet_name': "pets_senet.npy",
            'vit_name': "pets_vit16.npy"
        },
        'corel': {
            'list_name': "corel5k_lists.txt",
            'class_name': "corel5k_labels.txt",
            'resnet_name': "cnn-last_linear-resnet152_corel.npz",
            'senet_name': None,  # Não suportado no pipeline original
            'vit_name': "features_vit-b16_corel5k.npy"
        }
    }

    if dataset_name not in dataset_configs:
        raise ValueError(f"Dataset '{dataset_name}' não suportado.")

    config = dataset_configs[dataset_name]

    paths = {
        'data_dir': data_dir,
        'list_path': os.path.join(data_dir, config['list_name']) if config.get('list_name') else None,
        'class_path': os.path.join(data_dir, config['class_name']) if config.get('class_name') else None,
        'resnet_path': os.path.join(data_dir, config['resnet_name']) if config.get('resnet_name') else None,
        'senet_path': os.path.join(data_dir, config['senet_name']) if config.get('senet_name') else None,
        'vit_path': os.path.join(data_dir, config['vit_name']) if config.get('vit_name') else None,
        'main_path': dir_atual,
        'bin_path': bin_path
    }
    
    return paths

def load_data(dataset_name, feat_extractor, paths):
    """
    Carrega as features e labels do dataset selecionado.
    """
    
    # 1. Carregamento unificado de Features
    extractor_key = f"{feat_extractor}_path"
    if extractor_key not in paths or not paths[extractor_key]:
        raise ValueError(f"Extrator de features '{feat_extractor}' não suportado para '{dataset_name}'.")

    feat_path = paths[extractor_key]
    
    # Verifica dinamicamente o formato e carrega as features corretamente
    if feat_path.endswith('.npz'):
        features = np.load(feat_path)['features']
    elif feat_path.endswith('.npy'):
        features = np.load(feat_path)
    else:
        raise ValueError(f"Formato de arquivo de features não reconhecido em: {feat_path}")

    # 2. Carregamento de Labels (Condicionado pela estrutura física dos arquivos de cada dataset)
    class_path = paths['class_path']
    list_path = paths['list_path']

    if dataset_name == 'flowers':
        with open(list_path, 'r') as file:
            dataset_elements = [line.strip() for line in file.readlines()]
        class_size = 80
        labels = [i // class_size for i in range(len(dataset_elements))]

    elif dataset_name == 'cub200':
        labels = np.load(class_path)

    elif dataset_name in ['pets', 'corel']:
        labels = []
        with open(class_path, 'r') as file:
            for line in file:
                _, cls = line.strip().split(":")
                labels.append(int(cls))
    else:
        raise ValueError(f"Dataset '{dataset_name}' não suportado na formatação de labels.")

    return np.array(features), np.array(labels)