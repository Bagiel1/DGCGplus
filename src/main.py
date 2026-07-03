import numpy as np
import random
import os
import torch
from tqdm import tqdm

# Importações dos nossos módulos refatorados
from config import ExperimentConfig
from data_loader import load_data, get_dataset_paths
from graph_builder import (run_ball_tree, compute_correlation_matrix, find_threshold, 
                           rbo_matrix, jaccardK, jaccardK_median, jaccardKMax,
                           compute_reciprocal_score, compute_coef_for_threshold, 
                           compute_authority_score, matrix_dist, compute_matrix_efec)
from utils import create_folds, compute_confidence_interval
from gcn_model import GCNClassifier

CORRELATION_FUNCTIONS = {
    'rbo': rbo_matrix, 
    'jaccard_max': jaccardKMax, 
    'jaccard_median': jaccardK_median, 
    'jaccardk': jaccardK
}

def main():
    # 1. Inicialização das configurações
    config_obj = ExperimentConfig()
    
    # ==========================================
    #      EXPERIMENT CONTROL PANEL
    # ==========================================
    DATASET_TO_USE = 'flowers'
    FEATURES_EXTRACTOR = 'resnet'
    
    # A. Configuração da Topologia do Grafo
    GRAPH_TYPE = 'dgcg'              # Opções: 'knn', 'rec', 'dgcg'
    DGCG_CORRELATION = 'rbo'         # Opções: chaves de CORRELATION_FUNCTIONS (Ignorado se GRAPH_TYPE != 'dgcg')
    USE_AUTOMATIC_THRESHOLD = True   # Ignorado se GRAPH_TYPE != 'dgcg'
    MANUAL_THRESHOLD = 0.4           # Ignorado se GRAPH_TYPE != 'dgcg'
    
    # B. Configuração dos Pesos das Arestas
    USE_WEIGHTS = True               # True (ex: DGCG+, kNN+) ou False (ex: DGCG, kNN)
    WEIGHT_MEASURE = 'mutual'        # Opções: 'mutual', 'dist'. (Ignorado se USE_WEIGHTS = False)
    
    # ==========================================

    # Ajuste de hiperparâmetros específicos por dataset
    if DATASET_TO_USE == 'cub200':
        config_obj.learning_rate = 0.01

    # 2. Carregamento de Dados
    try:
        paths = get_dataset_paths(DATASET_TO_USE)
    except ValueError as e:
        print(f"Erro ao obter caminhos: {e}")
        return

    print(f"--> Carregando dataset '{DATASET_TO_USE}' com features '{FEATURES_EXTRACTOR}'...")
    features, labels = load_data(DATASET_TO_USE, FEATURES_EXTRACTOR, paths)

    # 3. Construção das Ranked Lists (Base para tudo: kNN, Rec, DGCG e Mutual Score)
    cache_file_ranked = f'cache/ranked_lists_{DATASET_TO_USE}_{config_obj.L}_{FEATURES_EXTRACTOR}.npy'
    if os.path.exists(cache_file_ranked):
        print("--> Carregando ranked_lists do cache...")
        ranked_lists = np.load(cache_file_ranked)
    else:
        print("--> Calculando novas ranked_lists (BallTree)...")
        ranked_lists = run_ball_tree(features, k=config_obj.L)
        os.makedirs('cache', exist_ok=True)
        np.save(cache_file_ranked, ranked_lists)

    # 4. Lógica de Ponderação (Edge Weighting)
    efec = None
    if USE_WEIGHTS:
        if WEIGHT_MEASURE == 'mutual':
            cache_file_efec = f"cache/efec_{DATASET_TO_USE}_mutual_{config_obj.top_k}_{FEATURES_EXTRACTOR}.npy"
            if os.path.exists(cache_file_efec):
                print("--> Carregando scores de vizinhança mútua do cache...")
                efec = np.load(cache_file_efec).tolist()
            else:
                print("--> Calculando scores de vizinhança mútua (Mutual Neighborhood Score)...")
                efec = []
                for i in range(np.shape(features)[0]):
                    efec.append(compute_reciprocal_score(ranked_lists, i, config_obj.top_k))
                np.save(cache_file_efec, np.array(efec))
            
            ponder_matrix = compute_matrix_efec(efec, features)
            
        elif WEIGHT_MEASURE == 'dist':
            print("--> Calculando matriz de ponderação por distância...")
            ponder_matrix = matrix_dist(features)
        else:
            raise ValueError(f"Medida de peso '{WEIGHT_MEASURE}' não suportada.")
    else:
        print("--> Grafo não ponderado (USE_WEIGHTS = False).")
        n_samples = np.shape(features)[0]
        ponder_matrix = np.ones((n_samples, n_samples))

    # 5. Lógica de Topologia (Apenas se for DGCG)
    correlation_matrix = 0
    threshold_to_use = 0
    
    if GRAPH_TYPE == 'dgcg':
        if DGCG_CORRELATION not in CORRELATION_FUNCTIONS:
            print(f"Erro: Função de correlação '{DGCG_CORRELATION}' não reconhecida.")
            return
            
        selected_correlation_func = CORRELATION_FUNCTIONS[DGCG_CORRELATION]
        cache_file_corr = f"cache/corr_matrix_{DATASET_TO_USE}_{DGCG_CORRELATION}_{config_obj.top_k}_{FEATURES_EXTRACTOR}.npy"
        
        if os.path.exists(cache_file_corr):
            print("--> Carregando matriz de correlação de rank do cache...")
            correlation_matrix = np.load(cache_file_corr)
        else:
            print("--> Calculando nova matriz de correlação de rank...")
            correlation_matrix = compute_correlation_matrix(
                ranked_lists, top_k=config_obj.top_k, L=config_obj.L, correlation_func=selected_correlation_func
            )
            np.save(cache_file_corr, correlation_matrix)

        # Encontrando o Threshold do DGCG
        if USE_AUTOMATIC_THRESHOLD:
            print("--> Buscando threshold guiado por densidade...")
            best_threshold, densidade, _ = find_threshold(
                correlation_matrix=correlation_matrix, 
                ranked_lists=ranked_lists, 
                k_graph=config_obj.k_graph
            )
            threshold_to_use = best_threshold
            print(f"--> Threshold Automático Encontrado: {threshold_to_use:.4f} (Densidade: {densidade:.4f})")
        else:
            threshold_to_use = MANUAL_THRESHOLD
            densidade = compute_coef_for_threshold(correlation_matrix, ranked_lists, threshold_to_use, config_obj.k_graph)
            print(f"--> Usando limiar manual: {threshold_to_use:.4f} (Densidade: {densidade:.4f})")

    # 6. Preparação para o Treinamento
    SEED = 1234
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)   

    print(f'\n--- Iniciando Experimento ({GRAPH_TYPE.upper()}) ---')
                
    # Inicializando o classificador com o objeto de configuração
    clf = GCNClassifier('gcn-net', ranked_lists, len(labels), config_obj=config_obj)
    
    folds = create_folds(features, labels, n_folds=config_obj.N_folds)
    fold_acuracies = []


    # 7. Execução dos Folds
    for fold_idx, (test_idx, train_idx) in enumerate(tqdm(folds, desc="Avaliando Folds")):
        repetition_accuracies = []           

        for _ in range(config_obj.N_repetitions):
            clf.prepare(
                test_index=test_idx, train_index=train_idx, features=features, 
                labels=labels, graph_type=GRAPH_TYPE, matrix=correlation_matrix, 
                limiar=threshold_to_use, ponder=ponder_matrix
            )
            _, predictions, predictions_all = clf.train_and_predict()
            
            test_labels = [labels[i] for i in test_idx]
            acc = sum(1 for i, p in enumerate(predictions) if test_labels[i] == p) / len(predictions)
            repetition_accuracies.append(acc)
                
        mean_acc_for_fold = np.mean(repetition_accuracies)
        fold_acuracies.append(mean_acc_for_fold)


    final_mean, final_std = compute_confidence_interval(fold_acuracies)
    
    print("\n" + "="*40)
    print("           RESULTADOS FINAIS           ")
    print("="*40)
    print(f"Dataset      : {DATASET_TO_USE.upper()}")
    print(f"Features     : {FEATURES_EXTRACTOR.upper()}")
    print(f"Grafo        : {GRAPH_TYPE.upper()}{'+' if USE_WEIGHTS else ''}")
    if GRAPH_TYPE == 'dgcg':
        print(f"Correlação   : {DGCG_CORRELATION.upper()}")
        print(f"Threshold    : {threshold_to_use:.4f}")
    if USE_WEIGHTS:
        print(f"Pesos (Score): {WEIGHT_MEASURE.capitalize()}")
    print("-" * 40)
    print(f"Acurácia     : {final_mean * 100:.2f}% ± {final_std * 100:.2f}%")
    print("="*40 + "\n")

    del clf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()