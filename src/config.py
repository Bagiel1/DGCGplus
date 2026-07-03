from dataclasses import dataclass

@dataclass
class ExperimentConfig:
    """
    Armazena todos os hiperparâmetros e configurações gerais do pipeline.
    """
    L: int = 200 # Fixo -> Tamanho da lista de vizinhos para o BallTree
    k_graph: int = 200 # Número de vizinhos a serem considerados na construção do gráfico
    top_k: int = 40 # Fixo -> Top-K vizinhos para funções de correlação

    learning_rate: float = 0.001 
    epochs: int = 200

    N_folds: int = 10
    N_repetitions: int = 5 # Numero de vezes que cada fold é rodado