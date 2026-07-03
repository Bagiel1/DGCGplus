import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SGConv, AGNNConv, APPNP, ARMAConv
from torch_geometric.utils import to_undirected, coalesce
from torch.nn import Linear

class ARMA(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(ARMA, self).__init__()
        self.conv1 = ARMAConv(num_features, 64, num_stacks=3,
                              num_layers=2, shared_weights=True, dropout=0.25)
        self.conv2 = ARMAConv(64, num_classes, num_stacks=3,
                              num_layers=2, shared_weights=True, dropout=0.25,
                              act=lambda x: x)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        edge_weight = getattr(data, 'edge_weight', None)
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)

class SGC(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(SGC, self).__init__()
        self.conv1 = SGConv(num_features, num_classes, K=2, cached=True)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        edge_weight = getattr(data, 'edge_weight', None)
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)
  
class APPNPNet(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(APPNPNet, self).__init__()
        hidden = 64
        K = 10
        alpha = 0.1
        self.lin1 = Linear(num_features, hidden)
        self.lin2 = Linear(hidden, num_classes)
        self.prop1 = APPNP(K, alpha)

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()

    def forward(self, data):
        dropout = 0.5
        x, edge_index = data.x, data.edge_index
        edge_weight = getattr(data, 'edge_weight', None)
        x = F.dropout(x, p=dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=dropout, training=self.training)
        x = self.lin2(x)
        x = self.prop1(x, edge_index, edge_weight=edge_weight)
        return F.log_softmax(x, dim=1)


class GCNClassifier:
    def __init__(self, gcn_type, rks, pN, config_obj):
        self.pK = config_obj.k_graph
        self.pN = pN
        self.rks = rks
        self.pLR = config_obj.learning_rate
        self.pNNeurons = 32
        self.pNEpochs = config_obj.epochs
        self.gcn_type = gcn_type
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            print("INFO [GCNClassifier]: Rodando na GPU.")
        else:
            print("AVISO [GCNClassifier]: GPU não encontrada, rodando na CPU.")
    
    def prepare(self, test_index, train_index, features, labels, graph_type, matrix, limiar, ponder):
        """
        Prepara as máscaras, labels e chama o construtor do grafo.
        Argumentos legados (dataset, cnn, efec) foram removidos por serem redundantes.
        """
        self.train_mask = [False] * self.pN
        self.val_mask = [False] * self.pN
        self.test_mask = [False] * self.pN

        for index in train_index:
            self.train_mask[index] = True
        for index in test_index:
            self.test_mask[index] = True

        self.train_mask = torch.tensor(self.train_mask)
        self.test_mask = torch.tensor(self.test_mask)

        y = labels
        self.numbersOfClasses = max(y) + 1
        self.y = torch.tensor(y)

        self.x = torch.tensor(features)
        self.pNFeatures = len(features[0])

        self.create_graph(graph_type, matrix, limiar, ponder)   

    def dgcg(self, kgraph, limiar, matrix, ponder):
        """Constrói o Grafo Guiado por Densidade (Density-Guided Correlation Graph)."""
        edge_index = []
        edge_weight = []

        for img1 in range(len(self.rks)):
            for pos in range(kgraph):         
                img2 = self.rks[img1][pos]

                if img1 == img2: continue

                if matrix[img1][img2] > limiar:
                    score_real = ponder[img1][img2]
                    edge_weight.append(score_real)
                    edge_index.append([img1, img2])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weight, dtype=torch.float)
        self.edge_index, self.edge_weight = coalesce(edge_index, edge_weight)

    def rec(self, top_k, ponder):
        """Constrói o Grafo K-NN Recíproco."""
        weight_list = []
        edge_index = []

        # Otimização: usar set() melhora consideravelmente o tempo de busca da vizinhança recíproca
        refList = [set() for _ in range(self.pN)]
        for img1 in range(len(self.rks)):
            for pos in range(top_k):
                img2 = self.rks[img1][pos]
                refList[img2].add(img1)
                
        for img1 in range(len(self.rks)):
            for pos in range(self.pK):
                img2 = self.rks[img1][pos]
                if img2 in refList[img1]:
                    score = ponder[img1][img2]
                    weight_list.append(score)
                    edge_index.append([img1, img2])

        edge_weight = torch.tensor(weight_list, dtype=torch.float)            
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        self.edge_index, self.edge_weight = coalesce(edge_index, edge_weight)

    def knn(self, top_k, ponder):
        """Constrói o Grafo K-NN Padrão."""
        edge_index = []
        weight_list = []
        
        for img1 in range(len(self.rks)):
            for pos in range(top_k):
                img2 = self.rks[img1][pos]
                score = ponder[img1][img2]
                weight_list.append(score)
                edge_index.append([img1, img2])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(weight_list, dtype=torch.float)
        self.edge_index, self.edge_weight = coalesce(edge_index, edge_weight)
        
    def create_graph(self, graph_type, matrix, limiar, ponder):
        """Roteador para a função de construção de grafo adequada."""
        if graph_type == 'knn':
            self.knn(self.pK, ponder)
        elif graph_type == 'rec':
            self.rec(self.pK, ponder)
        elif graph_type == 'dgcg':
            self.dgcg(self.pK, limiar, matrix, ponder)
        else:
            raise ValueError(f"Tipo de grafo '{graph_type}' não suportado.")

    def train_and_predict(self):
        """Executa o treinamento do modelo GCN (SGC) e retorna as previsões."""
        weights = getattr(self, 'edge_weight', None)

        data = Data(x=self.x.float(), edge_index=self.edge_index, edge_weight=weights, y=self.y, 
                    test_mask=self.test_mask, train_mask=self.train_mask, val_mask=self.val_mask)
        
        # Aqui o SGC é instanciado. Para usar o ARMA ou APPNP, basta trocar a classe aqui.
        model = SGC(self.pNFeatures, self.numbersOfClasses)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.pLR, weight_decay=5e-4)
        
        data = data.to(self.device)  
        model.to(self.device)

        model.train()
        for epoch in range(self.pNEpochs):
            optimizer.zero_grad()
            out = model(data)
            loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            
        model.eval()
        with torch.no_grad():
            out_final = model(data)
            _, pred_all = model(data).max(dim=1)
            pred = torch.masked_select(pred_all, data.test_mask).cpu()
            embeddings = out_final.cpu()
            pred_all = pred_all.cpu()

        del data
        del model
        
        return embeddings, pred.tolist(), pred_all.tolist()