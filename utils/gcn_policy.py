import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch_geometric
from torch_geometric.nn import GCNConv, global_mean_pool

class GCNFeatureExtractor(BaseFeaturesExtractor):
    
    """
    使用圖卷積網路 (GCN) 作為特徵提取器
    它將 5xN*N 的地圖觀測值 (被視為一個圖) 轉換為一個代表全局狀態的特徵向量
    """
    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        """
        初始化 GCN 特徵提取器

        Args:
            observation_space (spaces.Box): 環境的觀測空間，形狀為 (C, H, W)
            features_dim (int): 最終輸出的特徵向量維度
        """
        # 呼叫父類別的建構函式__init__ 方法，註冊observation_space, features_dim屬性
        super().__init__(observation_space, features_dim)
        
        # 從觀測空間的形狀中獲取通道數和地圖尺寸
        num_channels, map_size, _ = observation_space.shape
        self.map_size = map_size
        num_nodes = map_size * map_size # 圖中的節點總數 = 地圖格子總數

        # --- 優化建議：建立基於網格鄰居的稀疏鄰接矩陣 ---
        # 相比全連接圖，這更高效且符合網格世界的空間結構
        # 全連接圖的邊數量是 N*N，而網格圖的邊數量約為 4*N，計算複雜度大幅降低
        edge_index = self._create_grid_adj(map_size, num_nodes)
        
        # `register_buffer` 將 `edge_index` 註冊為模型的一部分
        # 呼叫 model.to('cuda') 想將模型移到 GPU 上訓練時，self.edge_index 這個張量才會自動跟著移動，以應對FORWARD會使用到
        self.register_buffer('edge_index', edge_index)

        # 定義 GCN 層
        # GCNConv 執行圖卷積，實現節點間的資訊傳遞 (Message Passing)
        # 第一層: 將每個節點的初始特徵 (C個通道) 轉換為 64 維
        self.conv1 = GCNConv(num_channels, 64)
        # 第二層: 將 64 維特徵轉換為 128 維
        self.conv2 = GCNConv(64, 128)
        # 第三層: 將 128 維特徵轉換為最終指定的 features_dim 維度
        self.conv3 = GCNConv(128, features_dim)
        self.relu = nn.ReLU() # 激活函數，增加非線性

    def _create_grid_adj(self, map_size: int, num_nodes: int) -> torch.Tensor:
        """
        為網格圖創建鄰接表 (edge_index)
        只連接每個節點與其上、下、左、右的鄰居

        Returns:
            torch.Tensor: 形狀為 (2, E) 的 edge_index
        """
        edges = []
        for i in range(num_nodes):
            row, col = i // map_size, i % map_size
            # 連接右邊的鄰居，右邊鄰居連接回i點
            if col < map_size - 1:
                neighbor_idx = i + 1
                edges.append([i, neighbor_idx])
                edges.append([neighbor_idx, i]) # 因為是無向圖，所以要加反向邊
            # 連接下方的鄰居，下方鄰居連接回i點
            if row < map_size - 1:
                neighbor_idx = i + map_size
                edges.append([i, neighbor_idx])
                edges.append([neighbor_idx, i]) # 無向圖
        
        # edges 由(E,2)轉置為(2,E)
        # 第一行 包含所有邊的 源節點 (source nodes) 索引
        # 第二行 包含所有邊的 目標節點 (target nodes) 索引
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        定義模型的前向傳播過程

        Args:
            observations (torch.Tensor): 來自環境的觀測值，形狀為 (B, C, H, W)
                                         B=批次大小, C=通道數, H=高度, W=寬度
            B是說明著一次導入多少次的情境狀態, 每一個情境都會攜帶5個我們在BUS_ENV建立的CHANNEL特徵張量
        Returns:
            torch.Tensor: 提取出的特徵向量，形狀為 (B, features_dim)
        """
        batch_size = observations.shape[0]
        num_channels = observations.shape[1]
        num_nodes = self.map_size * self.map_size
        
        # --- 數據格式轉換 ---
        # GCN 需要的節點特徵格式是 (總節點數, 特徵維度)
        # 我們的輸入是批次的圖片格式 (B, C, H, W)
        
        # 1. (B, C, H, W) -> (B, C, N=HXW)，將 H, W 維度展平為 N (num_nodes)
        # 2. .permute(0, 2, 1) -> (B, N, C)，交換維度以符合節點特徵的直觀表示
        node_features = observations.view(batch_size, num_channels, -1).permute(0, 2, 1)
        
        # 3. .reshape(-1, num_channels) -> (B * N, C)
        # 將批次中的所有圖展平為一個大圖 (a giant batch of disconnected graphs)
        # 這是 PyTorch Geometric 處理批次數據的標準做法，也是調整為可以載入模型符合的維度
        node_features = node_features.reshape(-1, num_channels)

        # 為了在最後能將這個大圖的結果還原回 B 個獨立的圖，需要一個 batch 索引
        # `batch_indices` 的形狀是 (B * N)，內容像 [0,0,...,0, 1,1,...,1, ...]
        # 它告訴 `global_mean_pool` 哪個節點屬於哪個圖
        batch_indices = torch.arange(batch_size, device=observations.device).repeat_interleave(num_nodes)

        # --- 執行圖卷積 ---
        # 每一層 GCN 都在 `edge_index` 定義的鄰居之間傳遞和匯總資訊
        x = self.relu(self.conv1(node_features, self.edge_index))
        x = self.relu(self.conv2(x, self.edge_index))
        x = self.relu(self.conv3(x, self.edge_index)) # 此時 x 的形狀是 (B * N, features_dim)

        # --- 全局池化 (Graph Pooling) ---
        # `global_mean_pool` 會根據 `batch_indices` 將屬於同一個圖的所有節點的特徵向量取平均
        # 這一步將每個圖的所有節點資訊匯總成一個單一的、固定長度的向量，稱為「圖嵌入 (Graph Embedding)」
        # 輸入: (B * N, features_dim), 輸出: (B, features_dim)
        graph_embedding = global_mean_pool(x, batch_indices)
        
        return graph_embedding