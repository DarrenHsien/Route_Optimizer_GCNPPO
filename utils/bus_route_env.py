import gymnasium as gym
import numpy as np
from gymnasium import spaces

class BusRouteEnv(gym.Env):
    """
    公車路線規劃的強化學習環境
    - State: Agent 的當前位置、已建路線、已建車站
    - Action: 上、下、左、右移動，或在原地建立車站
    - Reward: 根據移動成本、建站成本和最終的乘客步行距離來設計
    """
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, map_matrix, passengers, point_A, point_B, terrain_costs, 
                 max_stations, weight_route_cost=1, weight_station_cost=10, weight_walking_cost=1, 
                 station_cost=10, illegal_move_penalty=100, station_reward_scaler=1,
                 illegal_build_penalty=100, base_completion_reward=200, walking_penalty_scaler=0.2,
                 timeout_penalty=100, no_station_penalty=200,
                 stagnation_penalty=5, stagnation_threshold=3):
        super().__init__()

        self.map_matrix = map_matrix
        self.passengers = passengers
        self.point_A = tuple(point_A)
        self.point_B = tuple(point_B)
        self.terrain_costs = terrain_costs
        self.station_cost = station_cost
        self.max_stations = max_stations
        self.map_size = map_matrix.shape[0]
        self.weight_route_cost = weight_route_cost
        self.weight_station_cost = weight_station_cost
        self.weight_walking_cost = weight_walking_cost
        self.illegal_move_penalty = illegal_move_penalty
        self.station_reward_scaler = station_reward_scaler
        self.illegal_build_penalty = illegal_build_penalty
        self.base_completion_reward = base_completion_reward
        self.walking_penalty_scaler = walking_penalty_scaler
        self.timeout_penalty = timeout_penalty
        self.no_station_penalty = no_station_penalty
        self.stagnation_penalty = stagnation_penalty
        self.stagnation_threshold = stagnation_threshold

        # 用於計算停滯懲罰的內部變數
        self._stagnation_counter = 0

        # 狀態空間 (Observation Space)
        # spaces.Box : 表示一個 n 維的「盒子」，也就是每個維度都有上界和下界它非常適合表示連續數值
        # 1.將地圖資訊編碼成多個通道
        # 2.地圖資訊涵蓋資訊進行解離
        # 3.Channel 0 靜態實體 : 環境本身（地形、牆壁 : 地形圖)
        # 4.Channel 1 目標實體 : 需要被服務或達成的目標 : 乘客位置圖
        # 5.Channel 2: 自身實體 : 智能體自己 : Agent 當前位置圖
        # 6.Channel 3: 歷史實體 : 智能體過去的行為產物 : 已走過的路徑圖
        # 7.Channel 4: 創造物實體 : 智能體創造出的新物件 : 已建立的車站圖
        # 8.為每個實體設計通道
        # 8-1. 位置屬性：最常見的屬性通常可以用一個與地圖等大的二維矩陣來表示，在物件所在的位置標記為 1，-> 乘客位置, Agent 當前位置圖, 已走過的路徑圖, 已建立的車站圖
        # 8-2. 數值屬性：如果物件有血量、成本等數值，也可以用一個通道來表示，矩陣中對應位置的值就是該屬性值 -> 環境本身（地形、牆壁 : 地形圖)
        # 8-3. 分類屬性：如果物件有多種類型（如不同種類的敵人），可以為每種類型創建一個單獨的通道 -> N/A
        # 9.為每個通道分別定義 low 和 high 的邊界
        num_channels = 5
        low_bounds = np.zeros((num_channels, self.map_size, self.map_size), dtype=np.float32)
        high_bounds = np.zeros((num_channels, self.map_size, self.map_size), dtype=np.float32)
        # Channel 0: 地形圖 (值從 0 到 5)
        high_bounds[0, :, :] = 5.0 
        # Channel 1: 乘客位置圖 (二元, 0 或 1)
        high_bounds[1, :, :] = 1.0
        # Channel 2: Agent 位置圖 (二元, 0 或 1)
        high_bounds[2, :, :] = 1.0
        # Channel 3: 路徑圖 (二元, 0 或 1)
        high_bounds[3, :, :] = 1.0
        # Channel 4: 車站圖 (二元, 0 或 1)
        high_bounds[4, :, :] = 1.0
        self.observation_space = spaces.Box(low=low_bounds, high=high_bounds, dtype=np.float32)
        print(f"狀態空間 (Observation Space) Shape : {self.observation_space.shape}")

        # 動作空間 (Action Space)
        # spaces.Discrete : 表示一個固定的、從 0 開始的整數集合 {0, 1, 2, ..., n-1}
        # 1.公車實體Agent動作拆解 : 移動 | 建設
        # 2.動作園子拆解 : 0: 上, 1: 下, 2: 左, 3: 右, 4: 建立車站
        self.action_space = spaces.Discrete(5)
        print(f"動作空間 (Action Space) : {self.action_space.n}")

        self._max_episode_steps = self.map_size * self.map_size# 設定每回合最大步數

    def _get_obs(self):
        
        """根據當前狀態生成觀測值"""
        obs = np.zeros((5, self.map_size, self.map_size), dtype=np.float32)
        obs[0] = self.map_matrix.copy()
        
        # 乘客位置
        for r, c in self.passengers:
            obs[1, r, c] = 1
        
        # Agent 位置
        obs[2, self._agent_location[0], self._agent_location[1]] = 1
        
        # 路徑圖
        for r, c in self._route:
            obs[3, r, c] = 1
        
        # 車站圖
        for r, c in self._stations:
            obs[4, r, c] = 1
            
        return obs

    def reset(self, seed=None, options=None):
        
        """重置環境到初始狀態"""
        super().reset(seed=seed)

        self._agent_location = self.point_A
        self._route = [self.point_A]
        self._stations = []
        self._current_step = 0
        self._stagnation_counter = 0 # 重置停滯計數器

        observation = self._get_obs()
        info = {} # info 通常為空字典

        return observation, info

    def step(self, action):
        
        """
        負責處理智能體(Agent)的動作並回饋結果
        step 函數的獎勵(Reward)設計是引導智能體學習的關鍵一個好的獎勵函數應該：
            即時回饋：對於每一步動作，都給予對應的成本（負獎勵），例如移動和建站
            最終大獎：當智能體完成最終目標（到達終點）時，根據解決方案的品質（乘客總步行距離）給予一個巨大的獎勵這個最終獎勵是驅動智能體找到最優解的核心動力
        reward的引導策略
            1.地形移動成本 (負獎勵) : reward -= self.terrain_costs[self.map_matrix[new_loc]] * self.weight_route_cost
            2.朝向終點的獎勵 (正/負獎勵) : reward += (dist_before - dist_after) * self.direction_reward_scaler * self.weight_route_cost
            3.非法移動懲罰 (負獎勵) : reward -= self.illegal_move_penalty 
            4.建站效益獎勵 (正獎勵) : reward += ((walking_cost_before - walking_cost_after) * self.station_reward_scaler)
            5.建站固定成本 (負獎勵) : reward -= self.station_cost * self.weight_station_cost
            6.非法建站懲罰 (負獎勵) : reward -= self.illegal_build_penalty
            7.回合結束 - 到達終點但未建站 (負獎勵) : reward -= self.no_station_penalty
            8.回合結束 - 成功完成任務 (正獎勵) : reward += self.base_completion_reward - (total_walking * self.walking_penalty_scaler)
            9.回合結束 - 步數耗盡 (負獎勵) : reward -= timeout_penalty
            10.回合結束 - 步數耗盡且未到達終點 (負獎勵) : reward -= no_station_penalty
            11.停滯懲罰 (負獎勵) : reward -= self.stagnation_penalty
        """
        # 每執行一步，計數器加一
        self._current_step += 1
        
        # 記錄動作前的位置
        loc_before = self._agent_location

        # 初始化每一步的基礎獎勵為 0
        reward = 0
        
        # 為了在建站後能立即計算獎勵，我們先計算當前的成本
        passengers_arr = np.array(self.passengers)
        if self._stations:
            stations_arr = np.array(self._stations)
            dist_matrix = np.abs(passengers_arr[:, np.newaxis, 0] - stations_arr[np.newaxis, :, 0]) + \
                          np.abs(passengers_arr[:, np.newaxis, 1] - stations_arr[np.newaxis, :, 1])
            walking_cost_before = np.sum(np.min(dist_matrix, axis=1))
        else:
            # 如果沒有車站，將步行成本定義為一個巨大的、但有限的數值
            # 這裡我們估算一個最壞情況：所有乘客走到地圖最遠的角落
            walking_cost_before = len(self.passengers) * (self.map_size * 2)

        # === 處理動作 === #
        # 動作 0-3 代表移動
        if action < 4: # 移動動作
            moves = [(-1, 0), (1, 0), (0, -1), (0, 1)] # 上, 下, 左, 右
            
            d_row, d_col = moves[action]
            new_loc = (self._agent_location[0] + d_row, self._agent_location[1] + d_col)

            # 檢查移動是否合法：1. 是否在地圖範圍內 2. 是否進入禁區 (地形為 1)
            if (0 <= new_loc[0] < self.map_size and 0 <= new_loc[1] < self.map_size and
                self.map_matrix[new_loc] != 1):
                
                # 合法移動：更新 Agent 位置
                self._agent_location = new_loc
                
                # 如果是新的位置，將其加入已走過的路徑
                if new_loc not in self._route:
                    self._route.append(new_loc)
                
                # 地形移動成本 (負獎勵)
                reward -= self.terrain_costs[self.map_matrix[new_loc]] * self.weight_route_cost
                # print(f"地形移動成本 : {self.terrain_costs[self.map_matrix[new_loc]]}")

            else:
                # 不合法移動 (撞牆或進入禁區)，給予一個固定的、較大的懲罰
                reward -= self.illegal_move_penalty 
                # print(f"非法移動懲罰 : {self.illegal_move_penalty}")


        # 動作 4 代表建立車站
        elif action == 4: # 建立車站
            # 檢查建站是否合法：1. 當前位置沒有車站 2. 車站總數未達上限
            if self._agent_location not in self._stations and len(self._stations) < self.max_stations:
                
                # 合法建站：將當前位置加入車站列表
                self._stations.append(self._agent_location)

                # 計算建站後的乘客步行成本
                stations_arr = np.array(self._stations)
                dist_matrix = np.abs(passengers_arr[:, np.newaxis, 0] - stations_arr[np.newaxis, :, 0]) + \
                              np.abs(passengers_arr[:, np.newaxis, 1] - stations_arr[np.newaxis, :, 1])
                walking_cost_after = np.sum(np.min(dist_matrix, axis=1))

                # 獎勵 = 建站讓人員行走成本降低的量，乘以一個縮放係數來平衡獎勵大小
                cost_reduction = walking_cost_before - walking_cost_after
                reward += (cost_reduction * self.station_reward_scaler)
                # print(f"建站效益獎勵 : {cost_reduction * self.station_reward_scaler}")

                # 建站成本
                reward -= self.station_cost * self.weight_station_cost
                # print(f"建站固定成本 : {self.station_cost * self.weight_station_cost}")

            else:
                # 不合法建站 (重複建站或超過上限)，給予懲罰
                reward -= self.illegal_build_penalty # 同樣加大對無效建站的懲罰
                # print(f"非法建站懲罰 : {self.illegal_build_penalty}")

        # === 計算停滯懲罰 ===
        # 比較動作前後的位置，如果沒有變化，增加停滯計數器
        if self._agent_location == loc_before:
            self._stagnation_counter += 1
        else:
            # 如果 Agent 移動了，重置計數器
            self._stagnation_counter = 0

        # 如果停滯次數超過門檻，給予額外懲罰
        if self._stagnation_counter > self.stagnation_threshold:
            reward -= self.stagnation_penalty

        # === 基於潛在函數的獎勵塑形 ===
        # 這是引導 Agent 朝向終點的關鍵
        # 我們使用折扣因子 gamma=0.99 (一個常用值) 來計算，即使 PPO 的 gamma 不同也沒關係
        gamma = 0.99 
        
        # 定義潛在函數 P(s) = -distance_to_B
        potential_before = -(abs(loc_before[0] - self.point_B[0]) + abs(loc_before[1] - self.point_B[1]))
        potential_after = -(abs(self._agent_location[0] - self.point_B[0]) + abs(self._agent_location[1] - self.point_B[1]))
        
        # 計算塑形獎勵 F = gamma * P(s') - P(s)
        shaping_reward = gamma * potential_after - potential_before
        
        reward += shaping_reward

        # === 判斷回合是否結束 ===
        # 終止條件 (Terminated): Agent 到達終點 B，代表成功完成任務
        terminated = (self._agent_location == self.point_B)
        
        # 截斷條件 : Agent 執行步數超過預設上限，代表任務失敗或陷入循環
        truncated = (self._current_step >= self._max_episode_steps)

        # === 計算最終獎勵 ===
        # 只有在成功到達終點時，才計算關於乘客的最終獎勵
        if terminated:
            
            print(f"本回合有抵達終點")
            step_reward = reward # 儲存當前步的獎勵
        
            # 如果成功到達，但一個車站都沒建，給予極大的懲罰
            if not self._stations:
                reward -= self.no_station_penalty
                print(f"抵達終點但未建站，懲罰 -{self.no_station_penalty}(當前步獎勵: {step_reward:.2f}) -> 最終獎勵: {reward:.2f}")
            else:
                
                # 計算所有乘客到最近車站的總步行距離
                total_walking = 0
                stations_arr = np.array(self._stations)
                dist_matrix = np.abs(passengers_arr[:, np.newaxis, 0] - stations_arr[np.newaxis, :, 0]) + np.abs(passengers_arr[:, np.newaxis, 1] - stations_arr[np.newaxis, :, 1])
                total_walking = np.sum(np.min(dist_matrix, axis=1))
                
                # 1. 給予一個較大的基礎通關獎勵
                # 2. 直接減去與步行成本相關的懲罰，使其關係線性且平滑
                completion_reward = self.base_completion_reward - (total_walking * self.walking_penalty_scaler)
                reward += completion_reward
                print(f"成功通關！通關獎勵 {completion_reward:.2f}(當前步獎勵: {step_reward:.2f}) -> 最終獎勵: {reward:.2f}")


        # 如果因為步數耗盡而結束，給予一個懲罰
        # 確保不是剛好在最後一步到達終點的情況 (terminated 優先級更高)
        if truncated and not terminated:
            
            print(f"本回合步伐超過上限 : {self._current_step}")
            
            step_reward = reward # 儲存當前步的獎勵

            reward -= self.timeout_penalty # 懲罰智能體未能按時完成任務
            
            print(f"超時懲罰 -{self.timeout_penalty}(當前步獎勵: {step_reward:.2f}) -> 最終獎勵: {reward:.2f}")

        observation = self._get_obs()
        
        # 將原始獎勵值存入 info 字典，以便在 VecNormalize 環境中也能觀察到真實獎勵
        info = {"original_reward": reward}
        
        # print(f"獎勵 : {reward}")
        # # print(f"route : {self._route}")
        # print(f"stations : {self._stations}")
        return observation, reward, terminated, truncated, info



    def close(self):
        pass