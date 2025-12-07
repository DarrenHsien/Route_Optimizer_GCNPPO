import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from utils.map_generate import generate_map_matrix
from utils.bus_route_env import BusRouteEnv
from utils.gcn_policy import GCNFeatureExtractor
from utils.plot import visualize_final_route, visualize_map
from utils.chineese_setting import set_plot_chineese
# 支援中文顯示
set_plot_chineese()

def main():
    
    #=== 參數設定 ===
    map_size = 10                   # 地圖大小
    num_passengers = 10             # 乘客人數 
    terrain_difficulty = 'easy'     # 地形難度
    seed = 42 
    terrain_costs = {               
        0: 1.0,
        1: float('inf'),
        2: 1.3,
        3: 1.5,
        4: 2.0,
        5: 2.5
    }
    max_stations = 10               # 最大車站數
    # --- 權重設定 ---
    weight_route_cost = 1           # 公車地形油耗成本加權係數
    weight_station_cost = 10        # 建站成本加權係數
    weight_walking_cost = 1         # 行人移動成本加權係數

    # --- 獎勵與懲罰設定 ---
    station_cost = 1                # 建站成本
    illegal_move_penalty = 30       # 非法移動懲罰
    illegal_build_penalty = 30      # 非法建站懲罰
    no_station_penalty = 300        # 未建站懲罰
    timeout_penalty = 100           # 超時懲罰
    stagnation_penalty = 5          # 停滯懲罰
    stagnation_threshold = 3        # 停滯門檻(停多少次才懲罰)
    station_reward_scaler = 1.5     # 建站效益獎勵加權係數
    walking_penalty_scaler = 1.5    # 步數耗盡且未到達終點
    base_completion_reward = 200    # 停滯懲罰

    # PPO 超參數，用於調整探索行為
    gamma = 0.95                    # 折扣因子，降低以關注短期獎勵 (預設 0.99)
    ent_coef = 0.01                 # 熵係數，增加以鼓勵探索 (預設 0.0)
    
    training_timesteps = 60000      # 訓練步數
    


    #=== 建立環境 ===
    map_matrix, passengers, point_A, point_B = generate_map_matrix(
        map_size=map_size,
        num_passengers=num_passengers,
        terrain_difficulty=terrain_difficulty,
        seed=42
    )

    # visualize_map(map_matrix, passengers, point_A, point_B)

    # 為了使用 VecNormalize，我們需要先將環境包裝成 VecEnv
    def make_env():
        return BusRouteEnv(
            map_matrix=map_matrix,
            passengers=passengers,
            point_A=point_A,
            point_B=point_B,
            terrain_costs=terrain_costs,
            max_stations=max_stations,
            station_cost=station_cost,
            weight_route_cost=weight_route_cost,
            weight_station_cost=weight_station_cost,
            weight_walking_cost=weight_walking_cost,
            illegal_move_penalty=illegal_move_penalty,
            illegal_build_penalty=illegal_build_penalty, 
            timeout_penalty=timeout_penalty,
            station_reward_scaler = station_reward_scaler,
            no_station_penalty=no_station_penalty,
            walking_penalty_scaler=walking_penalty_scaler,
            base_completion_reward=base_completion_reward,
            stagnation_penalty=stagnation_penalty,
            stagnation_threshold=stagnation_threshold
        )

    # 在包裝前，先對原始環境進行檢查
    check_env(make_env())
    print("原始環境 API 檢查通過！")

    # 使用 DummyVecEnv 和 VecNormalize 包裝環境
    vec_env = DummyVecEnv([make_env])
    env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0)
    
    print("環境建立成功！")
    
    #=== 設定模型 ===
    # 定義自訂策略，將 GCN 特徵提取器與 PPO 結合
    policy_kwargs = dict(
        # 替代PPO原使用CNN網路層，使用圖卷積網路 (GCN) 處理「關係數據」，將整個地圖視為一個Graph，其中每個格子是一個節點Node，並通過學習節點之間的資訊傳遞來捕捉全局的空間結構。
        features_extractor_class=GCNFeatureExtractor,
        # 256 維的向量可以被看作是 GCN 對當前整個地圖狀態的一個高度濃縮的「摘要」或「理解」
        features_extractor_kwargs=dict(features_dim=256), # GCN輸出的特徵維度
    )

    # 檢查是否有可用的 GPU，否則明確指定使用 CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"將使用設備: {device}")

    # 建立 PPO 模型
    model = PPO(
        "CnnPolicy", 
        env, 
        policy_kwargs=policy_kwargs, 
        device=device, 
        verbose=1, 
        tensorboard_log="./ppo_gcn_tensorboard/",
        gamma=gamma,
        ent_coef=ent_coef)
    print("PPO 模型建立成功！")

    #=== 訓練模型 ===
    # 針對 CPU 測試，大幅減少訓練步數，以便快速看到結果
    print(f"開始訓練，總步數: {training_timesteps}...")
    model.learn(total_timesteps=training_timesteps, progress_bar=True)
    model.save("ppo_gcn_bus_route")
    # 儲存 VecNormalize 的統計數據
    env.save("vec_normalize.pkl")
    print("訓練完成並儲存模型！")

    # === 評估與視覺化 ---
    print("開始評估訓練好的模型...")
    # 對於 VecEnv，reset() 只返回觀測值
    obs = env.reset()
    done = False
    # 當使用 VecEnv 時，info 是一個包含字典的列表
    infos = [{} for _ in range(env.num_envs)] 
    total_reward = 0
    
    # 迴圈直到回合真正結束 (透過 info['TimeLimit.truncated'] 判斷)
    while "TimeLimit.truncated" not in infos[0] and not done:
        # 使用訓練好的模型來預測下一步的最佳動作
        # 注意：對於 VecNormalize 環境，obs 需要保持其批次維度
        action, _states = model.predict(obs, deterministic=True) 
        # VecEnv 的 step 返回 (obs, rewards, dones, infos)
        obs, reward, done, infos = env.step(action)
        # reward 和 done 都是 numpy 陣列，我們需要取出第一個元素
        total_reward += reward[0]
        # 如果 done 為 True，但不是因為超時，我們需要手動退出迴圈
        # 這是為了處理剛好在最後一步到達終點的情況
        if done and not infos[0].get('TimeLimit.truncated', False):
            break
    
    print(f"評估完成！總獎勵: {total_reward:.2f}")

    # 從環境中獲取最終的路線和車站資訊
    # 當使用 VecNormalize 時，需要透過 .envs[0] 來訪問原始環境的屬性
    final_route = env.envs[0]._route
    final_stations = env.envs[0]._stations
    print(f"最終路線: {final_route}")
    print(f"最終車站: {final_stations}")

    # 建立一個臨時的優化器物件來呼叫成本計算函式
    from utils.optimizer_ga_ver4 import BusRouteOptimizer_GA_V4
    temp_optimizer = BusRouteOptimizer_GA_V4(
        map_matrix, 
        passengers, 
        point_A, 
        point_B, 
        terrain_costs,
        max_stations=max_stations,
        weight_route_cost=weight_route_cost,
        weight_station_cost=weight_station_cost,
        weight_walking_cost=weight_walking_cost)
    final_cost = temp_optimizer.calculate_total_cost(final_route, final_stations)

    print(f"最終路線成本: {final_cost:.2f}")

    # 視覺化最終結果
    visualize_final_route(map_matrix, passengers, point_A, point_B, final_route, final_stations, final_cost)

if __name__ == '__main__':
    main()