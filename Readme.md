# [路線優化 GCN PPO 演算法 (Route Optimizer GCN + PPO)]

## !!!!!!!!!
模型訓練尚未收斂!!!同志仍在努力!!!


本專案使用演算法 (RL Algorithm) 來解決路徑規劃問題，例如旅行推銷員問題 (Traveling Salesperson Problem, TSP)。

## 簡介

旅行推銷員問題 (TSP) 是一個經典的組合優化問題，目標是找到一條經過所有給定城市一次且僅一次後，回到起點的最短路徑。本專案透過模擬生物演化的遺傳演算法，來尋找這個問題的近似最佳解。

## 功能特色

- 使用 Python 實現遺傳演算法。
- 可自訂城市數量與座標。
- 視覺化呈現初始路徑與優化後的最佳路徑。
- 可調整演算法的各項參數 (如：各項懲罰)。

## 環境建置與安裝


```bash
git clone https://github.com/DarrenHsien/Route_Optimizer_GCNPPO.git
cd route_optimizer_gcnppo
```


## 如何使用

直接執行主程式 `main.py` 即可開始進行路線優化。

```bash
python main.py
```
