import os
import numpy as np
import pandas as pd
from pgmpy.readwrite import BIFReader

def generate_linear_gaussian_data_from_bif(bif_filename, output_csv, n_samples=5000, measurement_noise_std=0.0):
    """
    根据给定的 BIF 文件，生成带有可选观测噪声的线性高斯仿真数据并保存到本地。
    
    参数:
        bif_filename (str): 本地 .bif 文件的路径
        output_csv (str): 输出的 csv 文件路径
        n_samples (int): 生成的样本数量，默认为 5000
        measurement_noise_std (float): 额外观测噪声的标准差。0.0表示不加额外噪声。
    """
    print(f"1. 正在读取本地网络结构文件: {bif_filename} ...")
    
    if not os.path.exists(bif_filename):
        raise FileNotFoundError(f"Error: 文件 '{bif_filename}' 未找到，请检查路径。")

    # 读取 BIF 文件
    reader = BIFReader(bif_filename)
    model_pgm = reader.get_model()
    
    # 提取节点并按字母顺序排序，确保列顺序固定
    node_names = sorted(list(model_pgm.nodes()))
    n_nodes = len(node_names)
    node_map = {name: i for i, name in enumerate(node_names)}
    
    print(f"   >>> 共发现 {n_nodes} 个节点, {len(model_pgm.edges())} 条边。")

    # 2. 构建邻接矩阵
    adj_matrix = np.zeros((n_nodes, n_nodes))
    for u, v in model_pgm.edges():
        i, j = node_map[u], node_map[v]
        adj_matrix[i, j] = 1  # i -> j
    
    # 3. 初始化权重矩阵 W
    print(f"2. 开始生成仿真数据 (Linear Gaussian, 样本量={n_samples}) ...")
    W = np.zeros((n_nodes, n_nodes))
    mask = adj_matrix == 1
    
    # 生成权重信号 (绝对值在 0.8 到 2.0 之间，方向随机正负)
    n_edges = mask.sum()
    weights = np.random.uniform(0.8, 2.0, size=n_edges) * np.random.choice([1, -1], size=n_edges)
    W[mask] = weights
    
    # 4. 基于线性结构方程模型(SEM)生成数据: X = XW + N => X = N @ (I - W)^-1
    # 生成标准正态分布结构噪声 N (这是因果图内在的变异)
    structural_noise = np.random.normal(0, 1, size=(n_samples, n_nodes))
    I = np.eye(n_nodes)
    
    try:
        inv_mat = np.linalg.inv(I - W)
    except np.linalg.LinAlgError:
        print("   >>> [警告] 矩阵奇异，添加微小扰动以求逆...")
        inv_mat = np.linalg.inv(I - W + 1e-4)
        
    # 计算完美的因果观测数据
    data_matrix = structural_noise @ inv_mat 
    
    # ==========================================
    # 【核心修改】添加观测噪声
    # ==========================================
    if measurement_noise_std > 0:
        print(f"   >>> [新增操作] 正在向生成的数据矩阵注入独立观测噪声 (std={measurement_noise_std}) ...")
        # 生成与数据维度完全一致的纯随机高斯噪声
        measurement_noise = np.random.normal(0, measurement_noise_std, size=data_matrix.shape)
        # 叠加到原始数据上
        data_matrix = data_matrix + measurement_noise
    # ==========================================

    # 5. 数据标准化 (Mean=0, Std=1)
    # 注意：在注入观测噪声之后再进行标准化，以保证最终输出给算法的数据方差始终一致
    print("3. 正在标准化数据 ...")
    data_matrix = (data_matrix - np.mean(data_matrix, axis=0)) / np.std(data_matrix, axis=0)

    # 6. 转换为 DataFrame 并保存为 CSV
    df_data = pd.DataFrame(data_matrix, columns=node_names)
    df_data.to_csv(output_csv, index=False)
    
    print(f"4. 数据生成完毕！已成功保存至: {output_csv}")
    print(f"   >>> 数据集维度: {df_data.shape}")
    
    return df_data

# ==========================================
# 运行示例
# ==========================================
if __name__ == "__main__":
    # 配置参数
    INPUT_BIF_FILE = "sachs.bif"                 # 替换为你的 bif 文件名
    OUTPUT_CSV_FILE = "sachs_simulated_data.csv"  # 想要保存的 csv 文件名
    NUM_SAMPLES = 5000                           # 样本数量
    
    # 【新增】您可以自由调节这个噪声值 (比如 0.1, 0.5, 1.0)
    # 当设为 0.0 时，等同于无额外噪声的理想情况
    MEASUREMENT_NOISE_STD = 0.0                  
    
    # 执行生成
    df = generate_linear_gaussian_data_from_bif(
        bif_filename=INPUT_BIF_FILE, 
        output_csv=OUTPUT_CSV_FILE, 
        n_samples=NUM_SAMPLES,
        measurement_noise_std=MEASUREMENT_NOISE_STD
    )
    
    # 打印前5行看看效果
    print("\n生成的样例数据前5行:")
    print(df.head())