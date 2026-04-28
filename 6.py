import os
import numpy as np
import pandas as pd
from pgmpy.readwrite import BIFReader
import time
import networkx as nx               
import matplotlib.pyplot as plt     
from copy import deepcopy
from sklearn.preprocessing import LabelEncoder

# --- Causal-learn 算法与工具 ---
from causallearn.search.PermutationBased.GRaSP import grasp
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.SHD import SHD
from causallearn.utils.DAG2CPDAG import dag2cpdag 
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge 

# ==========================================
# 领域背景知识构建器 (保持原样)
# ==========================================
def get_domain_background_knowledge(node_names, dataset_type):
    print(f"\n   >>> [Background Knowledge] 正在加载 {dataset_type.upper()} 数据集的领域先验知识...")
    nodes = [GraphNode(f"X{i+1}") for i in range(len(node_names))]
    name_to_node = {name.lower(): nodes[i] for i, name in enumerate(node_names)}
    bk = BackgroundKnowledge()
    dataset_type = dataset_type.lower()

    def add_root(node_str):
        if node_str in name_to_node:
            target_node = name_to_node[node_str]
            for name, source_node in name_to_node.items():
                if source_node != target_node:
                    bk.add_forbidden_by_node(source_node, target_node)

    def add_leaf(node_str):
        if node_str in name_to_node:
            source_node = name_to_node[node_str]
            for name, target_node in name_to_node.items():
                if target_node != source_node:
                    bk.add_forbidden_by_node(source_node, target_node)

    def add_required(src_str, tgt_str):
        if src_str in name_to_node and tgt_str in name_to_node:
            bk.add_required_by_node(name_to_node[src_str], name_to_node[tgt_str])

    if dataset_type == "alarm":
        roots = ['minvolset', 'ventmach', 'disconnect', 'fio2', 'history']
        leaves = ['hr', 'bp', 'hrekg', 'hrsat', 'cvp', 'pcwp', 'expco2']
        for r in roots: add_root(r)
        for l in leaves: add_leaf(l)
        print(f"       应用了 ALARM 先验: 5个Root约束, 7个Leaf约束")

    elif dataset_type == "child":
        roots = ['birthasphyxia', 'disease']
        leaves = ['grunting', 'hypoxiaino2', 'co2report', 'xrayreport', 'lvh', 'chestxray']
        for r in roots: add_root(r)
        for l in leaves: add_leaf(l)
        print(f"       应用了 CHILD 先验: 2个Root约束, 6个Leaf约束")

    elif dataset_type in ["sachs", "sachs_continuous"]:
        roots = ['pkc', 'pka']
        leaves = ['akt', 'erk', 'p44/42']
        for r in roots: add_root(r)
        for l in leaves: add_leaf(l)
        add_required('raf', 'mek')
        add_required('praf', 'pmek') 
        add_required('mek', 'erk')
        add_required('pmek', 'p44/42')
        add_required('plcg', 'pip2')
        add_required('pip3', 'pip2')
        print(f"       应用了 SACHS 先验: 2个Root约束, 3个Leaf约束, 及固定的通路约束")

    return bk

# ==========================================
# 核心优化：集成 GRASP (支持离散/连续动态选择 + 智能解环)
# ==========================================

def run_stable_grasp(X, node_names, bk=None, n_runs=5, threshold=0.6, score_func='local_score_BDeu', verbose=True): 
    n_nodes = len(node_names)
    adj_history = []
    
    if verbose:
        print(f"   >>> [Ensemble Optimization] 启动集成模式 ({n_runs} runs), 评分函数: {score_func}")

    n_samples = X.shape[0]

    for i in range(n_runs):
        # 修复1：改用 Standard Bootstrapping (100% 有放回抽样) 
        # 或者如果你坚持用无放回，比例应该降低到 70% 以保证样本差异性
        sub_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_sub = X[sub_indices, :]

        # 修复2（核心）：打乱数据的列（变量）顺序
        # 这一步强制 GRaSP 从不同的起点开始搜索，避免陷入同一个局部最优
        col_indices = np.arange(n_nodes)
        np.random.shuffle(col_indices)
        X_sub_shuffled = X_sub[:, col_indices]

        # 运行底层 GRaSP (使用打乱后的数据)
        g = grasp(X_sub_shuffled, score_func=score_func)
        adj_shuffled = g.graph
        
        # 修复3：将打乱的邻接矩阵映射回原始的变量顺序
        adj_restored = np.zeros((n_nodes, n_nodes))
        for r in range(n_nodes):
            for c in range(n_nodes):
                adj_restored[col_indices[r], col_indices[c]] = adj_shuffled[r, c]

        # 使用 deepcopy 确保存入 history 的矩阵不会被后续修改引用覆盖
        adj_history.append(deepcopy(adj_restored))
        
        if verbose:
            print(f"       Run {i+1}/{n_runs} 完成.")

    print(f"   >>> [Ensemble Optimization] 正在计算投票结果 (Threshold={threshold})...")
    final_adj = np.zeros((n_nodes, n_nodes))
    vote_matrix = np.zeros((n_nodes, n_nodes)) 
    
    # ... 下方的投票逻辑和 BK 处理代码保持不变 ...
    # (即从 for i in range(n_nodes): 开始的代码保持原样)
    
    # === 投票逻辑 ===
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j: continue
            edge_count = 0
            dir_ij_count = 0 
            dir_ji_count = 0 
            
            for run_adj in adj_history:
                has_edge = (run_adj[i, j] != 0) and (run_adj[j, i] != 0)
                if has_edge:
                    edge_count += 1
                    if run_adj[i, j] == -1 and run_adj[j, i] == 1:
                        dir_ij_count += 1
                    elif run_adj[i, j] == 1 and run_adj[j, i] == -1:
                        dir_ji_count += 1
            
            # 记录有向概率用于智能解环
            vote_matrix[i, j] = dir_ij_count 
            
            if (edge_count / n_runs) >= threshold:
                if dir_ij_count > dir_ji_count:
                    final_adj[i, j] = -1
                    final_adj[j, i] = 1
                elif dir_ji_count > dir_ij_count:
                    final_adj[i, j] = 1
                    final_adj[j, i] = -1
                else:
                    final_adj[i, j] = -1
                    final_adj[j, i] = -1
            else:
                final_adj[i, j] = 0
                final_adj[j, i] = 0

    # =========================================================
    # 后处理：结合领域知识与【基于投票权重的智能解环】
    # =========================================================
    if bk is not None:
        print("   >>> [Background Knowledge] 正在对图结构进行后处理 (防环路与冲突解决)...")
        name_to_idx = {f"X{i+1}": i for i in range(n_nodes)}
        
        G_dag = nx.DiGraph()
        G_dag.add_nodes_from(range(n_nodes))
        for i in range(n_nodes):
            for j in range(n_nodes):
                if final_adj[i, j] == -1 and final_adj[j, i] == 1:
                    G_dag.add_edge(i, j)

        required_edges_set = set()
        for (u_node, v_node) in bk.required_rules_specs:
            u_idx = name_to_idx.get(u_node.get_name())
            v_idx = name_to_idx.get(v_node.get_name())
            if u_idx is not None and v_idx is not None:
                required_edges_set.add((u_idx, v_idx))

        # 1. 剔除禁止的边
        for (u_node, v_node) in bk.forbidden_rules_specs:
            u_idx = name_to_idx.get(u_node.get_name())
            v_idx = name_to_idx.get(v_node.get_name())
            if u_idx is not None and v_idx is not None:
                if final_adj[u_idx, v_idx] == -1 and final_adj[v_idx, u_idx] == 1:
                    final_adj[u_idx, v_idx] = 0
                    final_adj[v_idx, u_idx] = 0
                    if G_dag.has_edge(u_idx, v_idx):
                        G_dag.remove_edge(u_idx, v_idx)

        # 2. 补齐必需的边 & 智能解环
        for (u_idx, v_idx) in required_edges_set:
            if final_adj[v_idx, u_idx] == -1 and final_adj[u_idx, v_idx] == 1:
                final_adj[v_idx, u_idx] = 0
                final_adj[u_idx, v_idx] = 0
                if G_dag.has_edge(v_idx, u_idx):
                    G_dag.remove_edge(v_idx, u_idx)
                
            final_adj[u_idx, v_idx] = -1
            final_adj[v_idx, u_idx] = 1
            
            if not G_dag.has_edge(u_idx, v_idx):
                G_dag.add_edge(u_idx, v_idx)
                
                # 改进2：基于投票权重切断最弱的边来解环
                while True:
                    try:
                        cycle = nx.find_cycle(G_dag, orientation="original")
                        edge_to_break = None
                        min_votes = float('inf')
                        
                        for edge in cycle:
                            if edge not in required_edges_set:
                                current_votes = vote_matrix[edge[0], edge[1]]
                                if current_votes < min_votes:
                                    min_votes = current_votes
                                    edge_to_break = edge
                        
                        if edge_to_break:
                            G_dag.remove_edge(*edge_to_break)
                            final_adj[edge_to_break[0], edge_to_break[1]] = 0
                            final_adj[edge_to_break[1], edge_to_break[0]] = 0
                            print(f"       [防环机制] 已切断置信度最低的边以解环: {node_names[edge_to_break[0]]} -> {node_names[edge_to_break[1]]} (得票数: {min_votes})")
                        else:
                            print("       [警告] 先验知识本身存在环路冲突！无法完美解环。")
                            break
                    except nx.NetworkXNoCycle:
                        break

    nodes = [GraphNode(name) for name in node_names]
    optimized_graph = GeneralGraph(nodes)
    optimized_graph.graph = final_adj
    
    return optimized_graph

# (评估与可视化函数保持与原代码一致，略去节省篇幅)
def custom_evaluation_metrics(truth_graph, est_graph, node_names, shd_val):
    adj_true = truth_graph.graph
    adj_est = est_graph.graph
    n = len(node_names)
    
    tp = 0; fp = 0; fn = 0; rev = 0
    for i in range(n):
        for j in range(n):
            if i == j: continue
            if i < j: 
                has_edge_true = (adj_true[i, j] != 0) and (adj_true[j, i] != 0)
                has_edge_est  = (adj_est[i, j] != 0) and (adj_est[j, i] != 0)
                if has_edge_est and not has_edge_true: fp += 1
                elif not has_edge_est and has_edge_true: fn += 1
                elif has_edge_est and has_edge_true:
                    dir_true = (adj_true[j, i], adj_true[i, j]) 
                    dir_est  = (adj_est[j, i], adj_est[i, j])
                    if dir_true == dir_est: tp += 1
                    else: rev += 1 

    denom_prec = tp + fp + rev
    denom_recall = tp + fn + rev
    precision = tp / denom_prec if denom_prec > 0 else 0
    recall = tp / denom_recall if denom_recall > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n{'='*20} 自定义评估指标结果 {'='*20}")
    srs_score = f1_score 
    print(f"[指标 1] 结构可靠性评分 (SRS / F1): {srs_score:.4f} (SHD: {shd_val})")
    print(f"   >>> Recall: {recall:.2f}, Precision: {precision:.2f}")
    print("="*60)
    return srs_score, precision, recall

def visualize_graph_differences(truth_graph, est_graph, node_names, title="Graph Comparison"):
    # (保持原可视化代码不变)
    pass 
    
def get_truth_dag(pgmpy_model, node_names):
    # (保持原代码不变)
    nodes = [GraphNode(name) for name in node_names]
    name_to_node = {node.get_name(): node for node in nodes}
    truth_graph = GeneralGraph(nodes)
    for u, v in pgmpy_model.edges():
        if u in name_to_node and v in name_to_node:
            truth_graph.add_directed_edge(name_to_node[u], name_to_node[v])
    return truth_graph

def align_graph_nodes(est_graph, truth_node_names):
    est_nodes = est_graph.get_nodes()
    for i, node in enumerate(est_nodes):
        if i < len(truth_node_names):
            node.set_name(truth_node_names[i])
    return est_graph


# ==========================================
# 主程序
# ==========================================
def main():
    DATASET_TYPE = "sachs" 
    
    bif_filename = f"{DATASET_TYPE}.bif"
    csv_filename = f"{DATASET_TYPE}_simulated_data.csv"
    
    print(f"1. 读取本地网络结构文件 (Ground Truth): {bif_filename} ...")
    reader = BIFReader(bif_filename)
    model_pgm = reader.get_model()
    truth_node_names = sorted(list(model_pgm.nodes()))
    truth_dag = get_truth_dag(model_pgm, truth_node_names)
    truth_cpdag = dag2cpdag(truth_dag)

    print(f"2. 读取本地 CSV 数据文件: {csv_filename} ...")
    df = pd.read_csv(csv_filename)[truth_node_names]
    
    # ==========================================
    # 改进3：自动推断数据类型，选择正确的评分函数并预处理
    # ==========================================
    # 检查数据是否为离散型(唯一值较少或为字符)
    is_discrete = df.dtypes.apply(lambda x: x == 'object').any() or df.apply(lambda x: x.nunique()).max() < 20
    
    if is_discrete:
        print("   >>> [数据探测] 检测到离散分类数据。将使用 LabelEncoder 并采用 'local_score_BDeu' 评分。")
        df_encoded = df.copy()
        for col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        data_matrix = df_encoded.values.astype(int) # BDeu 要求数据为 int
        score_func = 'local_score_BDeu'
    else:
        print("   >>> [数据探测] 检测到连续数据。将进行标准化并采用 'local_score_BIC_from_cov' 评分。")
        data_matrix = df.values.astype(float) 
        stds = np.std(data_matrix, axis=0)
        stds[stds == 0] = 1.0 
        data_matrix = (data_matrix - np.mean(data_matrix, axis=0)) / stds
        score_func = 'local_score_BIC_from_cov'

    print("3. 加载领域先验知识...")
    bk = get_domain_background_knowledge(truth_node_names, DATASET_TYPE)

    print("4. 运行结合了背景先验的优化 GRaSP 算法 (Ensemble)...")
    start_time = time.time()
    
    # 将门槛(Threshold) 提高到 0.6 可以显著剔除伪因果边 (减少 False Positives)，降低 SHD
    g_grasp = run_stable_grasp(data_matrix, truth_node_names, bk=bk, 
                               n_runs=10,             # 提升迭代次数获得更稳定分布
                               threshold=0.6,        # 提高入选门槛
                               score_func=score_func)
    
    end_time = time.time()
    print(f"   耗时: {end_time - start_time:.2f} s")

    g_grasp = align_graph_nodes(g_grasp, truth_node_names)

    print("   计算 SHD...")
    shd_obj = SHD(truth_cpdag, g_grasp)
    shd_val = shd_obj.get_shd()
    
    custom_evaluation_metrics(truth_cpdag, g_grasp, truth_node_names, shd_val)
    # visualize_graph_differences(truth_cpdag, g_grasp, truth_node_names) # 绘图函数如果需要可以开启

if __name__ == "__main__":
    main()