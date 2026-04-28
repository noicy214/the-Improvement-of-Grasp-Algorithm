import os
import numpy as np
import pandas as pd
from pgmpy.readwrite import BIFReader
import time
import networkx as nx               
import matplotlib.pyplot as plt     

# --- Causal-learn 算法与工具 ---
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.cit import fisherz
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.graph.GraphNode import GraphNode
from causallearn.graph.SHD import SHD
from causallearn.utils.DAG2CPDAG import dag2cpdag 

# ==========================================
# 新增功能：自定义评估指标 (保持不变)
# ==========================================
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
                
                if has_edge_est and not has_edge_true:
                    fp += 1
                elif not has_edge_est and has_edge_true:
                    fn += 1
                elif has_edge_est and has_edge_true:
                    dir_true = (adj_true[j, i], adj_true[i, j]) 
                    dir_est  = (adj_est[j, i], adj_est[i, j])
                    if dir_true == dir_est:
                        tp += 1
                    else:
                        rev += 1 

    denom_prec = tp + fp + rev
    denom_recall = tp + fn + rev
    
    precision = tp / denom_prec if denom_prec > 0 else 0
    recall = tp / denom_recall if denom_recall > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n{'='*20} 自定义评估指标结果 {'='*20}")

    srs_score = f1_score 
    SRS_THRESHOLD = 0.6  
    MAX_SHD_TOLERANCE = 10 
    
    is_good_structure = (srs_score >= SRS_THRESHOLD) and (shd_val <= MAX_SHD_TOLERANCE)
    
    print(f"[指标 1] 结构可靠性评分 (SRS): {srs_score:.4f} (SHD: {shd_val})")
    if is_good_structure:
        print("   >>> 判定结果: [保留] 这是一个好的结构学习结果。")
    else:
        print("   >>> 判定结果: [排除] 结构偏差过大，建议丢弃或重新调优参数。")

    data_quality_status = ""
    if recall > 0.75 and precision > 0.75:
        data_quality_status = "Excellent (优质数据集：信号清晰且低噪)"
    elif recall < 0.5:
        data_quality_status = "Bad - Weak Signal (劣质数据集：信号过弱，权重可能过小)"
    elif precision < 0.5:
        data_quality_status = "Bad - Noisy (劣质数据集：噪声干扰大，产生大量伪边)"
    else:
        data_quality_status = "Mediocre (中等质量：存在部分信号丢失或噪声)"

    print(f"[指标 2] 数据集质量判定 (DSQ):")
    print(f"   >>> Recall: {recall:.2f}, Precision: {precision:.2f}")
    print(f"   >>> 判定结果: {data_quality_status}")
    print("="*60)
    
    return is_good_structure, data_quality_status

# ==========================================
# 可视化差异图 (带统计信息) (保持不变)
# ==========================================
def visualize_graph_differences(truth_graph, est_graph, node_names, title="Graph Comparison"):
    adj_true = truth_graph.graph
    adj_est = est_graph.graph
    n = len(node_names)
    
    G_vis = nx.DiGraph()
    G_vis.add_nodes_from(node_names)
    
    edges_tp = []; edges_fp = []; edges_fn = []; edges_rev = []
    checked = set()
    
    for i in range(n):
        for j in range(n):
            if i == j: continue
            pair_key = tuple(sorted((i, j)))
            if pair_key in checked: continue
            
            has_edge_true = (adj_true[i, j] != 0) and (adj_true[j, i] != 0)
            has_edge_est  = (adj_est[i, j] != 0) and (adj_est[j, i] != 0)
            
            u_name = node_names[i]; v_name = node_names[j]
            
            if has_edge_true and not has_edge_est:
                edges_fn.append((u_name, v_name))
                checked.add(pair_key)
            elif not has_edge_true and has_edge_est:
                edges_fp.append((u_name, v_name))
                checked.add(pair_key)
            elif has_edge_true and has_edge_est:
                dir_true = (adj_true[j, i], adj_true[i, j]) 
                dir_est  = (adj_est[j, i], adj_est[i, j])
                if dir_true == dir_est:
                    edges_tp.append((u_name, v_name))
                else:
                    edges_rev.append((u_name, v_name))
                checked.add(pair_key)

    n_fn = len(edges_fn); n_fp = len(edges_fp); n_rev = len(edges_rev); n_tp = len(edges_tp)

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G_vis, seed=42, k=0.5, iterations=50) 
    
    nx.draw_networkx_nodes(G_vis, pos, node_size=700, node_color='aliceblue', edgecolors='black', linewidths=1)
    nx.draw_networkx_labels(G_vis, pos, font_size=9, font_weight='bold')
    nx.draw_networkx_edges(G_vis, pos, edgelist=edges_fn, edge_color='gray', style='dashed', alpha=0.5, arrows=False)
    nx.draw_networkx_edges(G_vis, pos, edgelist=edges_fp, edge_color='red', width=1.5)
    nx.draw_networkx_edges(G_vis, pos, edgelist=edges_rev, edge_color='orange', width=2.0)
    nx.draw_networkx_edges(G_vis, pos, edgelist=edges_tp, edge_color='green', width=1.0, alpha=0.6)

    import matplotlib.lines as mlines
    line_tp = mlines.Line2D([], [], color='green', label='Correct (TP)')
    line_fp = mlines.Line2D([], [], color='red', label='Extra (FP)')
    line_fn = mlines.Line2D([], [], color='gray', linestyle='dashed', label='Missing (FN)')
    line_rv = mlines.Line2D([], [], color='orange', label='Wrong Direction')
    plt.legend(handles=[line_tp, line_fp, line_rv, line_fn], loc='upper right', framealpha=0.9)
    
    stats_text = (f"Result Statistics:\n------------------\nMissing Edges : {n_fn}\nExtra Edges   : {n_fp}\nWrong Dir     : {n_rev}\nCorrect       : {n_tp}")
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, fontsize=11, fontfamily='monospace', verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    plt.title(f"{title} (Visualization)", fontsize=14)
    plt.axis('off')
    output_file = "graph_comparison_with_stats.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   [Plot] 带统计信息的对比图已保存为: {output_file}")
    plt.show()

def align_graph_nodes(est_graph, truth_node_names):
    est_nodes = est_graph.get_nodes()
    for i, node in enumerate(est_nodes):
        if i < len(truth_node_names):
            node.set_name(truth_node_names[i])
    return est_graph

def get_truth_dag(pgmpy_model, node_names):
    nodes = [GraphNode(name) for name in node_names]
    name_to_node = {node.get_name(): node for node in nodes}
    truth_graph = GeneralGraph(nodes)
    for u, v in pgmpy_model.edges():
        if u in name_to_node and v in name_to_node:
            truth_graph.add_directed_edge(name_to_node[u], name_to_node[v])
    return truth_graph

# ==========================================
# 主程序
# ==========================================
def main():
    # ---------- 配置路径 ----------
    DATASET_NAME = "sachs" 
    bif_filename = f"{DATASET_NAME}.bif"
    csv_filename = f"{DATASET_NAME}_simulated_data.csv" # 要读取的本地CSV文件
    # -----------------------------

    print(f"1. 读取本地网络结构文件 (Ground Truth): {bif_filename} ...")
    if not os.path.exists(bif_filename):
        print(f"Error: 文件 '{bif_filename}' 未在当前目录下找到，请确保已手动放置该文件。")
        return

    reader = BIFReader(bif_filename)
    model_pgm = reader.get_model()
    
    truth_node_names = sorted(list(model_pgm.nodes()))
    n_nodes = len(truth_node_names)
    
    print("   构建 Truth Graphs...")
    truth_dag = get_truth_dag(model_pgm, truth_node_names)
    truth_cpdag = dag2cpdag(truth_dag)

    # ==========================================
    # [修改点] 改为读取本地 CSV 文件
    # ==========================================
    print(f"2. 读取本地 CSV 数据文件: {csv_filename} ...")
    if not os.path.exists(csv_filename):
        print(f"Error: 数据文件 '{csv_filename}' 未找到。请先生成或提供该文件！")
        return
        
    df = pd.read_csv(csv_filename)
    
    # 强制将列顺序与 BIF 中提取的 ground truth 节点顺序对齐
    df = df[truth_node_names]
    data_matrix = df.values
    
    # 标准化数据
    print("   正在对数据进行标准化处理...")
    data_matrix = (data_matrix - np.mean(data_matrix, axis=0)) / np.std(data_matrix, axis=0)

    # ==========================================
    # 运行算法
    # ==========================================
    print("3. 运行 PC 算法...")
    start_time = time.time()
    
    cg = pc(data_matrix, 0.05, fisherz, True)
    g_est = cg.G 
    
    end_time = time.time()
    print(f"   耗时: {end_time - start_time:.2f} s")

    g_est = align_graph_nodes(g_est, truth_node_names)

    print("   计算 SHD...")
    shd_obj = SHD(truth_cpdag, g_est)
    shd_val = shd_obj.get_shd()
    print(f"   SHD Result: {shd_val}")

    is_good, data_quality = custom_evaluation_metrics(truth_cpdag, g_est, truth_node_names, shd_val)

    # 准备数据以供保存
    df_to_save = pd.DataFrame(data_matrix, columns=truth_node_names)

    print("\n4. 结果处理与可视化...")
    if is_good:
        output_csv_filename = f"{DATASET_NAME}_accepted_data.csv"
        plot_title = f"Result: ACCEPTED ({data_quality})"
        print(f"   [Save] 数据集质量合格 ({data_quality})")
        print(f"   >>> 正在将数据保存至: {output_csv_filename} ...")
        df_to_save.to_csv(output_csv_filename, index=False)
        print("   >>> 保存成功！")
    else:
        output_csv_filename = f"{DATASET_NAME}_rejected_data.csv"
        plot_title = f"Result: REJECTED ({data_quality})"
        print(f"   [Save] 数据集质量不达标 ({data_quality})")
        print(f"   >>> 正在将'被拒绝'的数据保存至: {output_csv_filename} ...")
        df_to_save.to_csv(output_csv_filename, index=False)
        print("   >>> 保存成功（请检查该数据以进行调试）！")

    visualize_graph_differences(truth_cpdag, g_est, truth_node_names, title=plot_title)

if __name__ == "__main__":
    main()