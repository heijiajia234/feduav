import numpy as np
from constrain import check_communication_time_constraint, select_nodes_with_constraints
from mobility import Mobility
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
import time
import threading

#1选择百分比2候选解多样性3统一值域

class MOGAGreedy:
    def __init__(self, selection_ratio=0.2, weight_vectors=None):
        self.selection_ratio = selection_ratio*1.2
        self.simulation_data = None
        try:
            sim_data_path = Path(r"/tmp/resnet/simulation_data/simulation_data_seed42.pkl")
            if sim_data_path.exists():
                with open(sim_data_path, 'rb') as f:
                    self.simulation_data = pickle.load(f)
                print(f"成功加载仿真数据: {sim_data_path}")
            else:
                print(f"警告: 仿真数据文件不存在: {sim_data_path}")
        except Exception as e:
            print(f"加载仿真数据失败: {e}")
        self.trajectory_predictor = None
    def _check_constraints(self, clients, mobility, edges):
        """使用constrain模块的check_communication_time_constraint函数检查客户端约束"""
        valid_indices = []
        
        for client_id in range(len(clients)):
            client = clients[client_id]
            # 使用constrain模块的函数检查通信时间约束
            constraint_satisfied, _, _ = check_communication_time_constraint(
                client_id, client, edges, mobility
            )
            
            if constraint_satisfied:
                valid_indices.append(client_id)
        
        return valid_indices
    def select_clients(self, clients, mobility, edges, current_round, client_paths=None):
        """
        基于切比雪夫分解的客户端选择算法（修正版）
        
        改进点：
        1. 先生成候选解集，再统一过滤硬约束
        2. 添加并行化支持
        3. 增强日志监控
        """
        
        algorithm_start_time = time.time()
        
        # 计算最大选择数量
        max_selected = max(1, int(len(clients) * self.selection_ratio))
        constraint_start_time = time.time()
        
        valid_client_ids = self._check_constraints(clients, mobility, edges)
        
        constraint_elapsed = time.time() - constraint_start_time
        print("候选客户端",valid_client_ids)
        # 不再需要更新参考点，直接基于计算能力排序
        
        if not valid_client_ids:
            return []
        
        # 预计算客户端带宽需求
        client_bandwidths = {i: getattr(clients[i], 'wide', 1.0) for i in valid_client_ids}
        
        # 第3阶段: 切比雪夫分解生成候选解
        
        # 简化的候选解生成（基于计算能力排序）
        def calculate_client_score(client_id):
            client = clients[client_id]
            # 直接使用计算能力作为评分
            if hasattr(client, 'ep'):
                ep_value = getattr(client, 'ep', 3)
                # ep值越大，分数越小（优先级越高）
                score = max(0.0, (6.0 - ep_value) / 4.0)
            else:
                score = 0.5
            return (client_id, score)
        
        # 计算所有有效客户端的评分
        client_scores = [calculate_client_score(client_id) for client_id in valid_client_ids]
        
        # 按计算能力排序（分数越小越好，即计算能力越强越好）
        sorted_clients = sorted(client_scores, key=lambda x: x[1])
        
        # 生成单个候选解：按计算能力排序的客户端列表
        candidate_solution = [client_id for client_id, _ in sorted_clients]
        candidate_solutions = [candidate_solution]
        
        elapsed = time.time() - algorithm_start_time
        def filter_solution(solution_data):
            i, solution = solution_data
            if not solution:
                return None
            
            thread_id = threading.current_thread().ident
            start_time = time.time()
            
            filtered_sol = self._check_rsu_bandwidth_constraints_with_constrain(solution, clients, mobility, edges, max_selected)
            
            elapsed = time.time() - start_time
            if filtered_sol:
                return filtered_sol
            else:
                return None
        
        # 并发过滤所有候选解
        solution_data = list(enumerate(candidate_solutions))
        max_workers = max(1, min(len(candidate_solutions), mp.cpu_count() * 3))  # 3倍CPU核心数，至少为1
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            filter_results = list(executor.map(filter_solution, solution_data))
        
        # 过滤掉空结果
        filtered_solutions = [result for result in filter_results if result is not None]
        
        elapsed = time.time() - start_time
        # 智能剪枝层：替代原有的软约束评估层
        from intelligent_pruning_layer import IntelligentPruningLayer
        
        # 初始化智能剪枝层
        pruning_layer = IntelligentPruningLayer(
            soft_pruning_threshold=3,
            min_retention_ratio=0.7,
            max_supplement_ratio=0.33,
            scarce_region_count=2,
            fallback_attempts=3,
            client_paths=client_paths
        )
        
        # 准备简化的分数字典（基于计算能力）
        chebyshev_scores = {}
        for client_id in valid_client_ids:
            client = clients[client_id]
            # 直接使用计算能力作为分数
            if hasattr(client, 'ep'):
                ep_value = getattr(client, 'ep', 3)
                # ep值越大，分数越小（优先级越高）
                chebyshev_scores[client_id] = max(0.0, (6.0 - ep_value) / 4.0)
            else:
                chebyshev_scores[client_id] = 0.5
        
        # 对每个候选解应用智能剪枝层
        start_time = time.time()
        optimized_solutions = []
        pruning_metrics = []
        
        for solution in filtered_solutions:
            if not solution:
                continue
            
            # 应用智能剪枝层处理候选解
            result = pruning_layer.process_solution(
                solution=solution,
                clients=clients,
                mobility=mobility,
                edges=edges,
                global_client_pool=valid_client_ids,
                chebyshev_scores=chebyshev_scores
            )
            
            optimized_solution = result['optimized_solution']
            if optimized_solution:  # 只保留非空解
                optimized_solutions.append(optimized_solution)
                pruning_metrics.append(result['metrics'])
        
        elapsed = time.time() - start_time
        
        # 直接使用优化后的解，不再进行标签分布评估
        evaluated_solutions = []
        for i, solution in enumerate(optimized_solutions):
            # 计算简化的评分（基于解的大小）
            score = len(solution) / max(len(s) for s in optimized_solutions) if optimized_solutions else 0
            total_data_size = sum(clients[cid].datasetsize for cid in solution if cid < len(clients))
            
            evaluated_solutions.append((solution, score, total_data_size))
        
        # 选择最优解（智能剪枝层已经优化了每个候选解）
        if not evaluated_solutions:
            final_solution = self._intelligent_repair(candidate_solutions, clients, mobility, edges, None)
            solution_scores = []
        else:
            # 选择第一个解作为最终解（因为智能剪枝层已经进行了优化）
            # 或者可以选择客户端数量最多的解
            best_solution = max(evaluated_solutions, key=lambda x: len(x[0]))[0]
            final_solution = best_solution
            # 提取所有解的评分
            solution_scores = [score for _, score, _ in evaluated_solutions]
            
            # 记录智能剪枝层的性能指标
            if pruning_metrics:
                avg_hard_pruning_rate = sum(m['hard_pruning_elimination_rate'] for m in pruning_metrics) / len(pruning_metrics)
                avg_soft_pruning_rate = sum(m['soft_pruning_optimization_rate'] for m in pruning_metrics) / len(pruning_metrics)
                avg_coverage_improvement = sum(m['scarce_region_coverage_improvement'] for m in pruning_metrics) / len(pruning_metrics)
                
                print(f"智能剪枝层性能指标:")
                print(f"  平均硬剪枝淘汰率: {avg_hard_pruning_rate:.2%}")
                print(f"  平均软剪枝优化率: {avg_soft_pruning_rate:.2%}")
                print(f"  平均稀缺标签覆盖率提升: {avg_coverage_improvement:.2%}")
                print(f"  处理时间: {elapsed:.3f}秒")

        

        

        
        return final_solution

    def _check_rsu_bandwidth_constraints_with_constrain(self, solution, clients, mobility, edges, max_selected=None):
        """使用constrain.py的通信时间约束检查逻辑（移除RSU带宽约束，由智能剪枝层处理）"""
        if not solution:
            return []
            
        final_selected_clients = []
        
        # 按照原始候选解的排名顺序处理客户端
        for client_id in solution:
            if client_id >= len(clients):
                continue
                
            client = clients[client_id]
            
            # 使用constrain.py的时间约束检查
            time_constraint_satisfied, computation_rsu, communication_rsu = check_communication_time_constraint(
                client_id, client, edges, mobility
            )
            
            if not time_constraint_satisfied:
                continue
                
            # 如果通信时间约束满足，添加到最终选择列表
            # RSU带宽约束由智能剪枝层处理，避免重复检查
            final_selected_clients.append(client_id)
            
            # 限制选择数量，当达到最大选择数量时停止
            if max_selected and len(final_selected_clients) >= max_selected:
                break
                
        return final_selected_clients
    
    def _intelligent_repair(self, candidate_solutions, clients, mobility, edges, bandwidth_constraint=None):
        """
        智能修复机制：通过最小化修改来修复违反约束的候选解
        保持硬约束不变，只对解集进行精细调整
        """
        
        if not candidate_solutions:
            print("没有候选解可供修复，启动最终兜底")
            return self._final_fallback(clients)
        
        # 第一步：分析所有候选解的约束违反情况
        repair_candidates = []
        for sol_idx, solution in enumerate(candidate_solutions):
            if not solution:
                continue
            
            violation_info = self._analyze_constraint_violations(solution, clients, bandwidth_constraint)
            repair_candidates.append({
                'solution': solution,
                'violations': violation_info,
                'repair_cost': violation_info['total_violation']
            })
        
        if not repair_candidates:
            return self._final_fallback(clients)
        
        # 第二步：按修复成本排序，优先修复成本最低的解
        repair_candidates.sort(key=lambda x: x['repair_cost'])
        
        # 第三步：并发尝试修复前3个最有希望的候选解
        def repair_candidate(candidate_data):
            i, candidate = candidate_data
            thread_id = threading.current_thread().ident
            start_time = time.time()
            
            repaired_solution = self._repair_solution(
                candidate['solution'], 
                candidate['violations'], 
                clients, 
                bandwidth_constraint
            )
            
            elapsed = time.time() - start_time
            if repaired_solution:
                return repaired_solution
            else:
                print(f"❌ [修复失败 {i+1}] 线程{thread_id} 完成，耗时 {elapsed:.3f}s")
                return None
        
        # 使用线程池并发修复 - 激进并发策略
        repair_data = list(enumerate(repair_candidates[:3]))
        max_workers = max(1, min(len(repair_data), mp.cpu_count() * 2))  # 2倍CPU核心数，至少为1
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            repair_results = list(executor.map(repair_candidate, repair_data))
        
        elapsed = time.time() - start_time
        print(f"🔧 [修复阶段完成] 总耗时 {elapsed:.3f}s")
        
        # 返回第一个成功修复的解
        for result in repair_results:
            if result is not None:
                print(f"🎉 [修复成功] 找到可行解")
                return result
        
        # 第四步：如果修复失败，尝试构造新解
        print("直接修复失败，尝试基于最优候选解构造新解")
        constructed_solution = self._construct_feasible_solution(
            repair_candidates[0]['solution'], 
            clients, 
            mobility, 
            edges, 
            bandwidth_constraint
        )
        
        if constructed_solution:
            print(f"构造成功！新解集大小: {len(constructed_solution)}")
            return constructed_solution
        
        # 最终兜底
        print("智能修复失败，启动最终兜底")
        return self._final_fallback(clients)

    def _analyze_constraint_violations(self, solution, clients, bandwidth_constraint):
        """分析解的约束违反情况"""
        if bandwidth_constraint is None:
            return {
                'bandwidth_violation': 0,
                'total_violation': 0
            }
        
        total_bandwidth = sum(getattr(clients[idx], 'bandwidth', 10.0) for idx in solution)
        bandwidth_violation = max(0, total_bandwidth - bandwidth_constraint)
        
        return {
            'bandwidth_violation': bandwidth_violation,
            'total_violation': bandwidth_violation / bandwidth_constraint if bandwidth_constraint > 0 else 0
        }
    
    def _repair_solution(self, solution, violations, clients, bandwidth_constraint):
        """修复违反约束的解"""
        if violations['bandwidth_violation'] <= 0 or bandwidth_constraint is None:
            return solution
        
        # 按带宽需求排序，移除高带宽客户端
        sorted_clients = sorted(solution, key=lambda x: getattr(clients[x], 'bandwidth', 10.0), reverse=True)
        repaired = []
        total_bandwidth = 0
        
        for client_id in sorted_clients:
            client_bandwidth = getattr(clients[client_id], 'bandwidth', 10.0)
            if total_bandwidth + client_bandwidth <= bandwidth_constraint:
                repaired.append(client_id)
                total_bandwidth += client_bandwidth
        
        return repaired if repaired else None
    
    def _construct_feasible_solution(self, base_solution, clients, mobility, edges, bandwidth_constraint):
        """并发基于基础解构造可行解"""
        # 检查客户端约束的内部函数
        def check_client_constraints(client_id):
            if client_id >= len(clients):
                return None
            
            client = clients[client_id]
            predicted_trajectory = self._predict_trajectory(
                client_id,
                clients,
                mobility,
                client.computer,
                client.communication
            )
            if predicted_trajectory is None:
                return None
            
            # 获取预测的开始和结束位置
            start_position = predicted_trajectory[0]
            end_position = predicted_trajectory[-1]

            # 检查开始和结束位置是否在同一个RSU范围内
            start_rsu = None
            end_rsu = None

            for edge in edges:
                # 检查开始位置是否在RSU范围内
                start_distance = np.linalg.norm(start_position - np.array([edge.x, edge.y]))
                if start_distance <= edge.range:
                    start_rsu = edge

                # 检查结束位置是否在RSU范围内
                end_distance = np.linalg.norm(end_position - np.array([edge.x, edge.y]))
                if end_distance <= edge.range:
                    end_rsu = edge

                # 如果找到了开始和结束的RSU，检查是否是同一个
                if start_rsu and end_rsu:
                    if start_rsu.id == end_rsu.id:
                        return client_id
            return None
        
        # 使用线程池并发检查约束 - 激进并发策略
        max_workers = max(1, min(len(clients), mp.cpu_count() * 4))  # 4倍CPU核心数，至少为1
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(check_client_constraints, range(len(clients))))
        
        elapsed = time.time() - start_time
        # 过滤出满足约束的客户端
        valid_clients = [client_id for client_id in results if client_id is not None]
        print(f"✅ [约束检查完成] 耗时 {elapsed:.3f}s，{len(valid_clients)}/{len(clients)} 个客户端满足约束")
        
        if not valid_clients:
            return None
        
        # 并发计算客户端带宽信息
        def get_client_bandwidth(client_id):
            if client_id < len(clients):
                return (client_id, getattr(clients[client_id], 'bandwidth', 10.0))
            return (client_id, 10.0)
        
        # 使用线程池并发获取带宽信息
        max_workers = max(1, min(len(base_solution), mp.cpu_count()))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            bandwidth_info = dict(executor.map(get_client_bandwidth, base_solution))
        
        # 优先选择基础解中的客户端
        selected = []
        total_bandwidth = 0
        
        for client_id in base_solution:
            if client_id in valid_clients:
                client_bandwidth = bandwidth_info.get(client_id, 10.0)
                if bandwidth_constraint is None or total_bandwidth + client_bandwidth <= bandwidth_constraint:
                    selected.append(client_id)
                    total_bandwidth += client_bandwidth
        
        # 如果还有带宽余量，添加其他客户端
        remaining_clients = [c for c in valid_clients if c not in selected]
        
        # 并发获取剩余客户端的带宽信息
        if remaining_clients:
            max_workers = max(1, min(len(remaining_clients), mp.cpu_count()))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                remaining_bandwidth_info = dict(executor.map(get_client_bandwidth, remaining_clients))
            
            for client_id in remaining_clients:
                client_bandwidth = remaining_bandwidth_info.get(client_id, 10.0)
                if bandwidth_constraint is None or total_bandwidth + client_bandwidth <= bandwidth_constraint:
                    selected.append(client_id)
                    total_bandwidth += client_bandwidth
        
        return selected if selected else None
    
    def _final_fallback(self, clients):
        """最终兜底机制"""
        if not clients:
            return []
        
        # 选择第一个可用客户端
        return [0] if clients else []
ChebyshevGreedyElite = MOGAGreedy



        