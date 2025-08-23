"""递归定位器

实现多层级代码追踪和问题根源定位
"""

import logging
from typing import List, Dict, Optional, Any, Set, Tuple
from dataclasses import dataclass
from enum import Enum

from .ast_analyzer import ASTAnalyzer, ASTNode
from .error_parser import ErrorInfo
from .similarity_locator import SimilarityLocator

logger = logging.getLogger(__name__)

class TraversalStrategy(Enum):
    """遍历策略"""
    DEPTH_FIRST = "depth_first"      # 深度优先
    BREADTH_FIRST = "breadth_first"  # 广度优先
    HEURISTIC = "heuristic"          # 启发式搜索

@dataclass
class TraversalStep:
    """遍历步骤"""
    node: ASTNode
    depth: int
    parent_step: Optional['TraversalStep']
    confidence: float
    reason: str  # 为什么选择这个节点
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "node": self.node.to_dict(),
            "depth": self.depth,
            "confidence": self.confidence,
            "reason": self.reason,
            "parent": self.parent_step.node.name if self.parent_step else None
        }

@dataclass
class LocationResult:
    """定位结果"""
    success: bool
    root_cause_file: Optional[str]
    root_cause_line: Optional[int]
    root_cause_function: Optional[str]
    confidence_score: float
    trace_path: List[Dict[str, Any]]
    error_message: Optional[str]
    recommendations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "success": self.success,
            "root_cause_file": self.root_cause_file,
            "root_cause_line": self.root_cause_line,
            "root_cause_function": self.root_cause_function,
            "confidence_score": self.confidence_score,
            "trace_path": self.trace_path,
            "error_message": self.error_message,
            "recommendations": self.recommendations
        }

class RecursiveLocator:
    """递归定位器"""
    
    def __init__(self, ast_analyzer: ASTAnalyzer, similarity_locator: SimilarityLocator):
        self.ast_analyzer = ast_analyzer
        self.similarity_locator = similarity_locator
        self.max_depth = 10  # 最大递归深度
        self.confidence_threshold = 0.5  # 置信度阈值
        self.visited_nodes = set()  # 已访问的节点
    
    async def locate(self, entry_points: List[ASTNode], error_info: ErrorInfo, 
                   max_depth: int = 5) -> LocationResult:
        """递归定位问题根源
        
        Args:
            entry_points: 入口点节点列表
            error_info: 错误信息
            max_depth: 最大递归深度
            
        Returns:
            LocationResult: 定位结果
        """
        logger.info("开始递归定位")
        
        self.max_depth = max_depth
        self.visited_nodes.clear()
        
        if not entry_points:
            return self._create_failed_result("没有找到入口点")
        
        # 尝试不同的遍历策略
        strategies = [TraversalStrategy.HEURISTIC, TraversalStrategy.DEPTH_FIRST]
        
        for strategy in strategies:
            logger.debug(f"尝试遍历策略: {strategy.value}")
            
            result = await self._traverse_with_strategy(
                entry_points, error_info, strategy
            )
            
            if result.success and result.confidence_score > self.confidence_threshold:
                logger.info(f"使用策略 {strategy.value} 成功定位")
                return result
        
        # 如果所有策略都失败，返回最佳结果
        logger.warning("所有遍历策略都未能找到高置信度结果")
        return await self._traverse_with_strategy(
            entry_points, error_info, TraversalStrategy.HEURISTIC
        )
    
    async def _traverse_with_strategy(self, entry_points: List[ASTNode], 
                                    error_info: ErrorInfo,
                                    strategy: TraversalStrategy) -> LocationResult:
        """使用指定策略进行遍历"""
        if strategy == TraversalStrategy.DEPTH_FIRST:
            return await self._depth_first_search(entry_points, error_info)
        elif strategy == TraversalStrategy.BREADTH_FIRST:
            return await self._breadth_first_search(entry_points, error_info)
        else:  # HEURISTIC
            return await self._heuristic_search(entry_points, error_info)
    
    async def _depth_first_search(self, entry_points: List[ASTNode], 
                                error_info: ErrorInfo) -> LocationResult:
        """深度优先搜索"""
        logger.debug("执行深度优先搜索")
        
        best_result = None
        best_confidence = 0.0
        
        for entry_point in entry_points:
            result = await self._dfs_recursive(
                entry_point, error_info, 0, None, []
            )
            
            if result and result.confidence_score > best_confidence:
                best_result = result
                best_confidence = result.confidence_score
        
        return best_result or self._create_failed_result("深度优先搜索未找到结果")
    
    async def _dfs_recursive(self, node: ASTNode, error_info: ErrorInfo, 
                           depth: int, parent_step: Optional[TraversalStep],
                           path: List[TraversalStep]) -> Optional[LocationResult]:
        """递归深度优先搜索"""
        if depth >= self.max_depth:
            return None
        
        node_key = f"{node.file_path}:{node.line_number}:{node.name}"
        if node_key in self.visited_nodes:
            return None
        
        self.visited_nodes.add(node_key)
        
        # 计算当前节点的相关性
        relevance = await self._calculate_node_relevance(node, error_info)
        
        current_step = TraversalStep(
            node=node,
            depth=depth,
            parent_step=parent_step,
            confidence=relevance,
            reason=f"DFS遍历，相关性: {relevance:.2f}"
        )
        
        current_path = path + [current_step]
        
        # 如果相关性足够高，可能是根源
        if relevance > 0.8:
            return self._create_success_result(node, current_path, relevance)
        
        # 继续搜索依赖
        dependencies = await self._get_node_dependencies(node)
        
        for dep in dependencies:
            result = await self._dfs_recursive(
                dep, error_info, depth + 1, current_step, current_path
            )
            if result and result.confidence_score > 0.7:
                return result
        
        return None
    
    async def _breadth_first_search(self, entry_points: List[ASTNode], 
                                  error_info: ErrorInfo) -> LocationResult:
        """广度优先搜索"""
        logger.debug("执行广度优先搜索")
        
        from collections import deque
        
        queue = deque()
        
        # 初始化队列
        for entry_point in entry_points:
            initial_step = TraversalStep(
                node=entry_point,
                depth=0,
                parent_step=None,
                confidence=await self._calculate_node_relevance(entry_point, error_info),
                reason="BFS入口点"
            )
            queue.append((initial_step, [initial_step]))
        
        best_result = None
        best_confidence = 0.0
        
        while queue:
            current_step, path = queue.popleft()
            
            if current_step.depth >= self.max_depth:
                continue
            
            node_key = f"{current_step.node.file_path}:{current_step.node.line_number}:{current_step.node.name}"
            if node_key in self.visited_nodes:
                continue
            
            self.visited_nodes.add(node_key)
            
            # 检查是否是潜在的根源
            if current_step.confidence > 0.7:
                result = self._create_success_result(
                    current_step.node, path, current_step.confidence
                )
                if result.confidence_score > best_confidence:
                    best_result = result
                    best_confidence = result.confidence_score
            
            # 添加依赖到队列
            dependencies = await self._get_node_dependencies(current_step.node)
            
            for dep in dependencies:
                dep_relevance = await self._calculate_node_relevance(dep, error_info)
                dep_step = TraversalStep(
                    node=dep,
                    depth=current_step.depth + 1,
                    parent_step=current_step,
                    confidence=dep_relevance,
                    reason=f"BFS依赖，相关性: {dep_relevance:.2f}"
                )
                queue.append((dep_step, path + [dep_step]))
        
        return best_result or self._create_failed_result("广度优先搜索未找到结果")
    
    async def _heuristic_search(self, entry_points: List[ASTNode], 
                              error_info: ErrorInfo) -> LocationResult:
        """启发式搜索"""
        logger.debug("执行启发式搜索")
        
        import heapq
        
        # 优先队列：(-confidence, step, path)
        priority_queue = []
        
        # 初始化优先队列
        for entry_point in entry_points:
            relevance = await self._calculate_node_relevance(entry_point, error_info)
            initial_step = TraversalStep(
                node=entry_point,
                depth=0,
                parent_step=None,
                confidence=relevance,
                reason="启发式入口点"
            )
            heapq.heappush(priority_queue, (
                -relevance, initial_step, [initial_step]
            ))
        
        best_result = None
        best_confidence = 0.0
        
        while priority_queue:
            neg_confidence, current_step, path = heapq.heappop(priority_queue)
            confidence = -neg_confidence
            
            if current_step.depth >= self.max_depth:
                continue
            
            node_key = f"{current_step.node.file_path}:{current_step.node.line_number}:{current_step.node.name}"
            if node_key in self.visited_nodes:
                continue
            
            self.visited_nodes.add(node_key)
            
            # 检查是否是潜在的根源
            if confidence > 0.6:
                result = self._create_success_result(
                    current_step.node, path, confidence
                )
                if result.confidence_score > best_confidence:
                    best_result = result
                    best_confidence = result.confidence_score
                
                # 如果置信度很高，直接返回
                if confidence > 0.9:
                    return result
            
            # 添加依赖到优先队列
            dependencies = await self._get_node_dependencies(current_step.node)
            
            for dep in dependencies:
                dep_relevance = await self._calculate_node_relevance(dep, error_info)
                # 启发式：结合父节点置信度
                combined_confidence = (dep_relevance + confidence) / 2
                
                dep_step = TraversalStep(
                    node=dep,
                    depth=current_step.depth + 1,
                    parent_step=current_step,
                    confidence=combined_confidence,
                    reason=f"启发式依赖，组合置信度: {combined_confidence:.2f}"
                )
                
                heapq.heappush(priority_queue, (
                    -combined_confidence, dep_step, path + [dep_step]
                ))
        
        return best_result or self._create_failed_result("启发式搜索未找到结果")
    
    async def _calculate_node_relevance(self, node: ASTNode, error_info: ErrorInfo) -> float:
        """计算节点与错误的相关性"""
        relevance = 0.0
        
        # 1. 名称匹配
        if error_info.function_name and node.name == error_info.function_name:
            relevance += 0.5
        
        # 2. 文件路径匹配
        if error_info.file_path and error_info.file_path in node.file_path:
            relevance += 0.3
        
        # 3. 关键词匹配
        if error_info.error_keywords:
            keyword_matches = 0
            for keyword in error_info.error_keywords:
                if keyword.lower() in node.name.lower():
                    keyword_matches += 1
                # 检查函数调用
                for call in node.calls:
                    if keyword.lower() in call.lower():
                        keyword_matches += 1
            
            if keyword_matches > 0:
                relevance += min(0.4, keyword_matches * 0.1)
        
        # 4. 错误类型相关性
        if error_info.error_type:
            error_type_keywords = {
                'import_error': ['import', 'module'],
                'attribute_error': ['getattr', 'setattr', 'hasattr'],
                'type_error': ['isinstance', 'type', 'cast'],
                'value_error': ['validate', 'check', 'parse'],
                'key_error': ['get', 'key', 'dict'],
                'index_error': ['index', 'list', 'array']
            }
            
            type_keywords = error_type_keywords.get(error_info.error_type.value, [])
            for keyword in type_keywords:
                if keyword in node.name.lower() or any(keyword in call.lower() for call in node.calls):
                    relevance += 0.2
                    break
        
        return min(1.0, relevance)
    
    async def _get_node_dependencies(self, node: ASTNode) -> List[ASTNode]:
        """获取节点的依赖"""
        dependencies = []
        
        if node.node_type == "function":
            # 获取函数依赖
            func_deps = await self.ast_analyzer.get_function_dependencies(node)
            dependencies.extend(func_deps)
            
            # 查找函数调用的定义
            for call in node.calls:
                # 在同一文件中查找
                file_nodes = await self.ast_analyzer.analyze_file(node.file_path)
                for file_node in file_nodes:
                    if file_node.node_type == "function" and file_node.name == call:
                        dependencies.append(file_node)
        
        return dependencies
    
    def _create_success_result(self, node: ASTNode, path: List[TraversalStep], 
                             confidence: float) -> LocationResult:
        """创建成功结果"""
        trace_path = [step.to_dict() for step in path]
        
        recommendations = [
            f"检查文件 {node.file_path} 第 {node.line_number} 行",
            f"重点关注函数 {node.name}"
        ]
        
        if confidence > 0.8:
            recommendations.append("高置信度匹配，建议优先检查此处")
        elif confidence > 0.6:
            recommendations.append("中等置信度匹配，建议结合上下文分析")
        else:
            recommendations.append("低置信度匹配，建议扩大搜索范围")
        
        return LocationResult(
            success=True,
            root_cause_file=node.file_path,
            root_cause_line=node.line_number,
            root_cause_function=node.name,
            confidence_score=confidence,
            trace_path=trace_path,
            error_message=None,
            recommendations=recommendations
        )
    
    def _create_failed_result(self, reason: str) -> LocationResult:
        """创建失败结果"""
        return LocationResult(
            success=False,
            root_cause_file=None,
            root_cause_line=None,
            root_cause_function=None,
            confidence_score=0.0,
            trace_path=[],
            error_message=reason,
            recommendations=["建议检查错误日志格式和代码仓库结构"]
        )
    
    def set_max_depth(self, max_depth: int):
        """设置最大递归深度"""
        self.max_depth = max(1, max_depth)
    
    def set_confidence_threshold(self, threshold: float):
        """设置置信度阈值"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))