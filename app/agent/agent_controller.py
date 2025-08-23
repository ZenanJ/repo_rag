"""智能代理控制器

协调各个组件，实现自主代码问题定位工作流
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum

from .error_parser import ErrorLogParser, ErrorInfo
from .similarity_locator import SimilarityLocator, SimilarityResult
from .ast_analyzer import ASTAnalyzer, ASTNode
from .recursive_locator import RecursiveLocator, LocationResult

logger = logging.getLogger(__name__)

class LocatorStrategy(Enum):
    """定位策略枚举"""
    SIMILARITY_ONLY = "similarity_only"
    AST_TRAVERSAL = "ast_traversal"
    HYBRID = "hybrid"

@dataclass
class AgentInput:
    """代理输入数据结构"""
    service_name: str  # 报错服务名称
    error_log: str     # 错误日志内容
    repository_path: str  # 代码仓库路径
    max_depth: int = 5    # 最大递归深度
    strategy: LocatorStrategy = LocatorStrategy.HYBRID

@dataclass
class AgentOutput:
    """代理输出数据结构"""
    success: bool
    root_cause_file: Optional[str]
    root_cause_line: Optional[int]
    root_cause_function: Optional[str]
    confidence_score: float
    trace_path: List[Dict[str, Any]]  # 追踪路径
    error_analysis: Dict[str, Any]    # 错误分析结果
    recommendations: List[str]         # 修复建议

class AgentController:
    """智能代理主控制器"""
    
    def __init__(self, 
                 error_parser: ErrorLogParser,
                 similarity_locator: SimilarityLocator,
                 ast_analyzer: ASTAnalyzer,
                 recursive_locator: RecursiveLocator):
        self.error_parser = error_parser
        self.similarity_locator = similarity_locator
        self.ast_analyzer = ast_analyzer
        self.recursive_locator = recursive_locator
        
    async def locate_problem(self, agent_input: AgentInput) -> AgentOutput:
        """主要的问题定位方法
        
        Args:
            agent_input: 代理输入数据
            
        Returns:
            AgentOutput: 定位结果
        """
        logger.info(f"开始定位服务 {agent_input.service_name} 的问题")
        
        try:
            # 1. 解析错误日志
            error_info = await self._parse_error_log(agent_input.error_log)
            
            # 2. 根据策略选择定位方法
            if agent_input.strategy == LocatorStrategy.SIMILARITY_ONLY:
                result = await self._similarity_only_locate(error_info, agent_input)
            elif agent_input.strategy == LocatorStrategy.AST_TRAVERSAL:
                result = await self._ast_traversal_locate(error_info, agent_input)
            else:  # HYBRID
                result = await self._hybrid_locate(error_info, agent_input)
                
            return result
            
        except Exception as e:
            logger.error(f"问题定位过程中发生错误: {e}")
            return AgentOutput(
                success=False,
                root_cause_file=None,
                root_cause_line=None,
                root_cause_function=None,
                confidence_score=0.0,
                trace_path=[],
                error_analysis={"error": str(e)},
                recommendations=["请检查错误日志格式和代码仓库路径"]
            )
    
    async def _parse_error_log(self, error_log: str) -> ErrorInfo:
        """解析错误日志"""
        logger.debug("解析错误日志")
        return await self.error_parser.parse(error_log)
    
    async def _similarity_only_locate(self, error_info: ErrorInfo, 
                                     agent_input: AgentInput) -> AgentOutput:
        """仅使用相似度检索定位"""
        logger.debug("使用相似度检索定位")
        
        similarity_results = await self.similarity_locator.search(
            error_info, agent_input.repository_path
        )
        
        if not similarity_results:
            return self._create_failed_output("相似度检索未找到相关代码")
            
        best_result = similarity_results[0]
        return AgentOutput(
            success=True,
            root_cause_file=best_result.file_path,
            root_cause_line=best_result.line_number,
            root_cause_function=best_result.function_name,
            confidence_score=best_result.confidence,
            trace_path=[{
                "method": "similarity_search",
                "file": best_result.file_path,
                "line": best_result.line_number,
                "confidence": best_result.confidence
            }],
            error_analysis=error_info.to_dict(),
            recommendations=self._generate_recommendations(best_result)
        )
    
    async def _ast_traversal_locate(self, error_info: ErrorInfo,
                                   agent_input: AgentInput) -> AgentOutput:
        """使用AST遍历定位"""
        logger.debug("使用AST遍历定位")
        
        # 首先尝试找到入口点
        entry_points = await self._find_entry_points(error_info, agent_input.repository_path)
        
        if not entry_points:
            return self._create_failed_output("无法找到代码入口点")
            
        # 使用递归定位器进行深度搜索
        location_result = await self.recursive_locator.locate(
            entry_points, error_info, agent_input.max_depth
        )
        
        return self._convert_location_result(location_result, error_info)
    
    async def _hybrid_locate(self, error_info: ErrorInfo,
                           agent_input: AgentInput) -> AgentOutput:
        """混合策略定位"""
        logger.debug("使用混合策略定位")
        
        # 1. 先尝试相似度检索
        similarity_results = await self.similarity_locator.search(
            error_info, agent_input.repository_path
        )
        
        # 2. 如果相似度检索结果置信度较高，直接返回
        if similarity_results and similarity_results[0].confidence > 0.8:
            logger.info("相似度检索置信度较高，直接返回结果")
            return await self._similarity_only_locate(error_info, agent_input)
        
        # 3. 否则使用AST遍历进行深度分析
        logger.info("相似度检索置信度较低，启用AST遍历")
        ast_result = await self._ast_traversal_locate(error_info, agent_input)
        
        # 4. 合并结果
        if ast_result.success:
            # 将相似度检索结果作为补充信息
            ast_result.trace_path.insert(0, {
                "method": "similarity_search_preliminary",
                "results": [r.to_dict() for r in similarity_results[:3]]
            })
            
        return ast_result
    
    async def _find_entry_points(self, error_info: ErrorInfo, 
                               repository_path: str) -> List[ASTNode]:
        """查找代码入口点"""
        # 基于错误信息中的文件名、函数名等查找入口点
        entry_points = []
        
        if error_info.file_path:
            nodes = await self.ast_analyzer.analyze_file(error_info.file_path)
            entry_points.extend(nodes)
            
        if error_info.function_name:
            nodes = await self.ast_analyzer.find_function(
                repository_path, error_info.function_name
            )
            entry_points.extend(nodes)
            
        return entry_points
    
    def _convert_location_result(self, location_result: LocationResult,
                               error_info: ErrorInfo) -> AgentOutput:
        """转换定位结果为代理输出"""
        if not location_result.success:
            return self._create_failed_output(location_result.error_message)
            
        return AgentOutput(
            success=True,
            root_cause_file=location_result.root_cause_file,
            root_cause_line=location_result.root_cause_line,
            root_cause_function=location_result.root_cause_function,
            confidence_score=location_result.confidence_score,
            trace_path=location_result.trace_path,
            error_analysis=error_info.to_dict(),
            recommendations=location_result.recommendations
        )
    
    def _create_failed_output(self, reason: str) -> AgentOutput:
        """创建失败的输出结果"""
        return AgentOutput(
            success=False,
            root_cause_file=None,
            root_cause_line=None,
            root_cause_function=None,
            confidence_score=0.0,
            trace_path=[],
            error_analysis={"failure_reason": reason},
            recommendations=["请检查错误日志内容和代码仓库结构"]
        )
    
    def _generate_recommendations(self, result: SimilarityResult) -> List[str]:
        """生成修复建议"""
        recommendations = []
        
        if result.confidence > 0.9:
            recommendations.append("高置信度匹配，建议重点检查此处代码")
        elif result.confidence > 0.7:
            recommendations.append("中等置信度匹配，建议结合上下文分析")
        else:
            recommendations.append("低置信度匹配，建议扩大搜索范围")
            
        recommendations.append(f"检查文件 {result.file_path} 第 {result.line_number} 行")
        
        if result.function_name:
            recommendations.append(f"重点关注函数 {result.function_name} 的实现")
            
        return recommendations