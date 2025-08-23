"""相似度定位器

基于向量相似度检索定位相关代码
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from ..search.vector_search import CodeSearchEngine
from ..indexing.vector_index import CodeVectorIndex
from ..indexing.custom_embedding import CustomEmbedding
from .error_parser import ErrorInfo

logger = logging.getLogger(__name__)

@dataclass
class SimilarityResult:
    """相似度检索结果"""
    file_path: str
    line_number: int
    function_name: Optional[str]
    class_name: Optional[str]
    code_snippet: str
    confidence: float
    similarity_score: float
    match_type: str  # 'error_message', 'keywords', 'stack_trace'
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "file_path": self.file_path,
            "line_number": self.line_number,
            "function_name": self.function_name,
            "class_name": self.class_name,
            "code_snippet": self.code_snippet,
            "confidence": self.confidence,
            "similarity_score": self.similarity_score,
            "match_type": self.match_type
        }

class SimilarityLocator:
    """相似度定位器"""
    
    def __init__(self, search_engine: CodeSearchEngine):
        self.search_engine = search_engine
        self.confidence_threshold = 0.3  # 最低置信度阈值
        self.max_results = 10  # 最大返回结果数
    
    async def search(self, error_info: ErrorInfo, repository_path: str) -> List[SimilarityResult]:
        """基于错误信息搜索相关代码
        
        Args:
            error_info: 错误信息
            repository_path: 代码仓库路径
            
        Returns:
            List[SimilarityResult]: 相似度检索结果列表
        """
        logger.info("开始相似度检索")
        
        results = []
        
        # 1. 基于错误消息搜索
        if error_info.error_message:
            message_results = await self._search_by_error_message(
                error_info.error_message, repository_path
            )
            results.extend(message_results)
        
        # 2. 基于关键词搜索
        if error_info.error_keywords:
            keyword_results = await self._search_by_keywords(
                error_info.error_keywords, repository_path
            )
            results.extend(keyword_results)
        
        # 3. 基于堆栈跟踪搜索
        if error_info.stack_trace:
            stack_results = await self._search_by_stack_trace(
                error_info.stack_trace, repository_path
            )
            results.extend(stack_results)
        
        # 4. 基于文件路径搜索（如果有）
        if error_info.file_path:
            file_results = await self._search_by_file_path(
                error_info.file_path, error_info.line_number, repository_path
            )
            results.extend(file_results)
        
        # 5. 去重和排序
        unique_results = self._deduplicate_results(results)
        sorted_results = sorted(unique_results, key=lambda x: x.confidence, reverse=True)
        
        # 6. 过滤低置信度结果
        filtered_results = [
            result for result in sorted_results 
            if result.confidence >= self.confidence_threshold
        ]
        
        logger.info(f"相似度检索完成，找到 {len(filtered_results)} 个相关结果")
        return filtered_results[:self.max_results]
    
    async def _search_by_error_message(self, error_message: str, 
                                     repository_path: str) -> List[SimilarityResult]:
        """基于错误消息搜索"""
        logger.debug(f"基于错误消息搜索: {error_message[:100]}...")
        
        try:
            # 使用向量搜索引擎搜索
            search_results = await self.search_engine.search(
                query=error_message,
                search_type="hybrid",
                top_k=20
            )
            
            results = []
            for result in search_results:
                similarity_result = SimilarityResult(
                    file_path=result.get('file_path', ''),
                    line_number=result.get('line_number', 0),
                    function_name=result.get('function_name'),
                    class_name=result.get('class_name'),
                    code_snippet=result.get('content', ''),
                    confidence=self._calculate_confidence(
                        result.get('score', 0), 'error_message'
                    ),
                    similarity_score=result.get('score', 0),
                    match_type='error_message'
                )
                results.append(similarity_result)
            
            return results
            
        except Exception as e:
            logger.error(f"错误消息搜索失败: {e}")
            return []
    
    async def _search_by_keywords(self, keywords: List[str], 
                                repository_path: str) -> List[SimilarityResult]:
        """基于关键词搜索"""
        logger.debug(f"基于关键词搜索: {keywords}")
        
        results = []
        
        # 为每个关键词进行搜索
        for keyword in keywords[:5]:  # 限制关键词数量
            try:
                search_results = await self.search_engine.search(
                    query=keyword,
                    search_type="keyword",
                    top_k=10
                )
                
                for result in search_results:
                    similarity_result = SimilarityResult(
                        file_path=result.get('file_path', ''),
                        line_number=result.get('line_number', 0),
                        function_name=result.get('function_name'),
                        class_name=result.get('class_name'),
                        code_snippet=result.get('content', ''),
                        confidence=self._calculate_confidence(
                            result.get('score', 0), 'keywords'
                        ),
                        similarity_score=result.get('score', 0),
                        match_type='keywords'
                    )
                    results.append(similarity_result)
                    
            except Exception as e:
                logger.error(f"关键词 '{keyword}' 搜索失败: {e}")
                continue
        
        return results
    
    async def _search_by_stack_trace(self, stack_trace: List[str], 
                                   repository_path: str) -> List[SimilarityResult]:
        """基于堆栈跟踪搜索"""
        logger.debug("基于堆栈跟踪搜索")
        
        results = []
        
        # 提取堆栈跟踪中的关键信息
        for trace_line in stack_trace[:3]:  # 只处理前3行
            # 提取函数名和文件信息
            import re
            
            # Python格式: in function_name
            func_match = re.search(r'in (\w+)', trace_line)
            if func_match:
                function_name = func_match.group(1)
                try:
                    search_results = await self.search_engine.search(
                        query=f"def {function_name}",
                        search_type="hybrid",
                        top_k=5
                    )
                    
                    for result in search_results:
                        similarity_result = SimilarityResult(
                            file_path=result.get('file_path', ''),
                            line_number=result.get('line_number', 0),
                            function_name=result.get('function_name'),
                            class_name=result.get('class_name'),
                            code_snippet=result.get('content', ''),
                            confidence=self._calculate_confidence(
                                result.get('score', 0), 'stack_trace'
                            ),
                            similarity_score=result.get('score', 0),
                            match_type='stack_trace'
                        )
                        results.append(similarity_result)
                        
                except Exception as e:
                    logger.error(f"堆栈跟踪搜索失败: {e}")
                    continue
        
        return results
    
    async def _search_by_file_path(self, file_path: str, line_number: Optional[int],
                                 repository_path: str) -> List[SimilarityResult]:
        """基于文件路径搜索"""
        logger.debug(f"基于文件路径搜索: {file_path}:{line_number}")
        
        results = []
        
        try:
            # 搜索文件名
            import os
            filename = os.path.basename(file_path)
            
            search_results = await self.search_engine.search(
                query=filename,
                search_type="hybrid",
                top_k=10
            )
            
            for result in search_results:
                # 如果文件路径匹配，给予更高的置信度
                confidence_boost = 0.0
                if result.get('file_path', '').endswith(filename):
                    confidence_boost = 0.3
                
                similarity_result = SimilarityResult(
                    file_path=result.get('file_path', ''),
                    line_number=result.get('line_number', 0),
                    function_name=result.get('function_name'),
                    class_name=result.get('class_name'),
                    code_snippet=result.get('content', ''),
                    confidence=min(1.0, self._calculate_confidence(
                        result.get('score', 0), 'file_path'
                    ) + confidence_boost),
                    similarity_score=result.get('score', 0),
                    match_type='file_path'
                )
                results.append(similarity_result)
                
        except Exception as e:
            logger.error(f"文件路径搜索失败: {e}")
        
        return results
    
    def _calculate_confidence(self, similarity_score: float, match_type: str) -> float:
        """计算置信度
        
        Args:
            similarity_score: 相似度分数
            match_type: 匹配类型
            
        Returns:
            float: 置信度 (0-1)
        """
        # 基础置信度基于相似度分数
        base_confidence = min(1.0, similarity_score)
        
        # 根据匹配类型调整置信度
        type_weights = {
            'error_message': 1.0,    # 错误消息匹配权重最高
            'stack_trace': 0.9,      # 堆栈跟踪次之
            'file_path': 0.8,        # 文件路径匹配
            'keywords': 0.7          # 关键词匹配权重最低
        }
        
        weight = type_weights.get(match_type, 0.5)
        confidence = base_confidence * weight
        
        return min(1.0, confidence)
    
    def _deduplicate_results(self, results: List[SimilarityResult]) -> List[SimilarityResult]:
        """去重结果"""
        seen = set()
        unique_results = []
        
        for result in results:
            # 使用文件路径和行号作为唯一标识
            key = (result.file_path, result.line_number)
            
            if key not in seen:
                seen.add(key)
                unique_results.append(result)
            else:
                # 如果已存在，选择置信度更高的
                for i, existing in enumerate(unique_results):
                    if (existing.file_path, existing.line_number) == key:
                        if result.confidence > existing.confidence:
                            unique_results[i] = result
                        break
        
        return unique_results
    
    def set_confidence_threshold(self, threshold: float):
        """设置置信度阈值"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
    
    def set_max_results(self, max_results: int):
        """设置最大返回结果数"""
        self.max_results = max(1, max_results)