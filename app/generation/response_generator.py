# Response generation implementation using LangChain
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_openai import OpenAI, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import LLMChain
from langchain_community.callbacks import get_openai_callback

from app.config import config
from app.search.vector_search import SearchResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class GenerationResult:
    """生成结果数据结构"""
    answer: str
    sources: List[SearchResult]
    token_usage: Dict[str, int]
    confidence: float
    
class ResponseGenerator:
    """响应生成器"""
    
    def __init__(self):
        # 配置ChatOpenAI以支持自定义API端点
        llm_kwargs = {
            "model_name": config.openai_model,
            "temperature": 0.1,
            "openai_api_key": config.openai_api_key,
            "request_timeout": config.openai_timeout,
            "max_retries": config.openai_max_retries
        }
        
        # 如果使用自定义API端点，添加base_url参数
        if config.openai_api_base != "https://api.openai.com/v1":
            llm_kwargs["openai_api_base"] = config.openai_api_base
            logger.info(f"使用自定义OpenAI API端点: {config.openai_api_base}")
        
        self.llm = ChatOpenAI(**llm_kwargs)
        
        # 系统提示模板
        self.system_prompt = """
你是一个专业的代码助手，擅长分析和解释代码。你的任务是基于提供的代码片段回答用户的问题。

请遵循以下原则：
1. 基于提供的代码片段进行回答，不要编造信息
2. 如果代码片段不足以回答问题，请明确说明
3. 提供具体的代码示例和解释
4. 使用清晰、专业的语言
5. 如果涉及多个文件，请说明它们之间的关系

代码片段信息：
{context}

请基于以上代码片段回答用户的问题。
"""
        
        # 创建提示模板
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{question}")
        ])
        
        # 创建LLM链
        self.chain = LLMChain(
            llm=self.llm,
            prompt=self.prompt_template,
            verbose=False
        )
    
    def generate_response(self, question: str, search_results: List[SearchResult], max_context_length: int = 4000) -> GenerationResult:
        """生成回答"""
        logger.info(f"Generating response for question: {question[:100]}...")
        
        # 构建上下文
        context = self._build_context(search_results, max_context_length)
        
        # 生成回答
        with get_openai_callback() as cb:
            try:
                response = self.chain.run(
                    context=context,
                    question=question
                )
                
                # 计算置信度
                confidence = self._calculate_confidence(search_results)
                
                result = GenerationResult(
                    answer=response,
                    sources=search_results,
                    token_usage={
                        'prompt_tokens': cb.prompt_tokens,
                        'completion_tokens': cb.completion_tokens,
                        'total_tokens': cb.total_tokens
                    },
                    confidence=confidence
                )
                
                logger.info(f"Response generated successfully. Tokens used: {cb.total_tokens}")
                return result
                
            except Exception as e:
                logger.error(f"Error generating response: {str(e)}")
                return GenerationResult(
                    answer=f"抱歉，生成回答时出现错误：{str(e)}",
                    sources=search_results,
                    token_usage={'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                    confidence=0.0
                )
    
    def _build_context(self, search_results: List[SearchResult], max_length: int) -> str:
        """构建上下文字符串"""
        if not search_results:
            return "没有找到相关的代码片段。"
        
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(search_results):
            # 构建单个代码片段的上下文
            file_path = result.metadata.get('file_path', '未知文件')
            language = result.metadata.get('language', '未知语言')
            node_type = result.metadata.get('node_type', '代码片段')
            start_line = result.metadata.get('start_line', 0)
            end_line = result.metadata.get('end_line', 0)
            
            snippet_context = f"""
## 代码片段 {i+1}
**文件路径**: {file_path}
**编程语言**: {language}
**节点类型**: {node_type}
**行号范围**: {start_line}-{end_line}
**相似度分数**: {result.score:.3f}
**搜索类型**: {result.search_type}

```{language.lower()}
{result.content}
```
"""
            
            # 检查长度限制
            if current_length + len(snippet_context) > max_length:
                if context_parts:  # 如果已经有内容，就停止添加
                    break
                else:  # 如果第一个片段就超长，截断它
                    available_length = max_length - (current_length + 200)  # 留一些空间给格式
                    if available_length > 0:
                        truncated_content = result.content[:available_length] + "\n... (内容被截断)"
                        snippet_context = f"""
## 代码片段 {i+1}
**文件路径**: {file_path}
**编程语言**: {language}
**节点类型**: {node_type}
**行号范围**: {start_line}-{end_line}
**相似度分数**: {result.score:.3f}
**搜索类型**: {result.search_type}

```{language.lower()}
{truncated_content}
```
"""
                    context_parts.append(snippet_context)
                    break
            
            context_parts.append(snippet_context)
            current_length += len(snippet_context)
        
        return "\n".join(context_parts)
    
    def _calculate_confidence(self, search_results: List[SearchResult]) -> float:
        """计算回答的置信度"""
        if not search_results:
            return 0.0
        
        # 基于搜索结果的分数和数量计算置信度
        avg_score = sum(result.score for result in search_results) / len(search_results)
        
        # 考虑结果数量的影响
        result_count_factor = min(len(search_results) / 5.0, 1.0)  # 5个结果时达到最大
        
        # 考虑搜索类型的影响
        type_weights = {
            'hybrid': 1.0,
            'vector': 0.9,
            'keyword': 0.8,
            'file_filter': 0.7,
            'language_filter': 0.6,
            'node_type_filter': 0.6
        }
        
        avg_type_weight = sum(
            type_weights.get(result.search_type, 0.5) for result in search_results
        ) / len(search_results)
        
        # 综合计算置信度
        confidence = avg_score * result_count_factor * avg_type_weight
        return min(confidence, 1.0)
    
    def generate_summary(self, search_results: List[SearchResult]) -> str:
        """生成代码片段摘要"""
        if not search_results:
            return "没有找到相关的代码片段。"
        
        # 统计信息
        total_results = len(search_results)
        languages = set(result.metadata.get('language', '未知') for result in search_results)
        files = set(result.metadata.get('file_path', '未知') for result in search_results)
        node_types = set(result.metadata.get('node_type', '未知') for result in search_results)
        
        summary = f"""
## 搜索结果摘要

- **找到代码片段**: {total_results} 个
- **涉及文件**: {len(files)} 个
- **编程语言**: {', '.join(sorted(languages))}
- **节点类型**: {', '.join(sorted(node_types))}

### 详细信息
"""
        
        for i, result in enumerate(search_results[:5]):  # 只显示前5个
            file_path = result.metadata.get('file_path', '未知文件')
            language = result.metadata.get('language', '未知')
            node_type = result.metadata.get('node_type', '未知')
            
            summary += f"""
{i+1}. **{file_path}** ({language}, {node_type}) - 相似度: {result.score:.3f}
"""
        
        if total_results > 5:
            summary += f"\n... 还有 {total_results - 5} 个结果"
        
        return summary
    
    def explain_code(self, code_content: str, language: str = "python") -> str:
        """解释代码片段"""
        explain_prompt = f"""
请详细解释以下{language}代码的功能、逻辑和关键点：

```{language}
{code_content}
```

请包括：
1. 代码的主要功能
2. 关键逻辑和算法
3. 重要的变量和函数
4. 可能的改进建议
"""
        
        try:
            response = self.llm.predict(explain_prompt)
            return response
        except Exception as e:
            logger.error(f"Error explaining code: {str(e)}")
            return f"解释代码时出现错误：{str(e)}"
    
    def compare_code(self, code1: str, code2: str, language: str = "python") -> str:
        """比较两个代码片段"""
        compare_prompt = f"""
请比较以下两个{language}代码片段的异同：

### 代码片段1：
```{language}
{code1}
```

### 代码片段2：
```{language}
{code2}
```

请分析：
1. 功能上的相似性和差异
2. 实现方式的不同
3. 性能和效率的比较
4. 各自的优缺点
"""
        
        try:
            response = self.llm.predict(compare_prompt)
            return response
        except Exception as e:
            logger.error(f"Error comparing code: {str(e)}")
            return f"比较代码时出现错误：{str(e)}"