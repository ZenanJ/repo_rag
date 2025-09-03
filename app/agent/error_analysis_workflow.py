from typing import Dict, Any, List, Optional
from langchain.agents import create_react_agent, AgentExecutor, create_openai_functions_agent
from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain import hub
import logging
import json

from .langchain_tools import LANGCHAIN_TOOLS
from ..storage.code_query_functions import get_code_by_file_and_line

logger = logging.getLogger(__name__)


class ErrorAnalysisWorkflow:
    """基于LangChain的智能错误分析工作流"""
    
    def __init__(self, openai_api_key: str = None, model_name: str = "gpt-4", max_iterations: int = 10, url: str = None):
        """初始化工作流
    
        Args:
            openai_api_key: OpenAI API密钥
            model_name: 使用的模型名称
        """
        self.llm = ChatOpenAI(
            api_key=openai_api_key,
            model=model_name,
            temperature=0.1,
            base_url=url
        )
    
        # 创建记忆模块
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
    
        # 创建提示模板

        system_prompt = self._get_system_prompt()
        if not system_prompt:
            raise ValueError("System prompt cannot be None or empty.")


        self.prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            # MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        # 创建代理
        self.agent = create_openai_functions_agent(
            llm=self.llm,
            tools=LANGCHAIN_TOOLS,
            prompt=self.prompt
        )
    
        # 创建代理执行器
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=LANGCHAIN_TOOLS,
            # memory=self.memory,
            verbose=True,  # 禁用verbose模式避免StdOutCallbackHandler错误
            max_iterations=max_iterations
        )

    def _get_system_prompt(self) -> str:
        """获取系统提示"""
        return f"""
你是一个智能代码错误分析专家。你的任务是根据提供的错误日志和代码块，分析并找出根本错误原因。

【核心工作流程】：
1. **分析判断阶段**：仔细分析提供的代码块和错误日志，判断当前信息是否足够定位错误原因
   - 如果当前代码块包含足够信息来解释错误原因 → 直接进行错误分析并给出解决方案
   - 如果当前代码块信息不足，需要查看被调用的函数或方法 → 进入下探阶段

2. **下探分析阶段**：当需要获取更多代码信息时
   - 识别代码中调用的关键函数或方法
   - 使用 downstream_code_analysis 工具获取下游代码块
   - 参数格式：{{"import_path": "模块路径", "method_name": "方法名"}}
   - 获取下游代码后，重新回到分析判断阶段

3. **循环迭代**：重复上述步骤，直到找到根本原因或达到合理的分析深度

【工具使用说明】：
- downstream_code_analysis: 根据import路径和方法名查询下游代码依赖
  * import_path: 例如 "application/user/service", "content_update_daemon/main"
  * method_name: 例如 "CreateUser", "Schedule", "ProcessData"
- code_by_qualified_name: 根据限定名查询代码（备用工具）

【分析要求】：
- 首先基于已有信息进行分析，明确说明是否需要更多代码信息
- 如果需要下探，明确说明需要查看哪个函数/方法的实现
- 深入分析代码逻辑和错误日志的关联性
- 识别根本原因（逻辑错误、数据问题、依赖问题等）
- 提供具体的修复建议

【输出格式】：
请按以下格式组织你的分析：

**第一步：初步分析**
[基于当前代码块和错误日志的初步分析]

**第二步：判断是否需要更多信息**
[说明当前信息是否足够，如果不够，说明需要查看哪些函数/方法]

**第三步：深度分析**（如果需要下探）
[调用工具获取更多代码后的深度分析]

**第四步：结论和建议**
[最终的错误原因分析和修复建议]

请始终保持专业和详细的分析。
"""

    def analyze_error(self, file_path: str, line_number: int, error_log: str) -> Dict[str, Any]:
        """分析错误的主要入口点
        
        Args:
            file_path: 出错的文件路径
            line_number: 出错的行号
            error_log: 错误日志
            
        Returns:
            包含分析结果的字典
        """
        try:
#             # 构建分析请求
#             analysis_request = f"""
#             从下面的信息中提取参数并用code_by_file_line工具调用方法
# 文件路径: {file_path}
# 错误行号: {line_number}
# 错误日志:
# {error_log}
# """         
            # 定位外层代码块
            outer_code = get_code_by_file_and_line(file_path, line_number)
            print(f"外层代码: {outer_code}")
            # 构建分析请求
            analysis_request = f"""
            请结合代码信息分析问题原因, 如果有需要请调用工具获取更多信息，包括被调用函数的代码块
            这是我收集到的错误日志: {error_log},
            下面是出错的代码:
{outer_code}
            """
            # 执行分析
            logger.info(f"开始执行分析请求: {analysis_request}")
            try:
                # 创建代理并执行
                result = self.agent_executor.invoke({"input": analysis_request})
                print(f"Agent executor 返回结果: {result}")
                logger.info(f"Agent executor 返回结果类型: {type(result)}")
                logger.info(f"Agent executor 返回结果: {result}")
            except Exception as invoke_error:
                logger.error(f"Agent executor invoke 失败: {invoke_error}")
                raise
            
            # 检查结果是否有效
            if result is None:
                raise ValueError("Agent executor returned None result")
            
            if not isinstance(result, dict):
                raise ValueError(f"Agent executor returned invalid result type: {type(result)}")
            
            if "output" not in result:
                raise ValueError(f"Agent executor result missing 'output' key. Available keys: {list(result.keys())}")
            
            # 获取分析结果并清空记忆
            chat_history = self.memory.chat_memory.messages
            self.memory.clear()
            
            return {
                "success": True,
                "analysis_result": result["output"],
                "chat_history": chat_history,
                "file_path": file_path,
                "line_number": line_number,
                "error_log": error_log
            }
            
        except Exception as e:
            logger.error(f"错误分析失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "file_path": file_path,
                "line_number": line_number,
                "error_log": error_log
            }
    
    def continue_analysis(self, additional_context: str) -> Dict[str, Any]:
        """继续分析，添加额外上下文
        
        Args:
            additional_context: 额外的上下文信息
            
        Returns:
            包含分析结果的字典
        """
        try:
            result = self.agent_executor.invoke({"input": additional_context})
            
            return {
                "success": True,
                "analysis_result": result["output"],
                "chat_history": self.memory.chat_memory.messages
            }
            
        except Exception as e:
            logger.error(f"继续分析失败: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_analysis_history(self) -> List[BaseMessage]:
        """获取分析历史
        
        Returns:
            消息历史列表
        """
        return self.memory.chat_memory.messages
    
    def clear_memory(self):
        """清除记忆"""
        self.memory.clear()
    
    def export_analysis_report(self) -> Dict[str, Any]:
        """导出分析报告
        
        Returns:
            包含完整分析报告的字典
        """
        messages = self.get_analysis_history()
        
        report = {
            "timestamp": None,
            "conversation_summary": [],
            "tools_used": [],
            "final_conclusion": None
        }
        
        # 解析消息历史
        for message in messages:
            if isinstance(message, HumanMessage):
                report["conversation_summary"].append({
                    "type": "human",
                    "content": message.content
                })
            elif isinstance(message, AIMessage):
                report["conversation_summary"].append({
                    "type": "ai",
                    "content": message.content
                })
                
                # 提取最后的AI回复作为最终结论
                report["final_conclusion"] = message.content
        
        return report


class ErrorAnalysisWorkflowFactory:
    """错误分析工作流工厂类"""
    
    @staticmethod
    def create_workflow(config: Dict[str, Any] = None) -> ErrorAnalysisWorkflow:
        """创建错误分析工作流实例
        
        Args:
            config: 配置字典，可包含 openai_api_key, model_name 等
            
        Returns:
            ErrorAnalysisWorkflow实例
        """
        config = config or {}
        
        return ErrorAnalysisWorkflow(
            openai_api_key=config.get("openai_api_key"),
            model_name=config.get("model_name", "gpt-4"),
            max_iterations=config.get("max_iterations", 10),
            url=config.get("url")
        )