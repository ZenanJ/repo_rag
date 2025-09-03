from typing import Dict, Any, Optional
import logging
import os
from .error_analysis_workflow import ErrorAnalysisWorkflow, ErrorAnalysisWorkflowFactory

logger = logging.getLogger(__name__)


class WorkflowInterface:
    """智能错误分析工作流的统一接口"""
    
    def __init__(self, config: Dict[str, Any] = None):
        """初始化工作流接口
        
        Args:
            config: 配置字典，可包含以下参数：
                - openai_api_key: OpenAI API密钥
                - model_name: 模型名称（默认gpt-4）
                - max_iterations: 最大迭代次数（默认10）
        """
        self.config = config or {}
        self.workflow = None
        self._initialize_workflow()
    
    def _initialize_workflow(self):
        """初始化工作流"""
        try:
            # 从环境变量或配置中获取API密钥
            api_key = self.config.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
            model_name = self.config.get("model_name") or os.getenv("OPENAI_MODEL")
            max_iterations = self.config.get("max_iterations", 10) or os.getenv("MAX_ITERATIONS")
            url = self.config.get("url") or os.getenv("OPENAI_API_BASE")
            
            if not api_key:
                logger.warning("未找到OpenAI API密钥，请设置环境变量OPENAI_API_KEY或在配置中提供")
            
            workflow_config = {
                "openai_api_key": api_key,
                "model_name": model_name,
                "max_iterations": int(max_iterations),
                "url": url
            }
            
            self.workflow = ErrorAnalysisWorkflowFactory.create_workflow(workflow_config)
            logger.info("错误分析工作流初始化成功")
            
        except Exception as e:
            logger.error(f"工作流初始化失败: {e}")
            raise
    
    def analyze_error(self, file_path: str, line_number: int, error_log: str) -> Dict[str, Any]:
        """分析错误的主要接口
        
        Args:
            file_path: 出错的文件路径
            line_number: 出错的行号
            error_log: 错误日志内容
            
        Returns:
            分析结果字典，包含以下字段：
            - success: 是否成功
            - analysis_result: 分析结果文本
            - error: 错误信息（如果失败）
            - file_path: 文件路径
            - line_number: 行号
            - error_log: 错误日志
            - chat_history: 对话历史
        """
        if not self.workflow:
            return {
                "success": False,
                "error": "工作流未初始化",
                "file_path": file_path,
                "line_number": line_number,
                "error_log": error_log
            }
        
        logger.info(f"开始分析错误: {file_path}:{line_number}")
        
        try:
            result = self.workflow.analyze_error(file_path, line_number, error_log)
            
            if result["success"]:
                logger.info("错误分析完成")
            else:
                logger.error(f"错误分析失败: {result.get('error')}")
            
            return result
            
        except Exception as e:
            logger.error(f"分析过程中出现异常: {e}")
            return {
                "success": False,
                "error": f"分析过程中出现异常: {str(e)}",
                "file_path": file_path,
                "line_number": line_number,
                "error_log": error_log
            }
    
    def continue_analysis(self, additional_context: str) -> Dict[str, Any]:
        """继续分析，添加额外上下文
        
        Args:
            additional_context: 额外的上下文信息或问题
            
        Returns:
            继续分析的结果
        """
        if not self.workflow:
            return {
                "success": False,
                "error": "工作流未初始化"
            }
        
        logger.info("继续分析，添加额外上下文")
        
        try:
            return self.workflow.continue_analysis(additional_context)
        except Exception as e:
            logger.error(f"继续分析时出现异常: {e}")
            return {
                "success": False,
                "error": f"继续分析时出现异常: {str(e)}"
            }
    
    def get_analysis_report(self) -> Dict[str, Any]:
        """获取完整的分析报告
        
        Returns:
            包含完整分析报告的字典
        """
        if not self.workflow:
            return {
                "success": False,
                "error": "工作流未初始化"
            }
        
        try:
            report = self.workflow.export_analysis_report()
            return {
                "success": True,
                "report": report
            }
        except Exception as e:
            logger.error(f"生成分析报告时出现异常: {e}")
            return {
                "success": False,
                "error": f"生成分析报告时出现异常: {str(e)}"
            }
    
    def reset_workflow(self):
        """重置工作流，清除所有历史记录"""
        if self.workflow:
            self.workflow.clear_memory()
            logger.info("工作流已重置")
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """获取工作流状态
        
        Returns:
            工作流状态信息
        """
        return {
            "initialized": self.workflow is not None,
            "config": {
                "model_name": self.config.get("model_name", "gpt-4"),
                "has_api_key": bool(self.config.get("openai_api_key") or os.getenv("OPENAI_API_KEY"))
            },
            "memory_size": len(self.workflow.get_analysis_history()) if self.workflow else 0
        }


# 便捷函数
def analyze_error_simple(file_path: str, line_number: int, error_log: str, 
                         config: Dict[str, Any] = None) -> Dict[str, Any]:
    """简单的错误分析函数，适用于一次性分析
    
    Args:
        file_path: 出错的文件路径
        line_number: 出错的行号
        error_log: 错误日志内容
        config: 可选的配置字典
        
    Returns:
        分析结果
    """
    interface = WorkflowInterface(config)
    print(f"准备就绪： {interface.get_workflow_status()}")
    return interface.analyze_error(file_path, line_number, error_log)


# 全局工作流实例（单例模式）
_global_workflow_interface = None


def get_global_workflow_interface(config: Dict[str, Any] = None) -> WorkflowInterface:
    """获取全局工作流接口实例
    
    Args:
        config: 配置字典（仅在首次调用时使用）
        
    Returns:
        WorkflowInterface实例
    """
    global _global_workflow_interface
    
    if _global_workflow_interface is None:
        _global_workflow_interface = WorkflowInterface(config)
    
    return _global_workflow_interface


def reset_global_workflow():
    """重置全局工作流实例"""
    global _global_workflow_interface
    
    if _global_workflow_interface:
        _global_workflow_interface.reset_workflow()
        _global_workflow_interface = None