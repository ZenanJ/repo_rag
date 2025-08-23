"""智能代理API接口

提供代理工作流的HTTP API和命令行接口
"""

import asyncio
import logging
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from .agent_controller import AgentController, AgentInput, AgentOutput, LocatorStrategy
from .error_parser import ErrorLogParser
from .similarity_locator import SimilarityLocator
from .ast_analyzer import ASTAnalyzer
from .recursive_locator import RecursiveLocator
from ..search.vector_search import CodeSearchEngine
from ..config import RAGConfig

logger = logging.getLogger(__name__)

# API模型定义
class AgentRequest(BaseModel):
    """代理请求模型"""
    service_name: str = Field(..., description="报错服务名称")
    error_log: str = Field(..., description="错误日志内容")
    repository_path: str = Field(..., description="代码仓库路径")
    max_depth: int = Field(5, ge=1, le=10, description="最大递归深度")
    strategy: str = Field("hybrid", description="定位策略: similarity_only, ast_traversal, hybrid")
    confidence_threshold: float = Field(0.3, ge=0.0, le=1.0, description="置信度阈值")

class AgentResponse(BaseModel):
    """代理响应模型"""
    success: bool
    root_cause_file: Optional[str]
    root_cause_line: Optional[int]
    root_cause_function: Optional[str]
    confidence_score: float
    trace_path: list
    error_analysis: dict
    recommendations: list
    execution_time: float

class AgentStatus(BaseModel):
    """代理状态模型"""
    task_id: str
    status: str  # 'pending', 'running', 'completed', 'failed'
    progress: float
    message: str
    result: Optional[AgentResponse] = None

# 全局变量
agent_controller: Optional[AgentController] = None
task_status: Dict[str, AgentStatus] = {}

def initialize_agent(config: RAGConfig, search_engine: CodeSearchEngine):
    """初始化智能代理"""
    global agent_controller
    
    try:
        # 创建组件
        error_parser = ErrorLogParser()
        similarity_locator = SimilarityLocator(search_engine)
        ast_analyzer = ASTAnalyzer()
        recursive_locator = RecursiveLocator(ast_analyzer, similarity_locator)
        
        # 创建代理控制器
        agent_controller = AgentController(
            error_parser=error_parser,
            similarity_locator=similarity_locator,
            ast_analyzer=ast_analyzer,
            recursive_locator=recursive_locator
        )
        
        logger.info("智能代理初始化成功")
        
    except Exception as e:
        logger.error(f"智能代理初始化失败: {e}")
        raise

# 创建API路由
router = APIRouter(prefix="/agent", tags=["智能代理"])

@router.post("/locate", response_model=AgentResponse)
async def locate_problem(request: AgentRequest):
    """同步问题定位接口"""
    if not agent_controller:
        raise HTTPException(status_code=500, detail="智能代理未初始化")
    
    try:
        import time
        start_time = time.time()
        
        # 转换策略
        strategy_map = {
            "similarity_only": LocatorStrategy.SIMILARITY_ONLY,
            "ast_traversal": LocatorStrategy.AST_TRAVERSAL,
            "hybrid": LocatorStrategy.HYBRID
        }
        
        strategy = strategy_map.get(request.strategy, LocatorStrategy.HYBRID)
        
        # 创建代理输入
        agent_input = AgentInput(
            service_name=request.service_name,
            error_log=request.error_log,
            repository_path=request.repository_path,
            max_depth=request.max_depth,
            strategy=strategy
        )
        
        # 设置置信度阈值
        agent_controller.similarity_locator.set_confidence_threshold(
            request.confidence_threshold
        )
        
        # 执行定位
        result = await agent_controller.locate_problem(agent_input)
        
        execution_time = time.time() - start_time
        
        return AgentResponse(
            success=result.success,
            root_cause_file=result.root_cause_file,
            root_cause_line=result.root_cause_line,
            root_cause_function=result.root_cause_function,
            confidence_score=result.confidence_score,
            trace_path=result.trace_path,
            error_analysis=result.error_analysis,
            recommendations=result.recommendations,
            execution_time=execution_time
        )
        
    except Exception as e:
        logger.error(f"问题定位失败: {e}")
        raise HTTPException(status_code=500, detail=f"问题定位失败: {str(e)}")

@router.post("/locate-async", response_model=dict)
async def locate_problem_async(request: AgentRequest, background_tasks: BackgroundTasks):
    """异步问题定位接口"""
    if not agent_controller:
        raise HTTPException(status_code=500, detail="智能代理未初始化")
    
    import uuid
    task_id = str(uuid.uuid4())
    
    # 初始化任务状态
    task_status[task_id] = AgentStatus(
        task_id=task_id,
        status="pending",
        progress=0.0,
        message="任务已创建，等待执行"
    )
    
    # 添加后台任务
    background_tasks.add_task(
        _execute_async_location, task_id, request
    )
    
    return {"task_id": task_id, "message": "任务已提交，请使用task_id查询状态"}

@router.get("/status/{task_id}", response_model=AgentStatus)
async def get_task_status(task_id: str):
    """获取任务状态"""
    if task_id not in task_status:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    return task_status[task_id]

@router.delete("/status/{task_id}")
async def delete_task_status(task_id: str):
    """删除任务状态"""
    if task_id in task_status:
        del task_status[task_id]
        return {"message": "任务状态已删除"}
    else:
        raise HTTPException(status_code=404, detail="任务不存在")

@router.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "agent_initialized": agent_controller is not None,
        "active_tasks": len(task_status)
    }

async def _execute_async_location(task_id: str, request: AgentRequest):
    """执行异步定位任务"""
    try:
        import time
        
        # 更新状态
        task_status[task_id].status = "running"
        task_status[task_id].progress = 0.1
        task_status[task_id].message = "开始解析错误日志"
        
        start_time = time.time()
        
        # 转换策略
        strategy_map = {
            "similarity_only": LocatorStrategy.SIMILARITY_ONLY,
            "ast_traversal": LocatorStrategy.AST_TRAVERSAL,
            "hybrid": LocatorStrategy.HYBRID
        }
        
        strategy = strategy_map.get(request.strategy, LocatorStrategy.HYBRID)
        
        # 创建代理输入
        agent_input = AgentInput(
            service_name=request.service_name,
            error_log=request.error_log,
            repository_path=request.repository_path,
            max_depth=request.max_depth,
            strategy=strategy
        )
        
        # 设置置信度阈值
        agent_controller.similarity_locator.set_confidence_threshold(
            request.confidence_threshold
        )
        
        # 更新进度
        task_status[task_id].progress = 0.3
        task_status[task_id].message = "执行相似度检索"
        
        # 执行定位
        result = await agent_controller.locate_problem(agent_input)
        
        execution_time = time.time() - start_time
        
        # 创建响应
        response = AgentResponse(
            success=result.success,
            root_cause_file=result.root_cause_file,
            root_cause_line=result.root_cause_line,
            root_cause_function=result.root_cause_function,
            confidence_score=result.confidence_score,
            trace_path=result.trace_path,
            error_analysis=result.error_analysis,
            recommendations=result.recommendations,
            execution_time=execution_time
        )
        
        # 更新最终状态
        task_status[task_id].status = "completed"
        task_status[task_id].progress = 1.0
        task_status[task_id].message = "定位完成"
        task_status[task_id].result = response
        
    except Exception as e:
        logger.error(f"异步定位任务失败: {e}")
        task_status[task_id].status = "failed"
        task_status[task_id].progress = 0.0
        task_status[task_id].message = f"定位失败: {str(e)}"

# 命令行接口
class AgentCLI:
    """智能代理命令行接口"""
    
    def __init__(self, config: RAGConfig, search_engine: CodeSearchEngine):
        self.config = config
        self.search_engine = search_engine
        self.agent_controller = None
        self._initialize_agent()
    
    def _initialize_agent(self):
        """初始化代理"""
        try:
            error_parser = ErrorLogParser()
            similarity_locator = SimilarityLocator(self.search_engine)
            ast_analyzer = ASTAnalyzer()
            recursive_locator = RecursiveLocator(ast_analyzer, similarity_locator)
            
            self.agent_controller = AgentController(
                error_parser=error_parser,
                similarity_locator=similarity_locator,
                ast_analyzer=ast_analyzer,
                recursive_locator=recursive_locator
            )
            
            logger.info("CLI智能代理初始化成功")
            
        except Exception as e:
            logger.error(f"CLI智能代理初始化失败: {e}")
            raise
    
    async def locate_from_file(self, error_log_file: str, service_name: str,
                             repository_path: str, **kwargs) -> AgentOutput:
        """从文件读取错误日志并定位"""
        try:
            with open(error_log_file, 'r', encoding='utf-8') as f:
                error_log = f.read()
            
            return await self.locate(
                error_log=error_log,
                service_name=service_name,
                repository_path=repository_path,
                **kwargs
            )
            
        except Exception as e:
            logger.error(f"从文件定位失败: {e}")
            raise
    
    async def locate(self, error_log: str, service_name: str,
                   repository_path: str, max_depth: int = 5,
                   strategy: str = "hybrid", confidence_threshold: float = 0.3) -> AgentOutput:
        """执行问题定位"""
        if not self.agent_controller:
            raise RuntimeError("代理控制器未初始化")
        
        # 转换策略
        strategy_map = {
            "similarity_only": LocatorStrategy.SIMILARITY_ONLY,
            "ast_traversal": LocatorStrategy.AST_TRAVERSAL,
            "hybrid": LocatorStrategy.HYBRID
        }
        
        strategy_enum = strategy_map.get(strategy, LocatorStrategy.HYBRID)
        
        # 创建代理输入
        agent_input = AgentInput(
            service_name=service_name,
            error_log=error_log,
            repository_path=repository_path,
            max_depth=max_depth,
            strategy=strategy_enum
        )
        
        # 设置置信度阈值
        self.agent_controller.similarity_locator.set_confidence_threshold(
            confidence_threshold
        )
        
        # 执行定位
        return await self.agent_controller.locate_problem(agent_input)
    
    def print_result(self, result: AgentOutput):
        """打印定位结果"""
        print("\n" + "="*60)
        print("智能代理问题定位结果")
        print("="*60)
        
        if result.success:
            print(f"✅ 定位成功 (置信度: {result.confidence_score:.2f})")
            print(f"📁 问题文件: {result.root_cause_file}")
            print(f"📍 问题行号: {result.root_cause_line}")
            print(f"🔧 问题函数: {result.root_cause_function}")
            
            print("\n🔍 追踪路径:")
            for i, step in enumerate(result.trace_path, 1):
                print(f"  {i}. {step.get('reason', 'N/A')}")
                if 'node' in step:
                    node = step['node']
                    print(f"     文件: {node.get('file_path', 'N/A')}")
                    print(f"     函数: {node.get('name', 'N/A')}")
                    print(f"     行号: {node.get('line_number', 'N/A')}")
            
            print("\n💡 修复建议:")
            for i, rec in enumerate(result.recommendations, 1):
                print(f"  {i}. {rec}")
        else:
            print("❌ 定位失败")
            print(f"错误信息: {result.error_analysis.get('failure_reason', 'Unknown')}")
        
        print("\n📊 错误分析:")
        for key, value in result.error_analysis.items():
            print(f"  {key}: {value}")
        
        print("="*60)

def add_agent_arguments(parser):
    """添加代理相关的命令行参数"""
    agent_group = parser.add_argument_group('智能代理选项')
    
    agent_group.add_argument(
        '--locate-problem', action='store_true',
        help='启用智能问题定位'
    )
    
    agent_group.add_argument(
        '--error-log', type=str,
        help='错误日志内容或文件路径'
    )
    
    agent_group.add_argument(
        '--service-name', type=str,
        help='报错服务名称'
    )
    
    agent_group.add_argument(
        '--max-depth', type=int, default=5,
        help='最大递归深度 (默认: 5)'
    )
    
    agent_group.add_argument(
        '--strategy', type=str, default='hybrid',
        choices=['similarity_only', 'ast_traversal', 'hybrid'],
        help='定位策略 (默认: hybrid)'
    )
    
    agent_group.add_argument(
        '--confidence-threshold', type=float, default=0.3,
        help='置信度阈值 (默认: 0.3)'
    )