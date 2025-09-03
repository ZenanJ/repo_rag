# Main entry point for the Code Repository RAG system
import os
import sys
from typing import List, Dict, Any, Optional
from pathlib import Path

import os
from dotenv import load_dotenv

# 首先加载环境变量
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(dotenv_path=env_path)

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.config import config
from app.data.data_loader import CodeRepositoryLoader
from app.data.code_parser import TreeSitterParser
from app.data.preprocessor import CodePreprocessor
from app.indexing.index import CodeIndex
from app.data.git_utils import GitRepositoryManager
from app.data.microservice_index_status import MicroserviceIndexStatus
from app.storage.postgresql_storage import PostgreSQLStorage
from app.utils.logger import get_logger
# from app.agent.agent_api import AgentCLI, add_agent_arguments

logger = get_logger(__name__)

class CodeRAGSystem:
    """代码仓库RAG系统主类"""
    
    def __init__(self, repo_path: str = None, git_url: str = None, branch: str = "master"):
        """初始化RAG系统
        
        Args:
            repo_path: 本地仓库路径
            git_url: Git仓库URL（如果提供，将克隆或更新仓库）
            branch: Git分支名称
        """
        self.git_manager = GitRepositoryManager()
        self.git_url = git_url
        self.branch = branch
        self.microservices = {}
        self.last_commit_hash = None

        # 环境变量已在模块级别加载
        
        # 确定仓库路径
        if git_url:
            logger.info(f"从Git URL初始化: {git_url}")
            self.repo_path, is_new_clone = self.git_manager.clone_or_update_repository(git_url, branch)
            self.repo_path = Path(self.repo_path)
            
            # 检测微服务
            self.microservices = self.git_manager.detect_microservices(str(self.repo_path))
            
            # 获取当前提交哈希
            changes = self.git_manager.get_repository_changes(str(self.repo_path))
            self.last_commit_hash = changes.get('latest_commit')
            
        elif repo_path:
            self.repo_path = Path(repo_path)
            logger.info(f"从本地路径初始化: {repo_path}")
        else:
            raise ValueError("必须提供 repo_path 或 git_url 参数")
        
        # 初始化组件
        self.loader = CodeRepositoryLoader()
        self.parser = TreeSitterParser()
        self.preprocessor = CodePreprocessor()
        self.indexer = CodeIndex()
        
        # 初始化PostgreSQL存储
        self.postgresql_storage = PostgreSQLStorage()
        
        # 初始化微服务索引状态管理器
        self.index_status = MicroserviceIndexStatus()
        
        # 初始化智能代理（延迟初始化）
        self.agent_cli = None

        logger.info(f"RAG系统初始化完成: {self.repo_path}")
        if self.microservices:
            logger.info(f"检测到 {len(self.microservices)} 个微服务")
        
    def get_git_version(self) -> Optional[str]:
        """获取Git版本号"""
        if self.git_manager and self.repo_path:
            try:
                changes = self.git_manager.get_repository_changes(str(self.repo_path))
                return changes.get('latest_commit')
            except Exception as e:
                logger.warning(f"Failed to get git version: {e}")
                return None
        return None
    
    def _identify_microservice(self, file_path: str, relative_path: str) -> str:
        """基于pipeline.yaml文件识别微服务名称"""
        # 如果已经检测到微服务，尝试匹配
        for service_name, service_info in self.microservices.items():
            service_path = service_info['path']
            if file_path.startswith(service_path):
                return service_name
        
        # 基于pipeline.yaml文件识别微服务
        # 向上查找目录，寻找包含pipeline.yaml文件的最外层目录
        current_dir = os.path.dirname(file_path)
        microservice_root = None
        
        while current_dir and current_dir != self.repo_path:
            # 查找当前目录下的pipeline.yaml文件
            for filename in os.listdir(current_dir):
                if filename.lower().endswith(('.yml', '.yaml')) and 'pipeline' in filename.lower():
                    # 找到包含pipeline.yaml的目录，记录为微服务根目录
                    microservice_root = current_dir
                    break
            
            # 向上一级目录查找
            parent_dir = os.path.dirname(current_dir)
            if parent_dir == current_dir:  # 已到根目录
                break
            current_dir = parent_dir
        
        # 如果找到了微服务根目录，从pipeline.yaml中提取服务名称
        if microservice_root:
            for filename in os.listdir(microservice_root):
                if filename.lower().endswith(('.yml', '.yaml')) and 'pipeline' in filename.lower():
                    pipeline_path = os.path.join(microservice_root, filename)
                    from app.data.code_parser import extract_server_name_from_yaml
                    service_name = extract_server_name_from_yaml(pipeline_path)
                    if service_name:
                        # 记录微服务信息
                        if service_name not in self.microservices:
                            self.microservices[service_name] = {'path': microservice_root}
                        return service_name
                    # 若pipeline.yaml文件里没有server字段，则判定为非微服务
                    # else:
                    #     # 如果无法从yaml中提取服务名，使用目录名
                    #     service_name = os.path.basename(microservice_root)
                    #     if service_name not in self.microservices:
                    #         self.microservices[service_name] = {'path': microservice_root}
                    #     return service_name
        
        # 如果没有找到pipeline.yaml，使用路径推断
        # path_parts = relative_path.split(os.sep)
        # if len(path_parts) >= 2:
        #     return path_parts[0]
        
        # 默认分组
        return None
    
    def build_knowledge_base(self, force_rebuild: bool = False, max_workers: int = None) -> Dict[str, Any]:
        """构建知识库"""
        logger.info("Starting knowledge base construction...")
        
        try:
            # 1. 加载代码文件
            logger.info("Loading code files...")
            code_files = self.loader.load_repository(self.repo_path)
            logger.info(f"Loaded {len(code_files)} code files")
            
            # 2. 按微服务维度并发流式解析和索引构建
            logger.info("Starting microservice-based parsing and indexing...")
            all_nodes = []
            all_chunks = []
            
            from collections import defaultdict
            
            # 按微服务分组文件
            def group_files_by_microservice(files):
                """按微服务分组文件"""
                microservice_groups = defaultdict(list)
                
                for file_info in files:
                    file_path = file_info['path']
                    relative_path = file_info['relative_path']
                    
                    # 尝试从路径中识别微服务名称
                    service_name = self._identify_microservice(file_path, relative_path)
                    if service_name is None:
                        continue
                    # 添加pipeline.yaml所在文件夹路径到服务名称的映射
                    if self.index_status.use_database:
                        # 获取微服务根目录路径（pipeline.yaml所在的文件夹）
                        microservice_root = self.microservices.get(service_name, {}).get('path')
                        if microservice_root:
                            self.index_status.db_manager.add_file_service_mapping(microservice_root, service_name)
                    # 记录文件到微服务的映射
                    microservice_groups[service_name].append(file_info)
                
                return dict(microservice_groups)
            
            # 分组文件
            microservice_groups = group_files_by_microservice(code_files)
            logger.info(f"Identified {len(microservice_groups)} microservices: {list(microservice_groups.keys())}")
            
            def process_microservice_sync(service_name, service_files):
                """同步处理单个微服务"""
                logger.info(f"Processing microservice '{service_name}' with {len(service_files)} files")
                
                # 检查是否已经完成索引构建（除非强制重建）
                if not force_rebuild:
                    service_status = self.index_status.get_status(service_name)
                    if service_status and service_status.get('status') == 'completed':
                        logger.info(f"Microservice '{service_name}' already indexed, skipping...")
                        return [], []  # 返回空的节点和块列表
                    # TODO: 清除building中的旧数据
                    # elif service_status and service_status.get('status') == 'building' 
                # 记录开始状态
                git_version = self.get_git_version()
                self.index_status.mark_microservice_started(service_name, len(service_files), git_version)
                
                try:
                    logger.info(f"{service_name}: Starting file-by-file processing of {len(service_files)} files")
                    
                    total_nodes_count = 0
                    total_chunks_count = 0
                    
                    # 逐个文件处理，避免内存峰值
                    for i, file_info in enumerate(service_files, 1):
                        file_path = file_info['path']
                        logger.info(f"{service_name}: Processing file {i}/{len(service_files)}: {file_path}")
                        
                        try:
                            # 解析单个文件
                            file_nodes = self.parser.parse_file(file_path)
                            
                            if not file_nodes:
                                continue
                                
                            # 设置微服务名称
                            for node in file_nodes:
                                node.microservice_name = service_name
                            
                            # 预处理和切分单个文件的节点
                            file_chunks = self.preprocessor.chunk_code_nodes(file_nodes, False)
                            
                            # 立即索引，避免累积
                            if file_chunks:
                                # 将代码块插入到PostgreSQL数据库
                                if self.index_status.use_database:
                                    # 更新chunk的metadata，添加微服务名称
                                    for chunk in file_chunks:
                                        chunk.metadata['microservice_name'] = service_name
                                        chunk.metadata['file_path'] = file_path
                                    
                                    # 直接使用PostgreSQL存储
                                    success = self.postgresql_storage.store_chunks(file_chunks)
                                    if not success:
                                        logger.error(f"Failed to store chunks for file {file_path}")
                                total_chunks_count += len(file_chunks)
                                logger.info(f"{service_name}: File {i} processed - {len(file_nodes)} nodes, {len(file_chunks)} chunks")
                            
                            # 只保存节点数量统计，不保存实际节点数据
                            total_nodes_count += len(file_nodes)
                            
                            # 清理内存
                            del file_nodes, file_chunks
                            import gc
                            gc.collect()
                            
                        except Exception as file_error:
                            logger.warning(f"{service_name}: Failed to process file {file_path}: {file_error}")
                            continue
                    
                    # 记录完成状态
                    self.index_status.mark_microservice_completed(service_name, total_nodes_count, total_chunks_count, git_version)
                    logger.info(f"Microservice '{service_name}' completed: {total_nodes_count} nodes, {total_chunks_count} chunks")
                    return [], []  # 返回空列表避免内存问题
                    
                except Exception as e:
                    # 记录失败状态
                    error_msg = str(e)
                    self.index_status.mark_microservice_failed(service_name, error_msg, git_version)
                    logger.error(f"Microservice '{service_name}' failed: {error_msg}")
                    raise
            
            def process_all_microservices():
                """顺序处理所有微服务"""
                
                # 顺序处理每个微服务
                for service_name, service_files in microservice_groups.items():
                    try:
                        _, _ = process_microservice_sync(service_name, service_files)
                    except Exception as e:
                        # 记录错误但继续处理下一个微服务
                        logger.error(f"Failed to process microservice '{service_name}': {e}")
                        continue
                
                return [], []
            
            # 运行同步处理
            all_nodes, all_chunks = process_all_microservices()
            
            # 从index_status获取总体统计信息
            total_nodes = sum(status['nodes_count'] for status in self.index_status.microservice_status.values() if status['status'] == 'completed')
            total_chunks = sum(status['chunks_count'] for status in self.index_status.microservice_status.values() if status['status'] == 'completed')
            logger.info(f"Microservice-based processing completed: {total_nodes} nodes, {total_chunks} chunks")
            
            # 3. 建立方法调用关系
            logger.info("Building method call relationships...")
            self._build_method_relationships(all_nodes)
            
            # 4. 构建其他索引（关键词索引等）
            logger.info("Building additional search indexes...")
            self.search_engine.finalize_index()
            
            # 4. 获取统计信息
            stats = self.search_engine.get_stats()
            
            # 5. 显示索引状态摘要
            self.index_status.print_status_summary()
            
            logger.info("Knowledge base construction completed successfully")
            return {
                'status': 'success',
                'files_processed': len(code_files),
                'nodes_parsed': len(all_nodes),
                'chunks_generated': len(all_chunks),
                'stats': stats,
                'microservices': len(self.microservices),
                'latest_commit': self.last_commit_hash,
                'index_status': self.index_status.get_status()
            }
            
        except Exception as e:
            logger.error(f"Error building knowledge base: {str(e)}")
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def search(self, query: str, search_type: str = "hybrid", top_k: int = None) -> List[Dict[str, Any]]:
        """搜索代码"""
        logger.info(f"Searching for: {query} (type: {search_type})")
        
        try:
            results = self.search_engine.search(query, search_type, top_k)
            
            # 转换为字典格式
            search_results = []
            for result in results:
                search_results.append({
                    'content': result.content,
                    'metadata': result.metadata,
                    'score': result.score,
                    'chunk_id': result.chunk_id,
                    'search_type': result.search_type
                })
            
            logger.info(f"Found {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
            return []
    
    def ask(self, question: str, search_type: str = "hybrid", top_k: int = None) -> Dict[str, Any]:
        """问答接口"""
        logger.info(f"Processing question: {question[:100]}...")
        
        try:
            # 1. 搜索相关代码
            search_results = self.search_engine.search(question, search_type, top_k)
            
            if not search_results:
                return {
                    'answer': '抱歉，没有找到相关的代码片段来回答您的问题。',
                    'sources': [],
                    'confidence': 0.0,
                    'token_usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
                }
            
            # 2. 生成回答
            generation_result = self.response_generator.generate_response(
                question, search_results
            )
            
            return {
                'answer': generation_result.answer,
                'sources': [{
                    'content': result.content,
                    'metadata': result.metadata,
                    'score': result.score,
                    'chunk_id': result.chunk_id,
                    'search_type': result.search_type
                } for result in generation_result.sources],
                'confidence': generation_result.confidence,
                'token_usage': generation_result.token_usage
            }
            
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            return {
                'answer': f'处理问题时出现错误：{str(e)}',
                'sources': [],
                'confidence': 0.0,
                'token_usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
            }
    
    def search_by_file(self, file_path: str, top_k: int = None) -> List[Dict[str, Any]]:
        """按文件搜索"""
        try:
            results = self.search_engine.search_by_file(file_path, top_k)
            return [{
                'content': result.content,
                'metadata': result.metadata,
                'score': result.score,
                'chunk_id': result.chunk_id,
                'search_type': result.search_type
            } for result in results]
        except Exception as e:
            logger.error(f"Error searching by file: {str(e)}")
            return []
    
    def search_by_language(self, language: str, query: str = None, top_k: int = None) -> List[Dict[str, Any]]:
        """按编程语言搜索"""
        try:
            results = self.search_engine.search_by_language(language, query, top_k)
            return [{
                'content': result.content,
                'metadata': result.metadata,
                'score': result.score,
                'chunk_id': result.chunk_id,
                'search_type': result.search_type
            } for result in results]
        except Exception as e:
            logger.error(f"Error searching by language: {str(e)}")
            return []
    
    def search_by_node_type(self, node_type: str, query: str = None, top_k: int = None) -> List[Dict[str, Any]]:
        """按节点类型搜索"""
        try:
            results = self.search_engine.search_by_node_type(node_type, query, top_k)
            return [{
                'content': result.content,
                'metadata': result.metadata,
                'score': result.score,
                'chunk_id': result.chunk_id,
                'search_type': result.search_type
            } for result in results]
        except Exception as e:
            logger.error(f"Error searching by node type: {str(e)}")
            return []
    
    def explain_code(self, code_content: str, language: str = "python") -> str:
        """解释代码"""
        try:
            return self.response_generator.explain_code(code_content, language)
        except Exception as e:
            logger.error(f"Error explaining code: {str(e)}")
            return f"解释代码时出现错误：{str(e)}"
    
    def compare_code(self, code1: str, code2: str, language: str = "python") -> str:
        """比较代码"""
        try:
            return self.response_generator.compare_code(code1, code2, language)
        except Exception as e:
            logger.error(f"Error comparing code: {str(e)}")
            return f"比较代码时出现错误：{str(e)}"
    
    def update_from_git(self, force_update: bool = False) -> Dict[str, Any]:
        """从Git仓库更新知识库
        
        Args:
            force_update: 是否强制更新（即使没有新提交）
            
        Returns:
            Dict: 更新结果
        """
        if not self.git_url:
            return {"error": "未配置Git URL，无法更新"}
        
        try:
            # 更新仓库
            logger.info("检查Git仓库更新...")
            self.git_manager.clone_or_update_repository(self.git_url, self.branch)
            
            # 检查是否有新的提交
            changes = self.git_manager.get_repository_changes(
                str(self.repo_path), 
                self.last_commit_hash
            )
            
            if not changes['has_changes'] and not force_update:
                return {
                    "message": "没有新的提交，知识库无需更新",
                    "latest_commit": self.last_commit_hash
                }
            
            # 重新检测微服务
            old_microservices = set(self.microservices.keys())
            self.microservices = self.git_manager.detect_microservices(str(self.repo_path))
            new_microservices = set(self.microservices.keys())
            
            # 重建知识库
            logger.info("发现新提交，重建知识库...")
            build_result = self.build_knowledge_base(force_rebuild=True)
            
            # 更新提交哈希
            self.last_commit_hash = changes['latest_commit']
            
            return {
                "message": "知识库更新成功",
                "changes": changes,
                "microservices_added": list(new_microservices - old_microservices),
                "microservices_removed": list(old_microservices - new_microservices),
                "build_result": build_result
            }
            
        except Exception as e:
            logger.error(f"Git更新失败: {e}")
            return {"error": f"更新失败: {str(e)}"}
    
    def search_in_microservice(self, service_name: str, query: str, search_type: str = "hybrid", top_k: int = None) -> List[Dict[str, Any]]:
        """在指定微服务中搜索
        
        Args:
            service_name: 微服务名称
            query: 搜索查询
            search_type: 搜索类型
            top_k: 返回结果数量
            
        Returns:
            List[Dict]: 搜索结果
        """
        if service_name not in self.microservices:
            logger.warning(f"未找到微服务: {service_name}")
            return []
        
        # 使用向量搜索引擎的新方法，通过metadata过滤微服务
        results = self.search_engine.search_by_microservice(service_name, query, search_type, top_k or config.default_top_k)
        
        return [{
            "content": result.content,
            "metadata": result.metadata,
            "score": result.score,
            "microservice": service_name,
            "search_type": result.search_type
        } for result in results]
    
    def list_microservices(self) -> Dict[str, Dict]:
        """列出所有检测到的微服务"""
        return self.microservices
    
    def get_microservice_info(self, service_name: str) -> Optional[Dict]:
        """获取指定微服务的详细信息"""
        return self.microservices.get(service_name)
    
    def get_repository_info(self) -> Dict[str, Any]:
        """获取仓库信息"""
        if self.git_url:
            repo_stats = self.git_manager.get_repository_stats(str(self.repo_path))
            changes = self.git_manager.get_repository_changes(str(self.repo_path))
            
            return {
                "git_url": self.git_url,
                "branch": self.branch,
                "local_path": str(self.repo_path),
                "microservices_count": len(self.microservices),
                "microservices": list(self.microservices.keys()),
                "latest_commit": self.last_commit_hash,
                "repository_stats": repo_stats,
                "recent_changes": changes
            }
        else:
            return {
                "local_path": str(self.repo_path),
                "microservices_count": len(self.microservices),
                "microservices": list(self.microservices.keys())
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        try:
            search_stats = self.search_engine.get_stats()
            repo_info = self.get_repository_info()
            
            return {
                "search_engine": search_stats,
                "repository": repo_info
            }
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            return {'error': str(e)}
    
    def initialize_agent(self):
        """初始化智能代理"""
        # if self.agent_cli is None:
        #     try:
        #         self.agent_cli = AgentCLI(config, self.search_engine)
        #         logger.info("智能代理初始化成功")
        #     except Exception as e:
        #         logger.error(f"智能代理初始化失败: {e}")
        #         raise
        # return self.agent_cli
    
    async def locate_problem(self, error_log: str, service_name: str, **kwargs):
        """使用智能代理定位问题"""
        if self.agent_cli is None:
            self.initialize_agent()
        
        return await self.agent_cli.locate(
            error_log=error_log,
            service_name=service_name,
            repository_path=str(self.repo_path),
            **kwargs
        )
    
    def get_index_status(self) -> Dict[str, Any]:
        """获取索引状态"""
        return self.index_status.get_status()
    
    def print_index_status(self):
        """打印索引状态摘要"""
        self.index_status.print_status_summary()
    
    def reset_index_status(self):
        """重置索引状态"""
        self.index_status.reset_status()
        logger.info("Index status has been reset")
    
    def get_failed_microservices(self) -> List[str]:
        """获取构建失败的微服务列表"""
        status = self.index_status.get_status()
        return [name for name, info in status['microservices'].items() 
                if info['status'] == 'failed']
    
    def get_completed_microservices(self) -> List[str]:
        """获取构建完成的微服务列表"""
        status = self.index_status.get_status()
        return [name for name, info in status['microservices'].items() 
                if info['status'] == 'completed']
    
    def _build_method_relationships(self, all_nodes):
        """建立方法间的调用关系"""
        logger.info("Building method call relationships...")
        
        # 创建方法名到节点的映射
        method_map = {}
        for node in all_nodes:
            if node.node_type in ['function_definition', 'method_definition', 'async_function_definition']:
                # 创建唯一标识符：类名.方法名 或 模块名.方法名
                if node.class_name:
                    full_name = f"{node.class_name}.{node.name}"
                else:
                    full_name = f"{node.module_name}.{node.name}"
                
                if full_name not in method_map:
                    method_map[full_name] = []
                method_map[full_name].append(node)
        
        # 建立调用关系
        for node in all_nodes:
            if node.called_methods:
                for called_method in node.called_methods:
                    # 尝试匹配被调用的方法
                    possible_matches = []
                    
                    # 1. 精确匹配：同类中的方法
                    if node.class_name:
                        exact_match = f"{node.class_name}.{called_method}"
                        if exact_match in method_map:
                            possible_matches.extend(method_map[exact_match])
                    
                    # 2. 模块级匹配
                    module_match = f"{node.module_name}.{called_method}"
                    if module_match in method_map:
                        possible_matches.extend(method_map[module_match])
                    
                    # 3. 全局搜索：在同一微服务中查找
                    if not possible_matches:
                        for full_name, target_nodes in method_map.items():
                            if full_name.endswith(f".{called_method}"):
                                # 检查是否在同一微服务中
                                for target_node in target_nodes:
                                    if target_node.microservice_name == node.microservice_name:
                                        possible_matches.append(target_node)
                    
                    # 建立双向关系
                    for target_node in possible_matches:
                        # 当前节点调用目标节点
                        if target_node.name not in [m.split('.')[-1] for m in node.called_methods]:
                            continue
                        
                        # 目标节点被当前节点调用
                        caller_id = f"{node.class_name}.{node.name}" if node.class_name else f"{node.module_name}.{node.name}"
                        if caller_id not in target_node.called_by_methods:
                            target_node.called_by_methods.append(caller_id)
        
        # 统计调用关系
        total_calls = sum(len(node.called_methods) for node in all_nodes)
        total_called_by = sum(len(node.called_by_methods) for node in all_nodes)
        logger.info(f"Method relationship analysis completed: {total_calls} calls identified, {total_called_by} reverse relationships established")

def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Code Repository RAG System')
    
    # 仓库配置
    repo_group = parser.add_mutually_exclusive_group(required=True)
    repo_group.add_argument('--repo-path', type=str, help='Path to the local code repository')
    repo_group.add_argument('--git-url', type=str, help='Git repository URL to clone/update')
    
    parser.add_argument('--branch', type=str, default='main', help='Git branch name (default: main)')
    
    # 操作选项
    parser.add_argument('--build', action='store_true', help='Build knowledge base')
    parser.add_argument('--update', action='store_true', help='Update from Git repository')
    parser.add_argument('--force-update', action='store_true', help='Force update even without new commits')
    
    # 搜索选项
    parser.add_argument('--search', type=str, help='Search query')
    parser.add_argument('--ask', type=str, help='Ask a question')
    parser.add_argument('--search-type', choices=['vector', 'keyword', 'hybrid', 'sparse'], 
                       default='hybrid', help='Search type')
    parser.add_argument('--top-k', type=int, default=5, help='Number of results to return')
    
    # 完全限定词搜索选项
    parser.add_argument('--get-node', type=str, help='Get node by fully qualified name (e.g., module.Class.method)')
    parser.add_argument('--search-pattern', type=str, help='Search nodes by qualified name pattern (regex supported)')
    
    # 过滤选项
    parser.add_argument('--file', type=str, help='Search by file path')
    parser.add_argument('--language', type=str, help='Search by programming language')
    parser.add_argument('--node-type', type=str, help='Search by node type (function, class, etc.)')
    parser.add_argument('--microservice', type=str, help='Search within specific microservice')
    
    # 信息选项
    parser.add_argument('--stats', action='store_true', help='Show system statistics')
    parser.add_argument('--list-microservices', action='store_true', help='List detected microservices')
    parser.add_argument('--repo-info', action='store_true', help='Show repository information')
    
    # 添加智能代理参数
    # add_agent_arguments(parser)
    
    args = parser.parse_args()
    
    # 初始化系统
    if args.git_url:
        print(f"Initializing from Git repository: {args.git_url}")
        rag_system = CodeRAGSystem(git_url=args.git_url, branch=args.branch)
    else:
        # 检查本地仓库路径
        if not os.path.exists(args.repo_path):
            print(f"Error: Repository path '{args.repo_path}' does not exist")
            sys.exit(1)
        print(f"Initializing from local repository: {args.repo_path}")
        rag_system = CodeRAGSystem(repo_path=args.repo_path)
    
    # 构建知识库
    if args.build:
        print("Building knowledge base...")
        result = rag_system.build_knowledge_base()
        if result['status'] == 'success':
            print(f"Knowledge base built successfully!")
            print(f"Files processed: {result['files_processed']}")
            print(f"Nodes parsed: {result['nodes_parsed']}")
            print(f"Chunks generated: {result['chunks_generated']}")
            
            # 显示微服务信息
            microservices = rag_system.list_microservices()
            if microservices:
                print(f"\nDetected {len(microservices)} microservices:")
                for ms in microservices:
                    print(f"  - {ms}")
        else:
            print(f"Error building knowledge base: {result['error']}")
            sys.exit(1)
    
    # 从Git更新
    elif args.update:
        if not rag_system.git_manager:
            print("Error: Git repository not initialized. Use --git-url to specify repository.")
            sys.exit(1)
        
        print("Updating from Git repository...")
        result = rag_system.update_from_git(force=args.force_update)
        if result['status'] == 'success':
            if result['updated']:
                print(f"Knowledge base updated successfully!")
                print(f"New commit: {result['new_commit']}")
                print(f"Files processed: {result['files_processed']}")
                print(f"Nodes parsed: {result['nodes_parsed']}")
                print(f"Chunks generated: {result['chunks_generated']}")
            else:
                print("No updates available. Knowledge base is up to date.")
        else:
            print(f"Error updating knowledge base: {result['error']}")
            sys.exit(1)
    
    # 按完全限定名获取节点
    elif args.get_node:
        result = rag_system.search_engine.get_node_by_qualified_name(args.get_node)
        if result:
            print(f"Found node: {args.get_node}")
            print(f"File: {result.metadata.get('file_path', 'Unknown')}")
            print(f"Lines: {result.metadata.get('start_line', 0)}-{result.metadata.get('end_line', 0)}")
            print(f"Type: {result.metadata.get('node_type', 'Unknown')}")
            if result.metadata.get('microservice_name'):
                print(f"Microservice: {result.metadata['microservice_name']}")
            print(f"\nContent:\n{result.text}")
        else:
            print(f"Node '{args.get_node}' not found")
    
    # 按完全限定名模式搜索
    elif args.search_pattern:
        results = rag_system.search_engine.search_by_qualified_name_pattern(args.search_pattern, args.top_k)
        print(f"Found {len(results)} nodes matching pattern '{args.search_pattern}':")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result.metadata.get('node_name', 'Unknown')}")
            print(f"   File: {result.metadata.get('file_path', 'Unknown')}")
            print(f"   Lines: {result.metadata.get('start_line', 0)}-{result.metadata.get('end_line', 0)}")
            print(f"   Type: {result.metadata.get('node_type', 'Unknown')}")
            if result.metadata.get('microservice_name'):
                print(f"   Microservice: {result.metadata['microservice_name']}")
            print(f"   {result.text[:200]}...")
    
    # 搜索
    elif args.search:
        if args.microservice:
            # 在特定微服务中搜索
            results = rag_system.search_in_microservice(args.microservice, args.search, args.search_type, args.top_k)
            print(f"Found {len(results)} results for '{args.search}' in microservice '{args.microservice}':")
        else:
            # 全局搜索
            results = rag_system.search(args.search, args.search_type, args.top_k)
            print(f"Found {len(results)} results for '{args.search}':")
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['metadata'].get('file_path', 'Unknown')}")
            print(f"   Score: {result['score']:.3f} | Type: {result['search_type']}")
            if 'microservice' in result['metadata']:
                print(f"   Microservice: {result['metadata']['microservice']}")
            print(f"   {result['content'][:200]}...")
    
    # 问答
    elif args.ask:
        result = rag_system.ask(args.ask, args.search_type, args.top_k)
        print(f"Question: {args.ask}")
        print(f"\nAnswer (Confidence: {result['confidence']:.2f}):")
        print(result['answer'])
        print(f"\nSources ({len(result['sources'])} found):")
        for i, source in enumerate(result['sources'], 1):
            print(f"{i}. {source['metadata'].get('file_path', 'Unknown')} (Score: {source['score']:.3f})")
    
    # 按文件搜索
    elif args.file:
        results = rag_system.search_by_file(args.file, args.top_k)
        print(f"Found {len(results)} results in file '{args.file}':")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Lines {result['metadata'].get('start_line', 0)}-{result['metadata'].get('end_line', 0)}")
            print(f"   {result['content'][:200]}...")
    
    # 按语言搜索
    elif args.language:
        results = rag_system.search_by_language(args.language, None, args.top_k)
        print(f"Found {len(results)} {args.language} code snippets:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['metadata'].get('file_path', 'Unknown')}")
            print(f"   {result['content'][:200]}...")
    
    # 按节点类型搜索
    elif args.node_type:
        results = rag_system.search_by_node_type(args.node_type, None, args.top_k)
        print(f"Found {len(results)} {args.node_type} nodes:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['metadata'].get('file_path', 'Unknown')}")
            print(f"   {result['content'][:200]}...")
    
    # 列出微服务
    elif args.list_microservices:
        microservices = rag_system.list_microservices()
        if microservices:
            print(f"Detected {len(microservices)} microservices:")
            for ms in microservices:
                info = rag_system.get_microservice_info(ms)
                print(f"\n• {ms}")
                print(f"  Pipeline: {info.get('pipeline_path', 'N/A')}")
                print(f"  Files: {info.get('file_count', 0)}")
                if info.get('description'):
                    print(f"  Description: {info['description']}")
        else:
            print("No microservices detected in this repository.")
    
    # 显示仓库信息
    elif args.repo_info:
        repo_info = rag_system.get_repository_info()
        print("Repository Information:")
        print(f"Path: {repo_info.get('path', 'N/A')}")
        if repo_info.get('git_url'):
            print(f"Git URL: {repo_info['git_url']}")
            print(f"Branch: {repo_info.get('branch', 'N/A')}")
            print(f"Current commit: {repo_info.get('current_commit', 'N/A')}")
            print(f"Last update: {repo_info.get('last_update', 'N/A')}")
        print(f"Total files: {repo_info.get('total_files', 0)}")
        print(f"Microservices: {repo_info.get('microservice_count', 0)}")
    
    # 显示统计信息
    elif args.stats:
        stats = rag_system.get_stats()
        print("System Statistics:")
        print(f"Total documents: {stats.get('total_documents', 0)}")
        print(f"Language distribution: {stats.get('language_distribution', {})}")
        
        # 显示仓库信息
        if 'repository_info' in stats:
            repo_info = stats['repository_info']
            print(f"\nRepository Info:")
            if repo_info.get('git_url'):
                print(f"  Git URL: {repo_info['git_url']}")
                print(f"  Current commit: {repo_info.get('current_commit', 'N/A')}")
            print(f"  Total files: {repo_info.get('total_files', 0)}")
            print(f"  Microservices: {repo_info.get('microservice_count', 0)}")
        print(f"Node type distribution: {stats.get('node_type_distribution', {})}")
        print(f"Vector index stats: {stats.get('vector_index_stats', {})}")
    
    # 智能代理问题定位
    elif args.locate_problem:
        if not args.error_log:
            print("Error: --error-log is required for problem location")
            sys.exit(1)
        
        if not args.service_name:
            print("Error: --service-name is required for problem location")
            sys.exit(1)
        
        print("Initializing intelligent agent...")
        agent_cli = rag_system.initialize_agent()
        
        print(f"Locating problem for service: {args.service_name}")
        
        # 检查是否是文件路径
        if os.path.isfile(args.error_log):
            print(f"Reading error log from file: {args.error_log}")
            import asyncio
            result = asyncio.run(agent_cli.locate_from_file(
                error_log_file=args.error_log,
                service_name=args.service_name,
                repository_path=str(rag_system.repo_path),
                max_depth=args.max_depth,
                strategy=args.strategy,
                confidence_threshold=args.confidence_threshold
            ))
        else:
            print("Processing error log content...")
            import asyncio
            result = asyncio.run(agent_cli.locate(
                error_log=args.error_log,
                service_name=args.service_name,
                repository_path=str(rag_system.repo_path),
                max_depth=args.max_depth,
                strategy=args.strategy,
                confidence_threshold=args.confidence_threshold
            ))
        
        # 打印结果
        agent_cli.print_result(result)
    
    else:
        parser.print_help()
    
    # 清理资源
    try:
        if 'rag_system' in locals():
            rag_system.index_status.close()
    except Exception as e:
        logger.warning(f"Error closing resources: {e}")

if __name__ == "__main__":
    main()