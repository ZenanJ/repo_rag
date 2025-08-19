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

from app.config import config
from app.data.data_loader import CodeRepositoryLoader
from app.data.code_parser import TreeSitterParser
from app.data.preprocessor import CodePreprocessor
from app.data.git_utils import GitRepositoryManager
from app.indexing.vector_index import CodeVectorIndex
from app.search.vector_search import CodeSearchEngine
from app.generation.response_generator import ResponseGenerator
from app.utils.logger import get_logger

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
        self.search_engine = CodeSearchEngine()
        self.response_generator = ResponseGenerator()
        
        logger.info(f"RAG系统初始化完成: {self.repo_path}")
        if self.microservices:
            logger.info(f"检测到 {len(self.microservices)} 个微服务: {list(self.microservices.keys())}")
    
    def build_knowledge_base(self, force_rebuild: bool = False, max_workers: int = None) -> Dict[str, Any]:
        """构建知识库"""
        logger.info("Starting knowledge base construction...")
        
        try:
            # 1. 加载代码文件
            logger.info("Loading code files...")
            code_files = self.loader.load_repository(self.repo_path)
            logger.info(f"Loaded {len(code_files)} code files")
            
            # 2. 解析代码
            logger.info("Parsing code files...")
            all_nodes = self.parser.parse_files_batch(code_files, show_progress=True, max_workers=max_workers)
            
            logger.info(f"Parsed {len(all_nodes)} code nodes")
            
            # 3. 预处理和切分
            logger.info("Preprocessing and chunking code...")
            all_chunks = self.preprocessor.chunk_code_nodes(all_nodes, show_progress=True)
            
            logger.info(f"Generated {len(all_chunks)} code chunks")
            
            # 4. 构建搜索索引
            logger.info("Building search indexes...")
            self.search_engine.build_index(all_chunks)
            
            # 5. 获取统计信息
            stats = self.search_engine.get_stats()
            
            logger.info("Knowledge base construction completed successfully")
            return {
                'status': 'success',
                'files_processed': len(code_files),
                'nodes_parsed': len(all_nodes),
                'chunks_generated': len(all_chunks),
                'stats': stats,
                'microservices': len(self.microservices),
                'latest_commit': self.last_commit_hash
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
        
        service_info = self.microservices[service_name]
        service_path = service_info['path']
        
        # 在指定路径下搜索
        results = self.search_engine.search_by_file(service_path, top_k or config.default_top_k)
        
        # 过滤结果，只返回匹配查询的结果
        if query:
            filtered_results = []
            for result in results:
                if query.lower() in result.content.lower():
                    filtered_results.append({
                        "content": result.content,
                        "metadata": result.metadata,
                        "score": result.score,
                        "microservice": service_name,
                        "search_type": result.search_type
                    })
            return filtered_results
        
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
    parser.add_argument('--search-type', choices=['vector', 'keyword', 'hybrid'], 
                       default='hybrid', help='Search type')
    parser.add_argument('--top-k', type=int, default=5, help='Number of results to return')
    
    # 过滤选项
    parser.add_argument('--file', type=str, help='Search by file path')
    parser.add_argument('--language', type=str, help='Search by programming language')
    parser.add_argument('--node-type', type=str, help='Search by node type (function, class, etc.)')
    parser.add_argument('--microservice', type=str, help='Search within specific microservice')
    
    # 信息选项
    parser.add_argument('--stats', action='store_true', help='Show system statistics')
    parser.add_argument('--list-microservices', action='store_true', help='List detected microservices')
    parser.add_argument('--repo-info', action='store_true', help='Show repository information')
    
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
    
    # 搜索
    elif args.search:
        if args.microservice:
            # 在特定微服务中搜索
            results = rag_system.search_in_microservice(args.search, args.microservice, args.search_type, args.top_k)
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
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()