# Git utilities for repository operations

import os
import shutil
import hashlib
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Set
from pathlib import Path
import git
import yaml
from git import Repo, InvalidGitRepositoryError

from app.utils.logger import get_logger

logger = get_logger(__name__)

class GitRepositoryManager:
    """Git仓库管理器，负责仓库克隆、更新和微服务检测"""
    
    def __init__(self, workspace_dir: str = "./workspace"):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(exist_ok=True)
        
    def clone_or_update_repository(self, git_url: str, branch: str = "main") -> Tuple[str, bool]:
        """克隆或更新Git仓库
        
        Args:
            git_url: Git仓库URL
            branch: 分支名称，默认为main
            
        Returns:
            Tuple[str, bool]: (本地仓库路径, 是否为新克隆)
        """
        repo_name = self._extract_repo_name(git_url)
        local_path = self.workspace_dir / repo_name
        
        try:
            if local_path.exists() and self._is_git_repository(local_path):
                # 更新现有仓库
                logger.info(f"更新现有仓库: {local_path}")
                repo = Repo(local_path)
                
                # 检查远程URL是否匹配
                if self._check_remote_url(repo, git_url):
                    self._update_repository(repo, branch)
                    return str(local_path), False
                else:
                    # 远程URL不匹配，删除并重新克隆
                    logger.warning(f"远程URL不匹配，重新克隆仓库: {git_url}")
                    shutil.rmtree(local_path)
                    return self._clone_repository(git_url, local_path, branch), True
            else:
                # 克隆新仓库
                if local_path.exists():
                    shutil.rmtree(local_path)
                return self._clone_repository(git_url, local_path, branch), True
                
        except Exception as e:
            logger.error(f"仓库操作失败: {e}")
            raise
    
    def _extract_repo_name(self, git_url: str) -> str:
        """从Git URL提取仓库名称"""
        if git_url.endswith('.git'):
            git_url = git_url[:-4]
        return git_url.split('/')[-1]
    
    def _is_git_repository(self, path: Path) -> bool:
        """检查路径是否为有效的Git仓库"""
        try:
            Repo(path)
            return True
        except InvalidGitRepositoryError:
            return False
    
    def _check_remote_url(self, repo: Repo, expected_url: str) -> bool:
        """检查远程URL是否匹配"""
        try:
            origin = repo.remote('origin')
            return origin.url == expected_url
        except:
            return False
    
    def _clone_repository(self, git_url: str, local_path: Path, branch: str) -> str:
        """克隆Git仓库"""
        logger.info(f"克隆仓库: {git_url} -> {local_path}")
        try:
            repo = Repo.clone_from(git_url, local_path, branch=branch)
            logger.info(f"仓库克隆成功: {local_path}")
            return str(local_path)
        except Exception as e:
            logger.error(f"仓库克隆失败: {e}")
            if local_path.exists():
                shutil.rmtree(local_path)
            raise
    
    def _update_repository(self, repo: Repo, branch: str):
        """更新Git仓库"""
        try:
            # 获取远程更新
            origin = repo.remote('origin')
            origin.fetch()
            
            # 切换到指定分支
            if branch not in [ref.name.split('/')[-1] for ref in repo.refs]:
                # 创建并切换到新分支
                repo.git.checkout('-b', branch, f'origin/{branch}')
            else:
                # 切换到现有分支
                repo.git.checkout(branch)
            
            # 拉取最新更改
            origin.pull(branch)
            logger.info(f"仓库更新成功，当前分支: {branch}")
            
        except Exception as e:
            logger.error(f"仓库更新失败: {e}")
            raise
    
    def detect_microservices(self, repo_path: str) -> Dict[str, Dict]:
        """检测仓库中的微服务
        
        Args:
            repo_path: 仓库本地路径
            
        Returns:
            Dict[str, Dict]: 微服务信息字典
        """
        logger.info(f"检测微服务: {repo_path}")
        microservices = {}
        
        # 查找所有pipeline.yaml文件
        pipeline_files = self.find_pipeline_files(repo_path)
        
        for pipeline_file in pipeline_files:
            try:
                service_info = self._analyze_pipeline_file(pipeline_file, repo_path)
                if service_info:
                    service_name = service_info['name']
                    microservices[service_name] = service_info
                    logger.info(f"发现微服务: {service_name} at {service_info['path']}")
            except Exception as e:
                logger.warning(f"分析pipeline文件失败 {pipeline_file}: {e}")
        
        logger.info(f"共检测到 {len(microservices)} 个微服务")
        return microservices
    
    def _analyze_pipeline_file(self, pipeline_file: str, repo_path: str) -> Optional[Dict]:
        """分析pipeline.yaml文件"""
        try:
            with open(pipeline_file, 'r', encoding='utf-8') as f:
                pipeline_data = yaml.safe_load(f)
            
            if not pipeline_data:
                return None
            
            # 提取微服务信息
            service_name = pipeline_data.get('server') or pipeline_data.get('name')
            if not service_name:
                # 如果没有明确的服务名，使用目录名
                service_dir = Path(pipeline_file).parent
                service_name = service_dir.name
            
            # 计算相对路径
            rel_path = os.path.relpath(os.path.dirname(pipeline_file), repo_path)
            
            return {
                'name': service_name,
                'path': rel_path,
                'pipeline_file': pipeline_file,
                'config': pipeline_data,
                'last_modified': datetime.fromtimestamp(os.path.getmtime(pipeline_file))
            }
            
        except Exception as e:
            logger.error(f"分析pipeline文件失败 {pipeline_file}: {e}")
            return None
    
    def get_repository_changes(self, repo_path: str, since_commit: str = None) -> Dict:
        """获取仓库变更信息
        
        Args:
            repo_path: 仓库路径
            since_commit: 起始提交哈希，如果为None则获取最近的提交
            
        Returns:
            Dict: 变更信息
        """
        try:
            repo = Repo(repo_path)
            
            if since_commit:
                # 获取指定提交之后的变更
                commits = list(repo.iter_commits(f'{since_commit}..HEAD'))
            else:
                # 获取最近的提交
                commits = list(repo.iter_commits(max_count=1))
            
            if not commits:
                return {
                    'has_changes': False,
                    'latest_commit': None,
                    'changed_files': [],
                    'commits': []
                }
            
            latest_commit = commits[0]
            changed_files = set()
            
            # 收集所有变更的文件
            for commit in commits:
                for item in commit.stats.files:
                    changed_files.add(item)
            
            return {
                'has_changes': len(commits) > 0,
                'latest_commit': latest_commit.hexsha,
                'latest_commit_time': datetime.fromtimestamp(latest_commit.committed_date),
                'changed_files': list(changed_files),
                'commits': [{
                    'hash': commit.hexsha,
                    'message': commit.message.strip(),
                    'author': str(commit.author),
                    'date': datetime.fromtimestamp(commit.committed_date)
                } for commit in commits]
            }
            
        except Exception as e:
            logger.error(f"获取仓库变更失败: {e}")
            return {'has_changes': False, 'error': str(e)}
    
    def find_pipeline_files(self, repo_dir: str) -> List[str]:
        """查找所有pipeline.yaml文件"""
        pipeline_files = []
        repo_path = Path(repo_dir)
        
        # 使用glob模式查找所有pipeline.yaml文件
        for pattern in ['**/pipeline.yaml', '**/pipeline.yml', '**/.pipeline.yaml']:
            pipeline_files.extend(repo_path.glob(pattern))
        
        return [str(f) for f in pipeline_files]
    
    def get_repository_stats(self, repo_path: str) -> Dict:
        """获取仓库统计信息"""
        try:
            repo = Repo(repo_path)
            repo_path_obj = Path(repo_path)
            
            # 统计文件信息
            total_files = 0
            code_files = 0
            total_size = 0
            
            code_extensions = {'.py', '.js', '.ts', '.java', '.cpp', '.c', '.go', '.rs', '.php', '.rb'}
            
            for file_path in repo_path_obj.rglob('*'):
                if file_path.is_file() and not any(part.startswith('.git') for part in file_path.parts):
                    total_files += 1
                    file_size = file_path.stat().st_size
                    total_size += file_size
                    
                    if file_path.suffix.lower() in code_extensions:
                        code_files += 1
            
            # 获取提交信息
            commits = list(repo.iter_commits(max_count=1))
            latest_commit = commits[0] if commits else None
            
            return {
                'total_files': total_files,
                'code_files': code_files,
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'latest_commit': latest_commit.hexsha if latest_commit else None,
                'latest_commit_date': datetime.fromtimestamp(latest_commit.committed_date) if latest_commit else None,
                'branch': repo.active_branch.name,
                'remote_url': repo.remote('origin').url if repo.remotes else None
            }
            
        except Exception as e:
            logger.error(f"获取仓库统计失败: {e}")
            return {'error': str(e)}

def find_pipeline_files(repo_dir):
    """遍历整个仓库，找到所有的 pipeline.yaml 文件"""
    pipeline_files = []
    for root, dirs, files in os.walk(repo_dir):
        if 'pipeline.yaml' in files:
            pipeline_files.append(os.path.join(root, 'pipeline.yaml'))
    return pipeline_files

def find_pipeline_files_in_git_repo(repo_dir):
    """在 Git 仓库中查找所有 pipeline.yaml 文件"""
    # 打开 Git 仓库
    repo = git.Repo(repo_dir)

    pipeline_files = []

    # 遍历所有提交的文件，查找 pipeline.yaml 文件
    for commit in repo.iter_commits('HEAD'):
        # 获取当前 commit 下的所有文件
        for entry in commit.tree.traverse():
            if entry.path.endswith('pipeline.yaml'):
                pipeline_files.append(entry.path)
    
    return pipeline_files

def extract_server_name_from_yaml(yaml_file_path, repo_dir):
    """从 YAML 文件中提取 server 名称"""
    # 使用 Git 获取文件内容
    repo = git.Repo(repo_dir)
    file_content = repo.git.show(f'HEAD:{yaml_file_path}')
    
    # 解析 YAML 文件
    try:
        data = yaml.safe_load(file_content)
        return data.get('server')
    except yaml.YAMLError as e:
        print(f"Error reading YAML file {yaml_file_path}: {e}")
        return None

def build_rag_knowledge_base_from_git(repo_dir):
    """从 Git 仓库构建 RAG 知识库"""
    pipeline_files = find_pipeline_files_in_git_repo(repo_dir)
    rag_kb = {}

    for yaml_file in pipeline_files:
        service_name = extract_server_name_from_yaml(yaml_file, repo_dir)
        if service_name:
            rag_kb[service_name] = yaml_file  # 保存微服务名称和其对应的文件路径

    return rag_kb
