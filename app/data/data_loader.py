# Data loading utilities

import os
import mimetypes
import fnmatch
from typing import List, Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm

from app.config import config
from app.utils.logger import get_logger
from app.data.code_parser import extract_server_name_from_yaml

logger = get_logger(__name__)

class CodeRepositoryLoader:
    """代码仓库加载器"""
    
    def __init__(self):
        self.supported_languages = config.supported_languages
        self.exclude_patterns = config.exclude_patterns
        self.max_file_size = config.max_file_size
        
        # 文件扩展名到语言的映射
        self.extension_to_language = {
            '.py': 'python',
            '.js': 'javascript',
            '.jsx': 'javascript',
            '.ts': 'typescript',
            '.tsx': 'typescript',
            '.java': 'java',
            '.cpp': 'cpp',
            '.cc': 'cpp',
            '.cxx': 'cpp',
            '.c': 'c',
            '.h': 'c',
            '.hpp': 'cpp',
            '.go': 'go',
            '.rs': 'rust',
            '.php': 'php',
            '.rb': 'ruby',
            '.swift': 'swift',
            '.kt': 'kotlin',
            '.scala': 'scala',
            '.sh': 'bash',
            '.bash': 'bash',
            '.zsh': 'bash',
            '.fish': 'bash'
        }
    
    def load_repository(self, repo_path: Path, show_progress: bool = True) -> List[Dict[str, Any]]:
        """加载代码仓库"""
        logger.info(f"Loading repository: {repo_path}")
        
        if not repo_path.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")
        
        code_files = []
        total_files = 0
        skipped_files = 0
        
        # 首先收集所有文件路径以便显示总进度
        all_files = list(self._walk_directory(repo_path))
        
        # 创建进度条
        iterator = tqdm(all_files, desc="加载代码文件", unit="文件") if show_progress else all_files
        
        for file_path in iterator:
            total_files += 1
            
            # 检查是否应该排除
            if self._should_exclude_file(file_path):
                skipped_files += 1
                continue

            # 检查是否为代码文件
            if not self._is_code_file(file_path):
                skipped_files += 1
                continue

            # 检查文件大小
            if file_path.stat().st_size > self.max_file_size:
                if show_progress and hasattr(iterator, 'write'):
                    iterator.write(f"跳过大文件: {file_path} ({file_path.stat().st_size} bytes)")
                skipped_files += 1
                continue

            # 确定编程语言
            language = self._detect_language(file_path)
            if not language or language not in self.supported_languages:
                skipped_files += 1
                continue
            
            # 读取文件内容
            try:
                content = self._read_file(file_path)
                if content is None:
                    skipped_files += 1
                    continue
                
                code_files.append({
                    'path': str(file_path),
                    'relative_path': str(file_path.relative_to(repo_path)),
                    'content': content,
                    'language': language,
                    'size': len(content),
                    'lines': content.count('\n') + 1
                })
                
                # 更新进度条描述
                if show_progress and hasattr(iterator, 'set_postfix'):
                    iterator.set_postfix({
                        '已加载': len(code_files),
                        '已跳过': skipped_files,
                        '当前': os.path.basename(file_path)
                    })
                
            except Exception as e:
                if show_progress and hasattr(iterator, 'write'):
                    iterator.write(f"读取文件错误 {file_path}: {str(e)}")
                skipped_files += 1
                continue
        
        logger.info(f"Loaded {len(code_files)} files, skipped {skipped_files} files out of {total_files} total")
        return code_files
    
    def _walk_directory(self, directory: Path):
        """遍历目录，生成所有文件路径"""
        for item in directory.rglob('*'):
            if item.is_file():
                yield item
    
    def _should_exclude_file(self, file_path: Path) -> bool:
        """检查文件是否应该被排除"""
        file_str = str(file_path)
        filename = file_path.name
        
        # 跳过文件名包含test / mock 的文件
        if 'test' in filename.lower():
            return True
        if 'mock' in filename.lower():
            return True
        
        # 检查排除模式（支持通配符）
        for pattern in self.exclude_patterns:
            # 检查完整路径匹配
            if fnmatch.fnmatch(file_str, f"*{pattern}*") or fnmatch.fnmatch(file_str, pattern):
                return True
            # 检查文件名匹配
            if fnmatch.fnmatch(filename, pattern):
                return True
            # 检查路径中是否包含模式
            if pattern in file_str:
                return True
        
        # 检查隐藏文件和目录
        for part in file_path.parts:
            if part.startswith('.') and part not in ['.gitignore', '.gitkeep']:
                return True
        
        return False
    
    def _is_code_file(self, file_path: Path) -> bool:
        """检查文件是否为代码文件"""
        # 通过扩展名判断
        suffix = file_path.suffix.lower()
        if suffix in self.extension_to_language:
            return True
        
        # 检查特殊的无扩展名代码文件
        filename = file_path.name.lower()
        code_filenames = {
            'makefile', 'dockerfile', 'rakefile', 'cmakelists.txt',
            'vagrantfile', 'gemfile', 'podfile', 'brewfile'
        }
        if filename in code_filenames:
            return True
        
        # 检查shebang（脚本文件）
        try:
            with open(file_path, 'rb') as f:
                first_line = f.readline(100).decode('utf-8', errors='ignore')
                if first_line.startswith('#!'):
                    return True
        except (OSError, UnicodeDecodeError):
            pass
        
        return False
    
    def _detect_language(self, file_path: Path) -> Optional[str]:
        """检测文件的编程语言"""
        # 首先通过文件扩展名检测
        suffix = file_path.suffix.lower()
        if suffix in self.extension_to_language:
            return self.extension_to_language[suffix]
        
        # 对于没有扩展名的文件，尝试通过文件名检测
        filename = file_path.name.lower()
        
        # 常见的无扩展名文件
        if filename in ['makefile', 'dockerfile', 'rakefile']:
            return 'makefile'
        
        if filename in ['cmakelists.txt']:
            return 'cmake'
        
        # 尝试通过MIME类型检测
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type:
            if 'python' in mime_type:
                return 'python'
            elif 'javascript' in mime_type:
                return 'javascript'
        
        return None
    
    def _read_file(self, file_path: Path) -> Optional[str]:
        """读取文件内容"""
        encodings = ['utf-8', 'utf-16', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read()
                    
                # 检查内容是否为二进制
                if '\x00' in content:
                    logger.warning(f"Binary file detected: {file_path}")
                    return None
                
                return content
                
            except UnicodeDecodeError:
                continue
            except Exception as e:
                logger.error(f"Error reading file {file_path}: {str(e)}")
                return None
        
        logger.warning(f"Could not decode file: {file_path}")
        return None
    
    def get_file_stats(self, repo_path: Path) -> Dict[str, Any]:
        """获取仓库文件统计信息"""
        stats = {
            'total_files': 0,
            'code_files': 0,
            'languages': {},
            'total_size': 0,
            'total_lines': 0
        }
        
        code_files = self.load_repository(repo_path)
        
        stats['code_files'] = len(code_files)
        
        for file_info in code_files:
            language = file_info['language']
            size = file_info['size']
            lines = file_info['lines']
            
            if language not in stats['languages']:
                stats['languages'][language] = {
                    'files': 0,
                    'size': 0,
                    'lines': 0
                }
            
            stats['languages'][language]['files'] += 1
            stats['languages'][language]['size'] += size
            stats['languages'][language]['lines'] += lines
            
            stats['total_size'] += size
            stats['total_lines'] += lines
        
        return stats

# 保持向后兼容性的函数
def find_pipeline_files(directory: str) -> List[str]:
    """查找目录中的流水线文件（向后兼容）"""
    pipeline_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(('.yml', '.yaml')) and 'pipeline' in file.lower():
                pipeline_files.append(os.path.join(root, file))
    return pipeline_files

def build_rag_knowledge_base(repo_dir):
    """构建 RAG 知识库，提取所有微服务名称"""
    pipeline_files = find_pipeline_files(repo_dir)
    rag_kb = {}

    for yaml_file in pipeline_files:
        service_name = extract_server_name_from_yaml(yaml_file)
        if service_name:
            rag_kb[service_name] = yaml_file  # 保存微服务名称和其对应的文件路径

    return rag_kb
