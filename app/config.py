# Configuration settings
import os
from dotenv import load_dotenv
# 指定.env文件路径
env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
load_dotenv(dotenv_path=env_path)

from typing import List, Dict, Any
from dataclasses import dataclass

@dataclass
class RAGConfig:
    """RAG系统配置类"""
    
    # OpenAI配置
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_api_base: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")  # 支持自定义API端点
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    openai_timeout: int = int(os.getenv("OPENAI_TIMEOUT", "30"))  # API超时时间（秒）
    openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "3"))  # 最大重试次数
    
    # 向量数据库配置
    vector_db_type: str = "postgresql"  # qdrant, chroma, faiss, postgresql
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    chroma_persist_directory: str = "./chroma_db"
    
    # PostgreSQL数据库配置
    postgresql_host: str = os.getenv("POSTGRESQL_HOST", "localhost")
    postgresql_port: int = int(os.getenv("POSTGRESQL_PORT", "5432"))
    postgresql_database: str = os.getenv("POSTGRESQL_DATABASE", "code_search")
    postgresql_username: str = os.getenv("POSTGRESQL_USERNAME", "postgres")
    postgresql_password: str = os.getenv("POSTGRESQL_PASSWORD", "")
    postgresql_schema: str = os.getenv("POSTGRESQL_SCHEMA", "public")
    postgresql_sslmode: str = os.getenv("POSTGRESQL_SSLMODE", "disable")  # disable, allow, prefer, require
    
    # 代码解析配置
    supported_languages: List[str] = None
    max_file_size: int = 1024 * 1024  # 1MB
    exclude_patterns: List[str] = None
    
    # 代码块切分配置
    chunk_size: int = 2048
    chunk_overlap: int = 200
    max_tokens_per_chunk: int = 8000
    
    # 检索配置
    top_k: int = 5
    similarity_threshold: float = 0.7
    hybrid_search_weight: float = 0.7  # 向量搜索权重
    
    # 缓存配置
    enable_cache: bool = True
    cache_dir: str = "./cache"
    
    def __post_init__(self):
        if self.supported_languages is None:
            self.supported_languages = [
                "python", "javascript", "typescript", "java", 
                "cpp", "c", "go", "rust", "php", "ruby"
            ]
        
        if self.exclude_patterns is None:
            self.exclude_patterns = [
                # Python编译文件
                "*.pyc", "*.pyo", "*.pyd", "__pycache__",
                # 版本控制
                ".git", ".svn", ".hg", ".bzr",
                # 依赖目录
                "node_modules", "vendor", "target", "deps",
                # 构建输出
                "dist", "build", "out", "bin", "obj", "release", "debug",
                # 压缩文件
                "*.min.js", "*.bundle.js", "*.min.css",
                # 二进制文件
                "*.exe", "*.dll", "*.so", "*.dylib", "*.a", "*.lib",
                # 图片文件
                "*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.ico", "*.svg",
                # 文档文件
                "*.pdf", "*.doc", "*.docx", "*.xls", "*.xlsx", "*.ppt", "*.pptx",
                # 压缩包
                "*.zip", "*.tar", "*.gz", "*.bz2", "*.7z", "*.rar",
                # 日志文件
                "*.log", "logs",
                # 临时文件
                "*.tmp", "*.temp", "*.swp", "*.swo", "*~",
                # IDE文件
                ".vscode", ".idea", "*.iml", ".eclipse",
                # 工具目录
                "tools", "scripts/tools"
            ]

# 全局配置实例
config = RAGConfig()