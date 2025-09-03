import psycopg2
from psycopg2.extras import RealDictCursor
from typing import Optional, Dict, Any
import logging
from .postgresql_storage import PostgreSQLStorage

logger = logging.getLogger(__name__)

class CodeQueryService:
    """代码查询服务类，使用单例模式"""
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CodeQueryService, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.postgresql_storage = PostgreSQLStorage()
            CodeQueryService._initialized = True
    
    def get_code_by_file_and_line(self, file_path: str, line_number: int) -> Optional[Dict[str, Any]]:
        """
        根据文件路径和行号查找对应的代码内容
        
        Args:
            file_path: 文件路径
            line_number: 行号
            
        Returns:
            包含代码内容和相关信息的字典，如果未找到则返回None
        """
        return self.postgresql_storage.get_code_by_file_and_line(file_path, line_number)
    
    def get_code_by_qualified_name(self, service_name: str, package_name: str, 
                                   class_name: Optional[str], method_name: str) -> Optional[Dict[str, Any]]:
        """
        根据服务名、包名、类名、方法名查找对应的代码内容
        
        Args:
            service_name: 服务名
            package_name: 包名
            class_name: 类名（可选）
            method_name: 方法名
            
        Returns:
            包含代码内容和相关信息的字典，如果未找到则返回None
        """
        return self.postgresql_storage.get_code_by_qualified_name(service_name, package_name, class_name, method_name)


# 便捷函数，可以直接调用
def get_code_by_file_and_line(file_path: str, line_number: int, 
                            postgresql_storage: PostgreSQLStorage = None) -> Optional[Dict[str, Any]]:
    """
    根据文件路径和行号查找对应的代码内容的便捷函数
    
    Args:
        file_path: 文件路径
        line_number: 代码行号
        postgresql_storage: PostgreSQL存储实例（可选，使用单例）
        
    Returns:
        包含代码内容和相关信息的字典，如果未找到则返回None
    """
    service = CodeQueryService()
    return service.get_code_by_file_and_line(file_path, line_number)


def get_code_by_qualified_name(service_name: str, package_name: str, 
                              class_name: Optional[str], method_name: str,
                              postgresql_storage: PostgreSQLStorage = None) -> Optional[Dict[str, Any]]:
    """
    根据服务名、包名、类名、方法名查找对应的代码内容的便捷函数
    
    Args:
        service_name: 服务名
        package_name: 包名
        class_name: 类名（可选）
        method_name: 方法名
        postgresql_storage: PostgreSQL存储实例（可选，使用单例）
        
    Returns:
        包含代码内容和相关信息的字典，如果未找到则返回None
    """
    service = CodeQueryService()
    return service.get_code_by_qualified_name(service_name, package_name, class_name, method_name)


# 全局单例实例
service = CodeQueryService()