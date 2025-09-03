

import sys
import os
from typing import Optional, Dict, Any
import logging

# 添加项目根目录到路径
sys.path.append('/root/qq_channel_git_search')

from app.storage.postgresql_storage import PostgreSQLStorage
from app.data.database_status_manager import DatabaseStatusManager
from app.storage.code_query_functions import get_code_by_qualified_name

logger = logging.getLogger(__name__)

class CodeBlockSearch:
    """直接代码块搜索类"""
    
    def __init__(self):
        """初始化PostgreSQL存储"""
        try:
            self.postgresql_storage = PostgreSQLStorage()
            logger.info("CodeBlockSearch初始化成功")
        except Exception as e:
            logger.error(f"CodeBlockSearch初始化失败: {e}")
            raise
    
    def get_code_block_by_import_path_and_method_name(self, import_path: str, method_name: str) -> Optional[Dict[str, Any]]:
        """
        根据import路径和方法名查找对应的代码内容
        
        Args:
            import_path: import路径，例如 "content_update_daemon.main"
            method_name: 方法名，例如 "Schedule"
            
        Returns:
            包含代码内容和相关信息的字典，如果未找到则返回None
        """
        try:
            # 首先通过路径映射获取服务名
            service_name = self.path_service_name_mapping(import_path)
            if not service_name:
                logger.warning(f"无法从路径获取服务名: {import_path}")
                return None
            
            # 解析import路径
            path_parts = import_path.split('/')
            
            if len(path_parts) < 2:
                logger.warning(f"import路径格式不正确: {import_path}")
                return None
            
            # 提取包名和类名
            package_name = path_parts[1] if len(path_parts) > 1 else None
            class_name = path_parts[2] if len(path_parts) > 2 else None
            
            # 使用code_query_functions中的方法查找代码
            result = get_code_by_qualified_name(
                service_name=service_name,
                package_name=package_name,
                class_name=class_name,
                method_name=method_name
            )
            
            if result:
                logger.info(f"找到代码块: {import_path}.{method_name}")
                return result
            else:
                # 如果没找到，尝试不使用类名查找
                if class_name:
                    result = get_code_by_qualified_name(
                        service_name=service_name,
                        package_name=package_name,
                        class_name=None,
                        method_name=method_name
                    )
                    
                    if result:
                        logger.info(f"找到代码块（无类名）: {service_name}.{package_name}.{method_name}")
                        return result
                
                logger.info(f"未找到代码块: {import_path}.{method_name}")
                return None
                
        except Exception as e:
            logger.error(f"查找代码块失败: {e}")
            return None

    def path_service_name_mapping(self, path: str) -> Optional[str]:
        """
        根据import路径映射服务名
        
        Args:
            path: import路径，例如 "content_update_daemon.main"
            
        Returns:
            服务名，如果未找到则返回None
        """
        try:
            
            if 'application' not in path:
                logger.debug(f"路径中未找到application: {path}")
                return None
            else:
                # 将点分隔的路径转换为斜杠分隔的路径
                normalized_path = path.replace('.', '/')
                
                # 找到application的起始位置
                app_index = normalized_path.find('application')
                if app_index == -1:
                    return None
                
                # 提取从application开始的路径部分
                app_path = normalized_path[app_index:]
                # 从三层嵌套开始匹配
                path_parts = app_path.split('/')
                if len(path_parts) >= 3:  # application/group/service_name
                    # 尝试不同层级的匹配
                    for i in range(3, len(path_parts) + 1):
                        partial_path = '/'.join(path_parts[:i])
                        service_name = self.postgresql_storage.get_service_by_file_path(partial_path)
                        if service_name:
                            logger.info(f"路径部分匹配成功: {partial_path} -> {service_name}")
                            return service_name
                
                logger.debug(f"未找到路径映射: {path}")
                return None
                
        except Exception as e:
            logger.error(f"路径服务名映射失败: {e}")
            return None
    
    def search_by_node_name(self, node_name: str) -> Optional[Dict[str, Any]]:
        """
        直接根据节点名称查找代码块
        
        Args:
            node_name: 完整的节点名称，例如 "content_update_daemon.main.Scheduler.Schedule"
            
        Returns:
            包含代码内容和相关信息的字典，如果未找到则返回None
        """
        return self.postgresql_storage.search_by_node_name(node_name)


# 便捷函数
def get_code_block_by_import_path_and_method_name(import_path: str, method_name: str) -> Optional[Dict[str, Any]]:
    """
    根据import路径和方法名查找对应的代码内容的便捷函数
    
    Args:
        import_path: import路径
        method_name: 方法名
        
    Returns:
        包含代码内容和相关信息的字典，如果未找到则返回None
    """
    return retriver.get_code_block_by_import_path_and_method_name(import_path, method_name)

retriver = CodeBlockSearch()


# 实现一个实例
if __name__ == "__main__":
    # 测试示例
    print("test")