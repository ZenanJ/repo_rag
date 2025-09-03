# 微服务索引状态管理
import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

from app.config import config
from app.data.database_status_manager import DatabaseStatusManager

class MicroserviceIndexStatus:
    """微服务索引状态管理器"""
    
    def __init__(self, status_file_path: str = None, use_database: bool = None):
        """初始化状态管理器
        
        Args:
            status_file_path: 状态文件路径，默认为项目根目录下的microservice_index_status.json
            use_database: 是否使用数据库存储，默认根据配置决定
        """
        # 决定使用数据库还是文件存储
        if use_database is None:
            self.use_database = config.vector_db_type == "postgresql"
        else:
            self.use_database = use_database
        
        if self.use_database:
            # 使用数据库存储
            self.db_manager = DatabaseStatusManager()
            self.status_file_path = None
            self.status_data = None
        else:
            # 使用文件存储
            self.db_manager = None
            if status_file_path is None:
                # 默认状态文件路径
                project_root = Path(__file__).parent.parent.parent
                self.status_file_path = project_root / "microservice_index_status.json"
            else:
                self.status_file_path = Path(status_file_path)
            
            # 确保目录存在
            self.status_file_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 加载现有状态
            self.status_data = self._load_status()
    
    def _load_status(self) -> Dict:
        """加载状态文件"""
        if self.status_file_path.exists():
            try:
                with open(self.status_file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                pass
        
        # 返回默认状态结构
        return {
            "last_updated": None,
            "microservices": {},
            "global_stats": {
                "total_microservices": 0,
                "indexed_microservices": 0,
                "failed_microservices": 0
            }
        }
    
    def _save_status(self):
        """保存状态到文件"""
        try:
            with open(self.status_file_path, 'w', encoding='utf-8') as f:
                json.dump(self.status_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Warning: Failed to save microservice index status: {e}")
    
    def mark_microservice_started(self, service_name: str, file_count: int = 0, git_version: str = None):
        """标记微服务开始索引构建
        
        Args:
            service_name: 微服务名称
            file_count: 文件数量
            git_version: Git版本号/提交哈希
        """
        if self.use_database:
            self.db_manager.mark_microservice_started(service_name, file_count, git_version)
        else:
            self.status_data["microservices"][service_name] = {
                "status": "building",
                "start_time": datetime.now().isoformat(),
                "end_time": None,
                "file_count": file_count,
                "node_count": 0,
                "chunk_count": 0,
                "git_version": git_version,
                "error_message": None,
                "last_updated": datetime.now().isoformat()
            }
            self._update_global_stats()
            self._save_status()
    
    def mark_microservice_completed(self, service_name: str, node_count: int = 0, chunk_count: int = 0, git_version: str = None):
        """标记微服务索引构建完成
        
        Args:
            service_name: 微服务名称
            node_count: 节点数量
            chunk_count: 块数量
            git_version: Git版本号/提交哈希
        """
        if self.use_database:
            self.db_manager.mark_microservice_completed(service_name, node_count, chunk_count, git_version)
        else:
            if service_name in self.status_data["microservices"]:
                update_data = {
                    "status": "completed",
                    "end_time": datetime.now().isoformat(),
                    "node_count": node_count,
                    "chunk_count": chunk_count,
                    "last_updated": datetime.now().isoformat()
                }
                if git_version is not None:
                    update_data["git_version"] = git_version
                self.status_data["microservices"][service_name].update(update_data)
            else:
                # 如果之前没有记录，创建新记录
                self.status_data["microservices"][service_name] = {
                    "status": "completed",
                    "start_time": datetime.now().isoformat(),
                    "end_time": datetime.now().isoformat(),
                    "file_count": 0,
                    "node_count": node_count,
                    "chunk_count": chunk_count,
                    "git_version": git_version,
                    "error_message": None,
                    "last_updated": datetime.now().isoformat()
                }
            self._update_global_stats()
            self._save_status()
    
    def mark_microservice_failed(self, service_name: str, error_message: str, git_version: str = None):
        """标记微服务索引构建失败
        
        Args:
            service_name: 微服务名称
            error_message: 错误信息
            git_version: Git版本号/提交哈希
        """
        if self.use_database:
            self.db_manager.mark_microservice_failed(service_name, error_message, git_version)
        else:
            if service_name in self.status_data["microservices"]:
                update_data = {
                    "status": "failed",
                    "end_time": datetime.now().isoformat(),
                    "error_message": error_message,
                    "last_updated": datetime.now().isoformat()
                }
                if git_version is not None:
                    update_data["git_version"] = git_version
                self.status_data["microservices"][service_name].update(update_data)
            else:
                # 如果之前没有记录，创建新记录
                self.status_data["microservices"][service_name] = {
                    "status": "failed",
                    "start_time": datetime.now().isoformat(),
                    "end_time": datetime.now().isoformat(),
                    "file_count": 0,
                    "node_count": 0,
                    "chunk_count": 0,
                    "git_version": git_version,
                    "error_message": error_message,
                    "last_updated": datetime.now().isoformat()
                }
            self._update_global_stats()
            self._save_status()
    
    def _update_global_stats(self):
        """更新全局统计信息"""
        microservices = self.status_data["microservices"]
        total = len(microservices)
        indexed = len([s for s in microservices.values() if s["status"] == "completed"])
        failed = len([s for s in microservices.values() if s["status"] == "failed"])
        
        self.status_data["global_stats"] = {
            "total_microservices": total,
            "indexed_microservices": indexed,
            "failed_microservices": failed
        }
        self.status_data["last_updated"] = datetime.now().isoformat()
    
    def get_status(self, service_name: str = None) -> Dict:
        """获取状态信息
        
        Args:
            service_name: 微服务名称，如果为None则返回所有状态
        
        Returns:
            状态信息字典
        """
        if self.use_database:
            if service_name:
                return self.db_manager.get_microservice_status(service_name) or {}
            else:
                return self.db_manager.get_microservice_status()
        else:
            if service_name:
                return self.status_data["microservices"].get(service_name, {})
            return self.status_data
    
    def get_microservice_status(self, service_name: str) -> Optional[Dict]:
        """获取微服务状态
        
        Args:
            service_name: 微服务名称
            
        Returns:
            微服务状态信息，如果不存在返回None
        """
        if self.use_database:
            return self.db_manager.get_microservice_status(service_name)
        else:
            return self.status_data["microservices"].get(service_name)
    
    def get_pending_microservices(self) -> List[str]:
        """获取未完成索引的微服务列表
        
        Returns:
            未完成索引的微服务名称列表
        """
        if self.use_database:
            return self.db_manager.get_pending_microservices()
        else:
            pending = []
            for service_name, status_info in self.status_data["microservices"].items():
                if status_info["status"] in ["building", "failed"]:
                    pending.append(service_name)
            return pending
    
    def get_completed_microservices(self) -> List[str]:
        """获取已完成索引的微服务列表
        
        Returns:
            已完成索引的微服务名称列表
        """
        if self.use_database:
            return self.db_manager.get_completed_microservices()
        else:
            completed = []
            for service_name, status_info in self.status_data["microservices"].items():
                if status_info["status"] == "completed":
                    completed.append(service_name)
            return completed
    
    def print_status_summary(self):
        """打印状态摘要"""
        if self.use_database:
            self.db_manager.print_status_summary()
        else:
            stats = self.status_data["global_stats"]
            print(f"\n=== 微服务索引状态摘要 ===")
            print(f"总微服务数: {stats['total_microservices']}")
            print(f"已完成索引: {stats['indexed_microservices']}")
            print(f"构建失败: {stats['failed_microservices']}")
            print(f"正在构建: {stats['total_microservices'] - stats['indexed_microservices'] - stats['failed_microservices']}")
            
            if self.status_data["last_updated"]:
                print(f"最后更新: {self.status_data['last_updated']}")
            
            # 显示详细状态
            print(f"\n=== 详细状态 ===")
            for service_name, status in self.status_data["microservices"].items():
                status_icon = {
                    "completed": "✅",
                    "building": "🔄",
                    "failed": "❌"
                }.get(status["status"], "❓")
                
                print(f"{status_icon} {service_name}: {status['status']}")
                if status["status"] == "completed":
                    print(f"   📁 文件: {status['file_count']}, 🔍 节点: {status['node_count']}, 📝 块: {status['chunk_count']}")
                elif status["status"] == "failed" and status["error_message"]:
                    print(f"   ❗ 错误: {status['error_message'][:100]}...")
    
    def reset_status(self, service_name: str = None):
        """重置状态
        
        Args:
            service_name: 微服务名称，如果为None则重置所有状态
        """
        if self.use_database:
            self.db_manager.reset_status(service_name)
        else:
            if service_name:
                # 重置特定微服务状态
                if service_name in self.status_data["microservices"]:
                    del self.status_data["microservices"][service_name]
                    self._update_global_stats()
                    self._save_status()
                    print(f"已重置微服务 {service_name} 的状态")
                else:
                    print(f"微服务 {service_name} 不存在")
            else:
                # 重置所有状态
                self.status_data = {
                    "last_updated": None,
                    "microservices": {},
                    "global_stats": {
                        "total_microservices": 0,
                        "indexed_microservices": 0,
                        "failed_microservices": 0
                    }
                }
                self._save_status()
                print("已重置所有微服务状态")
    
    def close(self):
        """关闭资源"""
        if self.use_database and self.db_manager:
            self.db_manager.close()