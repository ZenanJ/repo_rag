# 数据库状态管理器
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import contextmanager
import psycopg2
from psycopg2.extras import RealDictCursor
from dbutils.pooled_db import PooledDB

from app.config import config
from app.utils.logger import get_logger

logger = get_logger(__name__)

class DatabaseStatusManager:
    """数据库状态管理器 - 替代JSON文件的状态管理"""
    
    def __init__(self):
        self.connection_pool = None
        self._init_connection_pool()
        self._ensure_tables_exist()
    
    def _init_connection_pool(self):
        """初始化数据库连接池"""
        try:
            self.connection_pool = PooledDB(
                creator=psycopg2,
                maxconnections=6,
                mincached=1,
                maxcached=4,
                blocking=True,
                maxusage=None,
                setsession=[],
                host=config.postgresql_host,
                port=config.postgresql_port,
                user=config.postgresql_username,
                password=config.postgresql_password,
                database=config.postgresql_database
            )
            logger.info(f"数据库状态管理器连接池初始化成功: {config.postgresql_host}:{config.postgresql_port}/{config.postgresql_database}")
        except Exception as e:
            logger.error(f"数据库状态管理器连接池初始化失败: {e}")
            raise
    
    @contextmanager
    def get_connection(self):
        """获取数据库连接的上下文管理器"""
        conn = None
        try:
            conn = self.connection_pool.connection()
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"数据库操作失败: {e}")
            raise
        finally:
            if conn:
                conn.close()
    
    def _ensure_tables_exist(self):
        """确保所需的数据表存在"""
        # 创建微服务索引状态表
        create_index_status_table_sql = """
        CREATE TABLE IF NOT EXISTS microservice_index_status (
            id SERIAL PRIMARY KEY,
            service_name VARCHAR(200) UNIQUE NOT NULL,
            status VARCHAR(50) NOT NULL DEFAULT 'pending',  -- pending, building, completed, failed
            start_time TIMESTAMP,
            end_time TIMESTAMP,
            file_count INTEGER DEFAULT 0,
            node_count INTEGER DEFAULT 0,
            chunk_count INTEGER DEFAULT 0,
            git_version VARCHAR(100),  -- Git版本号/提交哈希
            error_message TEXT,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        # 为已存在的表添加git_version列（如果不存在）
        add_git_version_column_sql = """
        DO $$ 
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                          WHERE table_name='microservice_index_status' AND column_name='git_version') THEN
                ALTER TABLE microservice_index_status ADD COLUMN git_version VARCHAR(100);
            END IF;
        END $$;
        """
        
        # 创建文件服务映射表
        create_file_mapping_table_sql = """
        CREATE TABLE IF NOT EXISTS file_service_mapping (
            id SERIAL PRIMARY KEY,
            file_path VARCHAR(1000) NOT NULL,
            service_name VARCHAR(200) NOT NULL,
            file_hash VARCHAR(64),  -- 文件内容哈希，用于检测文件变更
            last_modified TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(file_path, service_name)
        );
        """
        
        # 创建索引
        create_indexes_sql = [
            "CREATE INDEX IF NOT EXISTS idx_microservice_status ON microservice_index_status(status);",
            "CREATE INDEX IF NOT EXISTS idx_microservice_updated ON microservice_index_status(last_updated);",
            "CREATE INDEX IF NOT EXISTS idx_file_mapping_service ON file_service_mapping(service_name);",
            "CREATE INDEX IF NOT EXISTS idx_file_mapping_path ON file_service_mapping(file_path);"
        ]
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    # 创建表
                    cursor.execute(create_index_status_table_sql)
                    cursor.execute(create_file_mapping_table_sql)
                    
                    # 添加git_version列（如果不存在）
                    cursor.execute(add_git_version_column_sql)
                    
                    # 创建索引
                    for index_sql in create_indexes_sql:
                        cursor.execute(index_sql)
                    
                    conn.commit()
                    logger.info("数据库状态管理表创建成功或已存在")
        except Exception as e:
            logger.error(f"创建数据库状态管理表失败: {e}")
            raise
    
    # ==================== 微服务索引状态管理 ====================
    
    def mark_microservice_started(self, service_name: str, file_count: int = 0, git_version: str = None):
        """标记微服务开始索引构建"""
        sql = """
        INSERT INTO microservice_index_status 
        (service_name, status, start_time, file_count, git_version, last_updated)
        VALUES (%(service_name)s, 'building', %(start_time)s, %(file_count)s, %(git_version)s, %(last_updated)s)
        ON CONFLICT (service_name) DO UPDATE SET
            status = 'building',
            start_time = %(start_time)s,
            end_time = NULL,
            file_count = %(file_count)s,
            node_count = 0,
            chunk_count = 0,
            git_version = %(git_version)s,
            error_message = NULL,
            last_updated = %(last_updated)s
        """
        
        now = datetime.now()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, {
                        'service_name': service_name,
                        'start_time': now,
                        'file_count': file_count,
                        'git_version': git_version,
                        'last_updated': now
                    })
                    conn.commit()
                    logger.info(f"标记微服务 {service_name} 开始索引构建 (Git版本: {git_version})")
        except Exception as e:
            logger.error(f"标记微服务开始构建失败: {e}")
            raise
    
    def mark_microservice_completed(self, service_name: str, node_count: int = 0, chunk_count: int = 0, git_version: str = None):
        """标记微服务索引构建完成"""
        sql = """
        INSERT INTO microservice_index_status 
        (service_name, status, start_time, end_time, node_count, chunk_count, git_version, last_updated)
        VALUES (%(service_name)s, 'completed', %(now)s, %(now)s, %(node_count)s, %(chunk_count)s, %(git_version)s, %(now)s)
        ON CONFLICT (service_name) DO UPDATE SET
            status = 'completed',
            end_time = %(now)s,
            node_count = %(node_count)s,
            chunk_count = %(chunk_count)s,
            git_version = COALESCE(%(git_version)s, microservice_index_status.git_version),
            error_message = NULL,
            last_updated = %(now)s
        """
        
        now = datetime.now()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, {
                        'service_name': service_name,
                        'node_count': node_count,
                        'chunk_count': chunk_count,
                        'git_version': git_version,
                        'now': now
                    })
                    conn.commit()
                    logger.info(f"标记微服务 {service_name} 索引构建完成 (Git版本: {git_version})")
        except Exception as e:
            logger.error(f"标记微服务构建完成失败: {e}")
            raise
    
    def mark_microservice_failed(self, service_name: str, error_message: str, git_version: str = None):
        """标记微服务索引构建失败"""
        sql = """
        INSERT INTO microservice_index_status 
        (service_name, status, start_time, end_time, error_message, git_version, last_updated)
        VALUES (%(service_name)s, 'failed', %(now)s, %(now)s, %(error_message)s, %(git_version)s, %(now)s)
        ON CONFLICT (service_name) DO UPDATE SET
            status = 'failed',
            end_time = %(now)s,
            error_message = %(error_message)s,
            git_version = COALESCE(%(git_version)s, microservice_index_status.git_version),
            last_updated = %(now)s
        """
        
        now = datetime.now()
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, {
                        'service_name': service_name,
                        'error_message': error_message,
                        'git_version': git_version,
                        'now': now
                    })
                    conn.commit()
                    logger.info(f"标记微服务 {service_name} 索引构建失败 (Git版本: {git_version})")
        except Exception as e:
            logger.error(f"标记微服务构建失败失败: {e}")
            raise
    
    def get_microservice_status(self, service_name: str = None) -> Dict:
        """获取微服务状态信息"""
        if service_name:
            sql = "SELECT * FROM microservice_index_status WHERE service_name = %s"
            params = (service_name,)
        else:
            sql = "SELECT * FROM microservice_index_status ORDER BY last_updated DESC"
            params = ()
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(sql, params)
                    if service_name:
                        result = cursor.fetchone()
                        return dict(result) if result else {}
                    else:
                        results = cursor.fetchall()
                        return {
                            'microservices': {row['service_name']: dict(row) for row in results},
                            'global_stats': self._calculate_global_stats(results)
                        }
        except Exception as e:
            logger.error(f"获取微服务状态失败: {e}")
            return {}
    
    def _calculate_global_stats(self, microservices: List[Dict]) -> Dict:
        """计算全局统计信息"""
        total = len(microservices)
        completed = len([s for s in microservices if s['status'] == 'completed'])
        failed = len([s for s in microservices if s['status'] == 'failed'])
        building = len([s for s in microservices if s['status'] == 'building'])
        
        return {
            'total_microservices': total,
            'indexed_microservices': completed,
            'failed_microservices': failed,
            'building_microservices': building
        }
    
    def get_pending_microservices(self) -> List[str]:
        """获取未完成索引的微服务列表"""
        sql = "SELECT service_name FROM microservice_index_status WHERE status IN ('building', 'failed', 'pending')"
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql)
                    return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"获取待处理微服务列表失败: {e}")
            return []
    
    def get_completed_microservices(self) -> List[str]:
        """获取已完成索引的微服务列表"""
        sql = "SELECT service_name FROM microservice_index_status WHERE status = 'completed'"
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql)
                    return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"获取已完成微服务列表失败: {e}")
            return []
    
    def reset_microservice_status(self, service_name: str = None):
        """重置微服务状态"""
        if service_name:
            sql = "DELETE FROM microservice_index_status WHERE service_name = %s"
            params = (service_name,)
        else:
            sql = "DELETE FROM microservice_index_status"
            params = ()
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, params)
                    conn.commit()
                    if service_name:
                        logger.info(f"重置微服务 {service_name} 状态")
                    else:
                        logger.info("重置所有微服务状态")
        except Exception as e:
            logger.error(f"重置微服务状态失败: {e}")
            raise
    
    # ==================== 文件服务映射管理 ====================
    
    def add_file_service_mapping(self, file_path: str, service_name: str, file_hash: str = None):
        """添加文件与服务的映射关系"""
        sql = """
        INSERT INTO file_service_mapping (file_path, service_name, file_hash, updated_at)
        VALUES (%(file_path)s, %(service_name)s, %(file_hash)s, %(updated_at)s)
        ON CONFLICT (file_path, service_name) DO UPDATE SET
            file_hash = %(file_hash)s,
            updated_at = %(updated_at)s
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, {
                        'file_path': file_path,
                        'service_name': service_name,
                        'file_hash': file_hash,
                        'updated_at': datetime.now()
                    })
                    conn.commit()
        except Exception as e:
            logger.error(f"添加文件服务映射失败: {e}")
            raise
    
    def get_service_by_file_path(self, file_path: str) -> Optional[str]:
        """根据文件路径获取服务名称"""
        sql = "SELECT service_name FROM file_service_mapping WHERE file_path = %s LIMIT 1"
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, (file_path,))
                    result = cursor.fetchone()
                    return result[0] if result else None
        except Exception as e:
            logger.error(f"根据文件路径获取服务名称失败: {e}")
            return None
    
    def get_files_by_service(self, service_name: str) -> List[str]:
        """根据服务名称获取文件列表"""
        sql = "SELECT file_path FROM file_service_mapping WHERE service_name = %s"
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, (service_name,))
                    return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"根据服务名称获取文件列表失败: {e}")
            return []
    
    def remove_file_service_mapping(self, file_path: str = None, service_name: str = None):
        """删除文件服务映射"""
        if file_path and service_name:
            sql = "DELETE FROM file_service_mapping WHERE file_path = %s AND service_name = %s"
            params = (file_path, service_name)
        elif file_path:
            sql = "DELETE FROM file_service_mapping WHERE file_path = %s"
            params = (file_path,)
        elif service_name:
            sql = "DELETE FROM file_service_mapping WHERE service_name = %s"
            params = (service_name,)
        else:
            sql = "DELETE FROM file_service_mapping"
            params = ()
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, params)
                    conn.commit()
                    logger.info(f"删除文件服务映射: file_path={file_path}, service_name={service_name}")
        except Exception as e:
            logger.error(f"删除文件服务映射失败: {e}")
            raise
    
    def print_status_summary(self):
        """打印状态摘要"""
        status_data = self.get_microservice_status()
        stats = status_data.get('global_stats', {})
        microservices = status_data.get('microservices', {})
        
        print(f"\n=== 微服务索引状态摘要 (数据库版本) ===")
        print(f"总微服务数: {stats.get('total_microservices', 0)}")
        print(f"已完成索引: {stats.get('indexed_microservices', 0)}")
        print(f"构建失败: {stats.get('failed_microservices', 0)}")
        print(f"正在构建: {stats.get('building_microservices', 0)}")
        
        # 显示详细状态
        print(f"\n=== 详细状态 ===")
        for service_name, status in microservices.items():
            status_icon = {
                "completed": "✅",
                "building": "🔄",
                "failed": "❌",
                "pending": "⏳"
            }.get(status["status"], "❓")
            
            print(f"{status_icon} {service_name}: {status['status']}")
            if status["status"] == "completed":
                print(f"   📁 文件: {status['file_count']}, 🔍 节点: {status['node_count']}, 📝 块: {status['chunk_count']}")
            elif status["status"] == "failed" and status["error_message"]:
                print(f"   ❗ 错误: {status['error_message'][:100]}...")
    
    def reset_status(self, service_name: str = None):
        """重置状态 - reset_microservice_status的别名"""
        return self.reset_microservice_status(service_name)
    
    def close(self):
        """关闭连接池"""
        if self.connection_pool:
            self.connection_pool.close()
            logger.info("数据库状态管理器连接池已关闭")