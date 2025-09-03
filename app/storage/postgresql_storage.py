# PostgreSQL存储实现
import json
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import asdict
import psycopg2
from psycopg2.extras import RealDictCursor, Json
from contextlib import contextmanager
from dbutils.pooled_db import PooledDB

from app.config import config
from app.data.preprocessor import CodeChunk
from app.utils.logger import get_logger


logger = get_logger(__name__)

class PostgreSQLStorage:
    """PostgreSQL存储管理器"""
    
    def __init__(self, table_name: str = "code_signature_table"):
        self.table_name = table_name
        self.connection_pool = None
        self._init_connection_pool()
        self._ensure_table_exists()
    
    def _init_connection_pool(self):
        """初始化数据库连接池"""
        try:
            self.connection_pool = PooledDB(
                creator=psycopg2,  # 使用连接数据库的模块 psycopg2
                maxconnections=6,  # 连接池允许的最大连接数，0 和 None 表示不限制连接数
                mincached=1,       # 初始化时，链接池中至少创建的空闲的链接，0 表示不创建
                maxcached=4,       # 链接池中最多闲置的链接，0 和 None 不限制
                blocking=True,     # 连接池中如果没有可用连接后，是否阻塞等待。True，等待；False，不等待然后报错
                maxusage=None,     # 一个链接最多被重复使用的次数，None 表示无限制
                setsession=[],     # 开始会话前执行的命令列表
                host=config.postgresql_host,
                port=config.postgresql_port,
                user=config.postgresql_username,
                password=config.postgresql_password,
                database=config.postgresql_database
            )
            logger.info(f"PostgreSQL连接池初始化成功: {config.postgresql_host}:{config.postgresql_port}/{config.postgresql_database}")
        except Exception as e:
            logger.error(f"PostgreSQL连接池初始化失败: {e}")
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
    
    def _ensure_table_exists(self):
        """确保数据表存在"""
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id SERIAL PRIMARY KEY,
            chunk_id VARCHAR(255) UNIQUE NOT NULL,
            node_name VARCHAR(500),
            content TEXT NOT NULL,
            file_path VARCHAR(1000) NOT NULL,
            language VARCHAR(50),
            node_type VARCHAR(100),
            microservice_name VARCHAR(200),
            token_count INTEGER DEFAULT 0,
            
            -- 文件级别元数据
            file_imports JSONB,
            file_constants JSONB,
            file_variables JSONB,
            file_package VARCHAR(200),
            
            -- 节点级别元数据
            class_name VARCHAR(200),
            function_name VARCHAR(200),
            method_calls JSONB,
            dependencies JSONB,
            complexity_score FLOAT,
            
            -- 行号信息
            start_line INTEGER,
            end_line INTEGER,
            
            -- 时间戳
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(create_table_sql)
                    conn.commit()
                    logger.info(f"数据表 {self.table_name} 创建成功或已存在")
        except Exception as e:
            logger.error(f"创建数据表失败: {e}")
            raise
    
    def store_chunks(self, chunks: List[CodeChunk]) -> bool:
        """存储代码块列表"""
        if not chunks:
            logger.warning("没有代码块需要存储")
            return True
        
        insert_sql = f"""
        INSERT INTO {self.table_name} (
            chunk_id, node_name, content, file_path, language, node_type,
            microservice_name, token_count, file_imports, file_constants,
            file_variables, file_package, class_name, function_name,
            method_calls, dependencies, complexity_score, start_line, end_line
        ) VALUES (
            %(chunk_id)s, %(node_name)s, %(content)s, %(file_path)s, %(language)s, %(node_type)s,
            %(microservice_name)s, %(token_count)s, %(file_imports)s, %(file_constants)s,
            %(file_variables)s, %(file_package)s, %(class_name)s, %(function_name)s,
            %(method_calls)s, %(dependencies)s, %(complexity_score)s, %(start_line)s, %(end_line)s
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            node_name = EXCLUDED.node_name,
            content = EXCLUDED.content,
            file_path = EXCLUDED.file_path,
            language = EXCLUDED.language,
            node_type = EXCLUDED.node_type,
            microservice_name = EXCLUDED.microservice_name,
            token_count = EXCLUDED.token_count,
            file_imports = EXCLUDED.file_imports,
            file_constants = EXCLUDED.file_constants,
            file_variables = EXCLUDED.file_variables,
            file_package = EXCLUDED.file_package,
            class_name = EXCLUDED.class_name,
            function_name = EXCLUDED.function_name,
            method_calls = EXCLUDED.method_calls,
            dependencies = EXCLUDED.dependencies,
            complexity_score = EXCLUDED.complexity_score,
            start_line = EXCLUDED.start_line,
            end_line = EXCLUDED.end_line,
            updated_at = CURRENT_TIMESTAMP
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    # 准备批量插入数据
                    chunk_data = []
                    for chunk in chunks:
                        data = {
                            'chunk_id': chunk.chunk_id,
                            'node_name': chunk.metadata.get('node_name'),
                            'content': chunk.content,
                            'file_path': chunk.metadata.get('file_path', ''),
                            'language': chunk.metadata.get('language'),
                            'node_type': chunk.metadata.get('node_type'),
                            'microservice_name': chunk.metadata.get('microservice_name'),
                            'token_count': chunk.token_count,
                            'file_imports': Json(chunk.metadata.get('file_imports')),
                            'file_constants': Json(chunk.metadata.get('file_constants')),
                            'file_variables': Json(chunk.metadata.get('file_variables')),
                            'file_package': chunk.metadata.get('file_package'),
                            'class_name': chunk.metadata.get('class_name'),
                            'function_name': chunk.metadata.get('original_name'),
                            'method_calls': Json(chunk.metadata.get('method_calls')),
                            'dependencies': Json(chunk.metadata.get('dependencies')),
                            'complexity_score': chunk.metadata.get('complexity_score'),
                            'start_line': chunk.metadata.get('start_line'),
                            'end_line': chunk.metadata.get('end_line')
                        }
                        chunk_data.append(data)
                    
                    # 批量执行插入
                    cursor.executemany(insert_sql, chunk_data)
                    conn.commit()
                    
                    logger.info(f"成功存储 {len(chunks)} 个代码块到PostgreSQL")
                    return True
                    
        except Exception as e:
            logger.error(f"存储代码块失败: {e}")
            return False
    
    def search_chunks(
        self, 
        query: str = None,
        microservice_name: str = None,
        language: str = None,
        node_type: str = None,
        file_path: str = None,
        limit: int = 10,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """搜索代码块"""
        
        # 构建WHERE条件
        where_conditions = []
        params = {}
        
        if query:
            where_conditions.append("(content ILIKE %(query)s OR node_name ILIKE %(query)s)")
            params['query'] = f"%{query}%"
        
        if microservice_name:
            where_conditions.append("microservice_name = %(microservice_name)s")
            params['microservice_name'] = microservice_name
        
        if language:
            where_conditions.append("language = %(language)s")
            params['language'] = language
        
        if node_type:
            where_conditions.append("node_type = %(node_type)s")
            params['node_type'] = node_type
        
        if file_path:
            where_conditions.append("file_path ILIKE %(file_path)s")
            params['file_path'] = f"%{file_path}%"
        
        where_clause = "WHERE " + " AND ".join(where_conditions) if where_conditions else ""
        
        search_sql = f"""
        SELECT * FROM {self.table_name}
        {where_clause}
        ORDER BY created_at DESC
        LIMIT %(limit)s OFFSET %(offset)s
        """
        
        params.update({'limit': limit, 'offset': offset})
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(search_sql, params)
                    results = cursor.fetchall()
                    
                    # 转换为字典列表
                    return [dict(row) for row in results]
                    
        except Exception as e:
            logger.error(f"搜索代码块失败: {e}")
            return []
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """根据chunk_id获取代码块"""
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(
                        f"SELECT * FROM {self.table_name} WHERE chunk_id = %s",
                        (chunk_id,)
                    )
                    result = cursor.fetchone()
                    return dict(result) if result else None
                    
        except Exception as e:
            logger.error(f"获取代码块失败: {e}")
            return None
    
    def delete_chunks_by_file(self, file_path: str) -> bool:
        """删除指定文件的所有代码块"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        f"DELETE FROM {self.table_name} WHERE file_path = %s",
                        (file_path,)
                    )
                    deleted_count = cursor.rowcount
                    conn.commit()
                    
                    logger.info(f"删除文件 {file_path} 的 {deleted_count} 个代码块")
                    return True
                    
        except Exception as e:
            logger.error(f"删除代码块失败: {e}")
            return False
    
    def delete_chunks_by_microservice(self, microservice_name: str) -> bool:
        """删除指定微服务的所有代码块"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        f"DELETE FROM {self.table_name} WHERE microservice_name = %s",
                        (microservice_name,)
                    )
                    deleted_count = cursor.rowcount
                    conn.commit()
                    
                    logger.info(f"删除微服务 {microservice_name} 的 {deleted_count} 个代码块")
                    return True
                    
        except Exception as e:
            logger.error(f"删除代码块失败: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取存储统计信息"""
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    # 总体统计
                    cursor.execute(f"""
                        SELECT 
                            COUNT(*) as total_chunks,
                            COUNT(DISTINCT file_path) as total_files,
                            COUNT(DISTINCT microservice_name) as total_microservices,
                            COUNT(DISTINCT language) as total_languages,
                            AVG(token_count) as avg_token_count,
                            SUM(token_count) as total_tokens
                        FROM {self.table_name}
                    """)
                    overall_stats = dict(cursor.fetchone())
                    
                    # 按微服务统计
                    cursor.execute(f"""
                        SELECT 
                            microservice_name,
                            COUNT(*) as chunk_count,
                            COUNT(DISTINCT file_path) as file_count
                        FROM {self.table_name}
                        WHERE microservice_name IS NOT NULL
                        GROUP BY microservice_name
                        ORDER BY chunk_count DESC
                    """)
                    microservice_stats = [dict(row) for row in cursor.fetchall()]
                    
                    # 按语言统计
                    cursor.execute(f"""
                        SELECT 
                            language,
                            COUNT(*) as chunk_count,
                            COUNT(DISTINCT file_path) as file_count
                        FROM {self.table_name}
                        WHERE language IS NOT NULL
                        GROUP BY language
                        ORDER BY chunk_count DESC
                    """)
                    language_stats = [dict(row) for row in cursor.fetchall()]
                    
                    return {
                        'overall': overall_stats,
                        'by_microservice': microservice_stats,
                        'by_language': language_stats
                    }
                    
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {}
    
    def get_code_by_file_and_line(self, file_path: str, line_number: int) -> Optional[Dict[str, Any]]:
        """
        根据文件路径和行号查找对应的代码内容
        
        Args:
            file_path: 文件路径
            line_number: 行号
            
        Returns:
            包含代码内容和相关信息的字典，如果未找到则返回None
        """
        try:

            # 如果路径以application开头，就要在前面拼接workspace/backend/
            if file_path.startswith('application'):
                file_path = 'workspace/backend/' + file_path

            query_sql = f"""
            SELECT node_name, content, file_path, language, node_type,
                   microservice_name, class_name, function_name, start_line, end_line,
                   file_package
            FROM {self.table_name}
            WHERE file_path = %s AND start_line <= %s AND end_line >= %s
            ORDER BY (end_line - start_line) ASC
            LIMIT 1
            """
            
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(query_sql, (file_path, line_number, line_number))
                    result = cursor.fetchone()
                    
                    if result:
                        logger.info(f"找到代码块: {file_path}:{line_number}")
                        return dict(result)
                    else:
                        logger.info(f"未找到代码块: {file_path}:{line_number}")
                        return None
                        
        except Exception as e:
            logger.error(f"查找代码块失败: {e}")
            return None
    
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
        try:
            # 构建qualified name
            if class_name:
                qualified_name = f"{service_name}.{package_name}.{class_name}.{method_name}"
            else:
                qualified_name = f"{service_name}.{package_name}.{method_name}"
            
            query_sql = f"""
            SELECT chunk_id, node_name, content, file_path, language, node_type,
                   microservice_name, class_name, function_name, start_line, end_line,
                   file_package, method_calls, dependencies, complexity_score,
                   created_at, updated_at
            FROM {self.table_name}
            WHERE node_name = %s
            ORDER BY updated_at DESC
            LIMIT 1
            """
            
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(query_sql, (qualified_name,))
                    result = cursor.fetchone()
                    
                    if result:
                        logger.info(f"找到代码块: {qualified_name}")
                        return dict(result)
                    else:
                        logger.info(f"未找到代码块: {qualified_name}")
                        return None
                        
        except Exception as e:
            logger.error(f"查找代码块失败: {e}")
            return None
    
    def get_service_by_file_path(self, file_path: str) -> Optional[str]:
        """
        根据文件路径查找对应的服务名
        
        Args:
            file_path: 文件路径
            
        Returns:
            服务名，如果未找到则返回None
        """
        try:
            query_sql = """
            SELECT file_path, service_name 
            FROM file_service_mapping 
            WHERE file_path = %s
            ORDER BY LENGTH(file_path) DESC
            LIMIT 1
            """
            
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query_sql, (file_path,))
                    result = cursor.fetchone()
                    
                    if result and len(result) >= 2:
                        service_name = result[1]
                        logger.info(f"路径映射成功: {file_path} -> {service_name}")
                        return service_name
                    else:
                        logger.debug(f"未找到路径映射: {file_path}")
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
        try:
            query_sql = f"""
            SELECT chunk_id, node_name, content, file_path, language, node_type,
                   microservice_name, class_name, function_name, start_line, end_line,
                   file_package, method_calls, dependencies, complexity_score,
                   created_at, updated_at
            FROM {self.table_name}
            WHERE node_name = %s
            ORDER BY updated_at DESC
            LIMIT 1
            """
            
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(query_sql, (node_name,))
                    result = cursor.fetchone()
                    
                    if result:
                        logger.info(f"找到代码块: {node_name}")
                        return dict(result)
                    else:
                        logger.info(f"未找到代码块: {node_name}")
                        return None
                        
        except Exception as e:
            logger.error(f"查找代码块失败: {e}")
            return None
    
    def close(self):
        """关闭连接池"""
        if self.connection_pool:
            self.connection_pool.close()
            logger.info("PostgreSQL连接池已关闭")