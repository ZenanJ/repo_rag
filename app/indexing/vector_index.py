# Vector indexing using LlamaIndex
import os
import json
from typing import List, Dict, Optional, Any
from pathlib import Path
from tqdm import tqdm

from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.indexing.custom_embedding import CustomEmbedding

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import chromadb

from app.config import config
from app.data.preprocessor import CodeChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

class CodeVectorIndex:
    """代码向量索引管理器"""
    
    def __init__(self, collection_name: str = "code_chunks"):
        self.collection_name = collection_name
        # 配置嵌入模型以支持自定义API端点
        embedding_kwargs = {
            "api_key": config.openai_api_key,
            "model": config.embedding_model
        }
        
        # 如果使用自定义API端点，添加api_base参数
        if config.openai_api_base != "https://api.openai.com/v1":
            embedding_kwargs["api_base"] = config.openai_api_base
            logger.info(f"嵌入模型使用自定义API端点: {config.openai_api_base}")
        
        # 优先使用自定义嵌入类来支持任意模型
        if config.openai_api_base != "https://api.openai.com/v1":
            # 使用自定义嵌入类支持任意 API 端点和模型
            logger.info(f"使用自定义嵌入模型: {config.embedding_model}")
            self.embedding_model = CustomEmbedding(
                api_key=config.openai_api_key,
                api_base=config.openai_api_base,
                model_name=config.embedding_model,
                embed_batch_size=50,  # 优化批处理大小
                max_concurrent=8      # 设置最大并发数
            )
        else:
            # 使用标准 OpenAI 嵌入
            try:
                self.embedding_model = OpenAIEmbedding(**embedding_kwargs)
            except ValueError as e:
                if "is not a valid OpenAIEmbeddingModelType" in str(e):
                    # 如果模型类型验证失败，使用自定义嵌入类
                    logger.warning(f"模型 {config.embedding_model} 不在预定义列表中，使用自定义嵌入类")
                    self.embedding_model = CustomEmbedding(
                        api_key=config.openai_api_key,
                        api_base=config.openai_api_base or "https://api.openai.com/v1",
                        model_name=config.embedding_model,
                        embed_batch_size=50,  # 优化批处理大小
                        max_concurrent=8      # 设置最大并发数
                    )
                else:
                    raise e
        
        # 初始化向量存储
        self.vector_store = self._init_vector_store()
        
        # 创建存储上下文
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )
        
        self.index = None
        
    def _init_vector_store(self):
        """初始化向量存储"""
        if config.vector_db_type == "qdrant":
            return self._init_qdrant()
        elif config.vector_db_type == "chroma":
            return self._init_chroma()
        else:
            raise ValueError(f"Unsupported vector database: {config.vector_db_type}")
    
    def _init_qdrant(self):
        """初始化Qdrant向量存储"""
        try:
            client = QdrantClient(
                host=config.qdrant_host,
                port=config.qdrant_port
            )
            
            # 检查集合是否存在，不存在则创建
            collections = client.get_collections().collections
            collection_names = [col.name for col in collections]
            
            if self.collection_name not in collection_names:
                # 动态检测嵌入向量维度
                if hasattr(self.embedding_model, 'get_embedding_dimension'):
                    embedding_dim = self.embedding_model.get_embedding_dimension()
                else:
                    # 根据配置的模型设置默认维度
                    if "hunyuan" in config.embedding_model.lower():
                        embedding_dim = 1024  # hunyuan-embedding默认维度
                    else:
                        embedding_dim = 1536  # 默认OpenAI维度
                
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created Qdrant collection: {self.collection_name} with dimension: {embedding_dim}")
            
            return QdrantVectorStore(
                client=client,
                collection_name=self.collection_name
            )
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant: {e}")
            raise
    
    def _init_chroma(self):
        """初始化Chroma向量存储"""
        try:
            # 确保持久化目录存在
            persist_dir = Path(config.chroma_persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)
            
            chroma_client = chromadb.PersistentClient(
                path=str(persist_dir)
            )
            
            chroma_collection = chroma_client.get_or_create_collection(
                name=self.collection_name
            )
            
            return ChromaVectorStore(
                chroma_collection=chroma_collection
            )
        except Exception as e:
            logger.error(f"Failed to initialize Chroma: {e}")
            raise
    
    def build_index(self, chunks: List[CodeChunk]) -> VectorStoreIndex:
        """构建向量索引"""
        logger.info(f"Building vector index with {len(chunks)} chunks")
        
        # 转换为LlamaIndex文档
        documents = self._chunks_to_documents(chunks)
        
        # 创建索引
        self.index = VectorStoreIndex.from_documents(
            documents,
            storage_context=self.storage_context,
            embed_model=self.embedding_model,
            show_progress=True
        )
        
        logger.info("Vector index built successfully")
        return self.index
    
    def _chunks_to_documents(self, chunks: List[CodeChunk]) -> List[Document]:
        """将代码块转换为LlamaIndex文档"""
        documents = []
        
        # 使用进度条显示文档转换进度
        for chunk in tqdm(chunks, desc="转换为向量文档", unit="块"):
            # 创建文档
            doc = Document(
                text=chunk.content,
                metadata={
                    **chunk.metadata,
                    'chunk_id': chunk.chunk_id,
                    'token_count': chunk.token_count
                },
                doc_id=chunk.chunk_id
            )
            documents.append(doc)
        
        return documents
    
    def add_chunks(self, chunks: List[CodeChunk]):
        """向现有索引添加新的代码块"""
        if not self.index:
            logger.warning("Index not initialized, building new index")
            return self.build_index(chunks)
        
        documents = self._chunks_to_documents(chunks)
        
        for doc in documents:
            self.index.insert(doc)
        
        logger.info(f"Added {len(chunks)} chunks to index")
    
    def add_chunks_streaming(self, chunks: List[CodeChunk], batch_size: int = 50):
        """流式添加代码块，分批处理以提高效率"""
        if not self.index:
            logger.info("Index not initialized, creating new index")
            # 初始化空索引
            self.index = VectorStoreIndex.from_documents(
                [],
                storage_context=self.storage_context,
                embed_model=self.embedding_model
            )
        
        total_chunks = len(chunks)
        processed = 0
        
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i:i + batch_size]
            documents = self._chunks_to_documents(batch)
            
            # 批量插入
            for doc in documents:
                self.index.insert(doc)
            
            processed += len(batch)
            logger.info(f"Processed {processed}/{total_chunks} chunks ({processed/total_chunks*100:.1f}%)")
        
        logger.info(f"Streaming indexing completed: {total_chunks} chunks added")
    
    def load_index(self) -> Optional[VectorStoreIndex]:
        """加载已存在的索引"""
        try:
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=self.vector_store,
                embed_model=self.embedding_model
            )
            logger.info("Vector index loaded successfully")
            return self.index
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}")
            return None
    
    def search(self, query: str, top_k: int = None) -> List[Dict]:
        """向量搜索"""
        if not self.index:
            logger.error("Index not initialized")
            return []
        
        top_k = top_k or config.top_k
        
        # 创建查询引擎
        query_engine = self.index.as_query_engine(
            similarity_top_k=top_k,
            response_mode="no_text"  # 只返回节点，不生成响应
        )
        
        # 执行查询
        response = query_engine.query(query)
        
        # 提取结果
        results = []
        for node in response.source_nodes:
            result = {
                'content': node.node.text,
                'metadata': node.node.metadata,
                'score': node.score,
                'chunk_id': node.node.metadata.get('chunk_id', '')
            }
            results.append(result)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """获取索引统计信息"""
        if not self.index:
            return {'status': 'not_initialized'}
        
        try:
            if config.vector_db_type == "qdrant":
                client = self.vector_store._client
                collection_info = client.get_collection(self.collection_name)
                return {
                    'status': 'ready',
                    'vector_count': collection_info.points_count,
                    'vector_size': collection_info.config.params.vectors.size,
                    'distance_metric': collection_info.config.params.vectors.distance
                }
            elif config.vector_db_type == "chroma":
                collection = self.vector_store._collection
                return {
                    'status': 'ready',
                    'vector_count': collection.count(),
                    'collection_name': collection.name
                }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def delete_chunks(self, chunk_ids: List[str]):
        """删除指定的代码块"""
        if not self.index:
            logger.error("Index not initialized")
            return
        
        for chunk_id in chunk_ids:
            try:
                self.index.delete_ref_doc(chunk_id, delete_from_docstore=True)
            except Exception as e:
                logger.error(f"Failed to delete chunk {chunk_id}: {e}")
        
        logger.info(f"Deleted {len(chunk_ids)} chunks from index")
    
    def clear_index(self):
        """清空索引"""
        try:
            if config.vector_db_type == "qdrant":
                client = self.vector_store._client
                client.delete_collection(self.collection_name)
                # 重新创建空集合
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1536,
                        distance=Distance.COSINE
                    )
                )
            elif config.vector_db_type == "chroma":
                client = self.vector_store._collection._client
                client.delete_collection(self.collection_name)
                # 重新创建空集合
                client.create_collection(self.collection_name)
            
            self.index = None
            logger.info("Index cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear index: {e}")
            raise