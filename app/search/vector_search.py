# Vector search implementation using LangChain
import re
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from tqdm import tqdm

from langchain.schema import Document
from langchain.retrievers import BM25Retriever
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain.vectorstores.base import VectorStore
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import config
from app.indexing.vector_index import CodeVectorIndex
from app.data.preprocessor import CodeChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)

@dataclass
class SearchResult:
    """搜索结果数据结构"""
    content: str
    metadata: Dict[str, Any]
    score: float
    chunk_id: str
    search_type: str  # 'vector', 'keyword', 'hybrid'
    
class CodeSearchEngine:
    """代码搜索引擎"""
    
    def __init__(self):
        self.vector_index = CodeVectorIndex()
        self.keyword_retriever = None
        self.ensemble_retriever = None
        self.documents = []  # 存储所有文档用于关键词检索
        
    def build_index(self, chunks: List[CodeChunk]):
        """构建搜索索引"""
        logger.info("Building search indexes...")
        
        # 构建向量索引
        self.vector_index.build_index(chunks)
        
        # 构建关键词索引
        self._build_keyword_index(chunks)
        
        # 构建混合检索器
        self._build_ensemble_retriever()
        
        logger.info("Search indexes built successfully")
    
    def _build_keyword_index(self, chunks: List[CodeChunk]):
        """构建关键词索引"""
        # 转换为LangChain文档格式
        self.documents = []
        
        # 使用进度条显示文档转换进度
        for chunk in tqdm(chunks, desc="转换文档格式", unit="块"):
            doc = Document(
                page_content=chunk.content,
                metadata={
                    **chunk.metadata,
                    'chunk_id': chunk.chunk_id,
                    'token_count': chunk.token_count
                }
            )
            self.documents.append(doc)
        
        # 创建BM25检索器
        logger.info("创建BM25检索器...")
        self.keyword_retriever = BM25Retriever.from_documents(
            self.documents,
            k=config.top_k
        )
        
        logger.info(f"Built keyword index with {len(self.documents)} documents")
    
    def _build_ensemble_retriever(self):
        """构建混合检索器"""
        if not self.vector_index.index or not self.keyword_retriever:
            logger.warning("Cannot build ensemble retriever: missing indexes")
            return
        
        # 创建向量检索器
        vector_retriever = self.vector_index.index.as_retriever(
            similarity_top_k=config.top_k
        )
        
        # 创建混合检索器
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, self.keyword_retriever],
            weights=[config.hybrid_search_weight, 1 - config.hybrid_search_weight]
        )
        
        logger.info("Built ensemble retriever")
    
    def search(self, query: str, search_type: str = "hybrid", top_k: int = None) -> List[SearchResult]:
        """执行搜索"""
        top_k = top_k or config.top_k
        
        if search_type == "vector":
            return self._vector_search(query, top_k)
        elif search_type == "keyword":
            return self._keyword_search(query, top_k)
        elif search_type == "hybrid":
            return self._hybrid_search(query, top_k)
        else:
            raise ValueError(f"Unsupported search type: {search_type}")
    
    def _vector_search(self, query: str, top_k: int) -> List[SearchResult]:
        """向量搜索"""
        if not self.vector_index.index:
            logger.error("Vector index not initialized")
            return []
        
        results = self.vector_index.search(query, top_k)
        
        search_results = []
        for result in results:
            search_result = SearchResult(
                content=result['content'],
                metadata=result['metadata'],
                score=result['score'],
                chunk_id=result['chunk_id'],
                search_type='vector'
            )
            search_results.append(search_result)
        
        return search_results
    
    def _keyword_search(self, query: str, top_k: int) -> List[SearchResult]:
        """关键词搜索"""
        if not self.keyword_retriever:
            logger.error("Keyword retriever not initialized")
            return []
        
        # 设置检索数量
        self.keyword_retriever.k = top_k
        
        # 执行检索
        docs = self.keyword_retriever.get_relevant_documents(query)
        
        search_results = []
        for i, doc in enumerate(docs):
            # BM25没有直接的分数，使用排名作为分数
            score = 1.0 / (i + 1)  # 排名越靠前分数越高
            
            search_result = SearchResult(
                content=doc.page_content,
                metadata=doc.metadata,
                score=score,
                chunk_id=doc.metadata.get('chunk_id', ''),
                search_type='keyword'
            )
            search_results.append(search_result)
        
        return search_results
    
    def _hybrid_search(self, query: str, top_k: int) -> List[SearchResult]:
        """混合搜索"""
        if not self.ensemble_retriever:
            logger.error("Ensemble retriever not initialized")
            return []
        
        # 执行混合检索
        docs = self.ensemble_retriever.get_relevant_documents(query)
        
        # 限制结果数量
        docs = docs[:top_k]
        
        search_results = []
        for i, doc in enumerate(docs):
            # 混合搜索的分数计算
            score = 1.0 / (i + 1)
            
            search_result = SearchResult(
                content=doc.page_content,
                metadata=doc.metadata,
                score=score,
                chunk_id=doc.metadata.get('chunk_id', ''),
                search_type='hybrid'
            )
            search_results.append(search_result)
        
        return search_results
    
    def search_by_file(self, file_path: str, top_k: int = None) -> List[SearchResult]:
        """按文件路径搜索"""
        top_k = top_k or config.top_k
        
        # 过滤文档
        filtered_docs = [
            doc for doc in self.documents 
            if doc.metadata.get('file_path', '').endswith(file_path)
        ]
        
        search_results = []
        for i, doc in enumerate(filtered_docs[:top_k]):
            search_result = SearchResult(
                content=doc.page_content,
                metadata=doc.metadata,
                score=1.0,  # 文件匹配给满分
                chunk_id=doc.metadata.get('chunk_id', ''),
                search_type='file_filter'
            )
            search_results.append(search_result)
        
        return search_results
    
    def search_by_language(self, language: str, query: str = None, top_k: int = None) -> List[SearchResult]:
        """按编程语言搜索"""
        top_k = top_k or config.top_k
        
        # 过滤文档
        filtered_docs = [
            doc for doc in self.documents 
            if doc.metadata.get('language', '').lower() == language.lower()
        ]
        
        if query:
            # 在过滤后的文档中进行搜索
            filtered_retriever = BM25Retriever.from_documents(
                filtered_docs,
                k=top_k
            )
            docs = filtered_retriever.get_relevant_documents(query)
        else:
            docs = filtered_docs[:top_k]
        
        search_results = []
        for i, doc in enumerate(docs):
            search_result = SearchResult(
                content=doc.page_content,
                metadata=doc.metadata,
                score=1.0 / (i + 1),
                chunk_id=doc.metadata.get('chunk_id', ''),
                search_type='language_filter'
            )
            search_results.append(search_result)
        
        return search_results
    
    def search_by_node_type(self, node_type: str, query: str = None, top_k: int = None) -> List[SearchResult]:
        """按节点类型搜索（如函数、类等）"""
        top_k = top_k or config.top_k
        
        # 过滤文档
        filtered_docs = [
            doc for doc in self.documents 
            if doc.metadata.get('node_type', '').lower() == node_type.lower()
        ]
        
        if query:
            # 在过滤后的文档中进行搜索
            if filtered_docs:
                filtered_retriever = BM25Retriever.from_documents(
                    filtered_docs,
                    k=top_k
                )
                docs = filtered_retriever.get_relevant_documents(query)
            else:
                docs = []
        else:
            docs = filtered_docs[:top_k]
        
        search_results = []
        for i, doc in enumerate(docs):
            search_result = SearchResult(
                content=doc.page_content,
                metadata=doc.metadata,
                score=1.0 / (i + 1),
                chunk_id=doc.metadata.get('chunk_id', ''),
                search_type='node_type_filter'
            )
            search_results.append(search_result)
        
        return search_results
    
    def get_similar_chunks(self, chunk_id: str, top_k: int = None) -> List[SearchResult]:
        """获取相似的代码块"""
        top_k = top_k or config.top_k
        
        # 找到目标块
        target_doc = None
        for doc in self.documents:
            if doc.metadata.get('chunk_id') == chunk_id:
                target_doc = doc
                break
        
        if not target_doc:
            logger.error(f"Chunk {chunk_id} not found")
            return []
        
        # 使用目标块的内容进行向量搜索
        return self._vector_search(target_doc.page_content, top_k + 1)[1:]  # 排除自身
    
    def get_stats(self) -> Dict[str, Any]:
        """获取搜索引擎统计信息"""
        stats = {
            'total_documents': len(self.documents),
            'vector_index_stats': self.vector_index.get_stats(),
            'keyword_retriever_ready': self.keyword_retriever is not None,
            'ensemble_retriever_ready': self.ensemble_retriever is not None
        }
        
        # 统计各种类型的文档数量
        language_counts = {}
        node_type_counts = {}
        
        for doc in self.documents:
            lang = doc.metadata.get('language', 'unknown')
            node_type = doc.metadata.get('node_type', 'unknown')
            
            language_counts[lang] = language_counts.get(lang, 0) + 1
            node_type_counts[node_type] = node_type_counts.get(node_type, 0) + 1
        
        stats['language_distribution'] = language_counts
        stats['node_type_distribution'] = node_type_counts
        
        return stats