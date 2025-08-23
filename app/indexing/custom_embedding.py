# 自定义嵌入模型实现
import requests
import json
import asyncio
import aiohttp
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional
from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field
from app.config import config
from app.utils.logger import get_logger

logger = get_logger(__name__)

class CustomEmbedding(BaseEmbedding):
    """自定义嵌入模型，支持任意 API 端点"""
    
    api_key: str = Field(description="API密钥")
    api_base: str = Field(description="API基础URL")
    model_name: str = Field(description="模型名称")
    embedding_dim: Optional[int] = Field(default=None, description="嵌入向量维度")
    max_concurrent: int = Field(default=8, description="最大并发数")
    
    def __init__(
        self,
        api_key: str,
        api_base: str,
        model_name: str,
        embed_batch_size: int = 50,  # 增加批处理大小
        max_concurrent: int = 8,     # 最大并发数
        **kwargs
    ):
        super().__init__(
            api_key=api_key,
            api_base=api_base.rstrip('/'),
            model_name=model_name,
            embed_batch_size=embed_batch_size,
            max_concurrent=max_concurrent,
            **kwargs
        )
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
    
    def get_embedding_dimension(self) -> int:
        """获取嵌入向量的维度"""
        if self.embedding_dim is None:
            try:
                # 使用一个测试文本来获取维度
                test_embedding = self._get_text_embedding("test")
                if test_embedding and len(test_embedding) > 0:
                    self.embedding_dim = len(test_embedding)
                    logger.info(f"检测到嵌入向量维度: {self.embedding_dim}")
                else:
                    # 如果测试失败，根据模型名称设置默认维度
                    if "hunyuan" in self.model_name.lower():
                        self.embedding_dim = 1024
                    else:
                        self.embedding_dim = 1536
                    logger.warning(f"无法检测维度，使用默认维度: {self.embedding_dim}")
            except Exception as e:
                self.embedding_dim = 1536
                logger.warning(f"维度检测失败: {e}，使用默认维度: {self.embedding_dim}")
        return self.embedding_dim
        
    def _get_query_embedding(self, query: str) -> List[float]:
        """获取查询的嵌入向量"""
        return self._get_text_embedding(query)
    
    def _get_text_embedding(self, text: str) -> List[float]:
        """获取文本的嵌入向量"""
        return self._get_text_embeddings([text])[0]
    
    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """批量获取文本的嵌入向量 - 优化并发版本"""
        if not texts:
            return []
            
        # 如果文本数量较少，直接使用同步方法
        if len(texts) <= self.embed_batch_size:
            return self._get_batch_embeddings_sync(texts)
        
        # 对于大量文本，使用并发处理
        try:
            # 使用事件循环运行异步方法
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(self._get_text_embeddings_async(texts))
                return result
            finally:
                loop.close()
        except Exception as e:
            logger.error(f"并发嵌入处理失败，回退到同步方法: {str(e)}")
            return self._get_batch_embeddings_sync(texts)
    
    def _get_batch_embeddings_sync(self, texts: List[str]) -> List[List[float]]:
        """同步批处理获取嵌入向量"""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        data = {
            "model": self.model_name,
            "input": texts
        }
        
        try:
            response = requests.post(
                f"{self.api_base}/embeddings",
                headers=headers,
                json=data,
                timeout=60  # 增加超时时间
            )
            
            if response.status_code == 200:
                result = response.json()
                embeddings = []
                for item in result.get('data', []):
                    embeddings.append(item.get('embedding', []))
                return embeddings
            else:
                logger.error(f"嵌入请求失败: {response.status_code} - {response.text}")
                dim = self.embedding_dim if self.embedding_dim else 1024
                return [[0.0] * dim for _ in texts]
                
        except Exception as e:
            logger.error(f"嵌入请求异常: {str(e)}")
            dim = self.embedding_dim if self.embedding_dim else 1024
            return [[0.0] * dim for _ in texts]
    
    async def _get_text_embeddings_async(self, texts: List[str]) -> List[List[float]]:
        """异步并发获取文本嵌入向量"""
        # 将文本分批
        batches = [texts[i:i + self.embed_batch_size] 
                  for i in range(0, len(texts), self.embed_batch_size)]
        
        logger.info(f"处理 {len(texts)} 个文本，分为 {len(batches)} 批，每批最多 {self.embed_batch_size} 个")
        
        # 并发处理所有批次
        tasks = [self._process_batch_async(batch, batch_idx) 
                for batch_idx, batch in enumerate(batches)]
        
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 合并结果
        all_embeddings = []
        for batch_idx, result in enumerate(batch_results):
            if isinstance(result, Exception):
                logger.error(f"批次 {batch_idx} 处理失败: {str(result)}")
                # 为失败的批次生成零向量
                dim = self.embedding_dim if self.embedding_dim else 1024
                batch_size = len(batches[batch_idx])
                all_embeddings.extend([[0.0] * dim for _ in range(batch_size)])
            else:
                all_embeddings.extend(result)
        
        return all_embeddings
    
    async def _process_batch_async(self, batch_texts: List[str], batch_idx: int) -> List[List[float]]:
        """异步处理单个批次"""
        async with self._semaphore:  # 控制并发数
            logger.debug(f"开始处理批次 {batch_idx}，包含 {len(batch_texts)} 个文本")
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            data = {
                "model": self.model_name,
                "input": batch_texts
            }
            
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
                    async with session.post(
                        f"{self.api_base}/embeddings",
                        headers=headers,
                        json=data
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            embeddings = []
                            for item in result.get('data', []):
                                embeddings.append(item.get('embedding', []))
                            logger.debug(f"批次 {batch_idx} 处理完成")
                            return embeddings
                        else:
                            error_text = await response.text()
                            logger.error(f"批次 {batch_idx} 请求失败: {response.status} - {error_text}")
                            raise Exception(f"HTTP {response.status}: {error_text}")
                            
            except Exception as e:
                logger.error(f"批次 {batch_idx} 处理异常: {str(e)}")
                raise e
    
    async def _aget_query_embedding(self, query: str) -> List[float]:
        """异步获取查询的嵌入向量"""
        return self._get_query_embedding(query)
    
    async def _aget_text_embedding(self, text: str) -> List[float]:
        """异步获取文本的嵌入向量"""
        return self._get_text_embedding(text)
    
    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """异步批量获取文本的嵌入向量"""
        if not texts:
            return []
            
        # 直接使用异步实现
        return await self._get_text_embeddings_async(texts)