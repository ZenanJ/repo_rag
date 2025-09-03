# Code preprocessing and chunking utilities
import re
import tiktoken
import hashlib
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm
from app.data.code_parser import CodeNode
from app.config import config

@dataclass
class CodeChunk:
    """代码块数据结构"""
    content: str
    metadata: Dict
    chunk_id: str
    token_count: int
    
class CodePreprocessor:
    """代码预处理和切分器"""
    
    def __init__(self):
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
    def clean_code(self, content: str, language: str) -> str:
        """清洗代码内容"""
        # 移除多余的空行
        content = re.sub(r'\n\s*\n\s*\n', '\n\n', content)
        
        # 移除行尾空白
        content = '\n'.join(line.rstrip() for line in content.split('\n'))
        
        return content
    
    def chunk_code_nodes(self, nodes: List[CodeNode], show_progress: bool = True) -> List[CodeChunk]:
        """将代码节点切分为块，优化颗粒度策略"""
        chunks = []
        
        # 创建进度条
        iterator = tqdm(nodes, desc="预处理代码节点", unit="节点") if show_progress else nodes
        
        for node in iterator:
            # 清洗代码
            cleaned_content = self.clean_code(node.content, node.language)
            
            # 计算token数量
            token_count = len(self.encoding.encode(cleaned_content))
            
            # 优化分块策略：提高token阈值，减少过度切分
            # max_tokens = config.max_tokens_per_chunk * 2  # 增大颗粒度
            
            # if token_count <= max_tokens or node.node_type in ['function_declaration', 'method_declaration', 'class_declaration']:
            if node.node_type in ['function_declaration', 'method_declaration', 'class_declaration']:
                # 对于函数、方法、类，尽量保持完整性，即使稍微超过token限制
                chunk = self._create_chunk_from_node(node, cleaned_content, token_count)
                chunks.append(chunk)
            # else:
            #     # 只有非常大的节点才进行切分
            #     sub_chunks = self._split_large_node(node, cleaned_content)
            #     chunks.extend(sub_chunks)
            
            # 更新进度条描述
            if show_progress and hasattr(iterator, 'set_postfix'):
                iterator.set_postfix({
                    '已生成块': len(chunks),
                    '当前节点': f"{node.name}({node.node_type})",
                    '文件': node.file_path.split('/')[-1] if '/' in node.file_path else node.file_path
                })
        
        return chunks
    
    def _create_chunk_from_node(self, node: CodeNode, content: str, token_count: int) -> CodeChunk:
        """从代码节点创建块"""
        # 构建增强的内容
        enhanced_content = content.strip()
        
        # 生成完全限定词
        fully_qualified_name = self._generate_fully_qualified_name(node)
        
        metadata = {
            'file_path': node.file_path,
            'language': node.language,
            'node_type': node.node_type,
            'node_name': fully_qualified_name,  # 使用完全限定词
            'original_name': node.name,  # 保留原始名称
            'start_line': node.start_line,
            'end_line': node.end_line,
            'parent_context': node.parent_context,
            'docstring': node.docstring,
            'microservice_name': node.microservice_name,
            'class_name': node.class_name,
            'file_imports': node.file_imports,
            'file_constants': node.file_constants,
            'file_variables': node.file_variables,
            'file_package': node.file_package
        }
        
        chunk_id = self._generate_chunk_id(node)
        return CodeChunk(
            content=enhanced_content,
            metadata=metadata,
            chunk_id=chunk_id,
            token_count=token_count
        )

    # TODO:处理逻辑有问题，切块后丧失方法信息
    def _split_large_node(self, node: CodeNode, content: str) -> List[CodeChunk]:
        """切分大型代码节点"""
        chunks = []
        lines = content.split('\n')
        
        current_chunk_lines = []
        current_tokens = 0
        
        for line in lines:
            line_tokens = len(self.encoding.encode(line))
            
            if current_tokens + line_tokens > config.max_tokens_per_chunk and current_chunk_lines:
                # 创建当前块
                chunk_content = '\n'.join(current_chunk_lines)
                enhanced_content = self._enhance_content(node, chunk_content)
                
                # 生成完全限定词
                fully_qualified_name = self._generate_fully_qualified_name(node)
                
                metadata = {
                    'file_path': node.file_path,
                    'language': node.language,
                    'node_type': node.node_type,
                    'node_name': fully_qualified_name,  # 使用完全限定词
                    'original_name': node.name,  # 保留原始名称
                    'start_line': node.start_line,
                    'end_line': node.end_line,
                    'parent_context': node.parent_context,
                    'docstring': node.docstring,
                    'is_partial': True,
                    'chunk_index': len(chunks),
                    'file_imports': node.file_imports,
                    'file_constants': node.file_constants,
                    'file_variables': node.file_variables,
                    'file_package': node.file_package
                }
                
                chunk_id = f"{self._generate_chunk_id(node)}_part_{len(chunks)}"
                
                chunk = CodeChunk(
                    content=enhanced_content,
                    metadata=metadata,
                    chunk_id=chunk_id,
                    token_count=current_tokens
                )
                chunks.append(chunk)
                
                # 重置当前块（保留重叠）
                overlap_lines = max(0, config.chunk_overlap // 10)  # 假设平均每行10个token
                current_chunk_lines = current_chunk_lines[-overlap_lines:] if overlap_lines > 0 else []
                current_tokens = sum(len(self.encoding.encode(line)) for line in current_chunk_lines)
            
            current_chunk_lines.append(line)
            current_tokens += line_tokens
        
        # 处理最后一个块
        if current_chunk_lines:
            chunk_content = '\n'.join(current_chunk_lines)
            enhanced_content = self._enhance_content(node, chunk_content)
            
            metadata = {
                'file_path': node.file_path,
                'language': node.language,
                'node_type': node.node_type,
                'node_name': node.name,
                'start_line': node.start_line,
                'end_line': node.end_line,
                'parent_context': node.parent_context,
                'docstring': node.docstring,
                'is_partial': True,
                'chunk_index': len(chunks),
                'file_imports': node.file_imports,
                'file_constants': node.file_constants,
                'file_variables': node.file_variables,
                'file_package': node.file_package
            }
            
            chunk_id = f"{self._generate_chunk_id(node)}_part_{len(chunks)}"
            
            chunk = CodeChunk(
                content=enhanced_content,
                metadata=metadata,
                chunk_id=chunk_id,
                token_count=current_tokens
            )
            chunks.append(chunk)
        
        return chunks
    
    def _generate_fully_qualified_name(self, node: CodeNode) -> str:
        """生成方法的完全限定词"""
        parts = []
        
        # 添加服务名
        if node.microservice_name:
            parts.append(node.microservice_name)
        
        # 添加包名（如果存在）
        if node.file_package:
            parts.append(node.file_package)

        # 添加类名（如果存在）
        if node.class_name:
            parts.append(node.class_name)
        
        # 添加方法/函数名
        if node.name:
            parts.append(node.name)
        
        return '.'.join(parts) if parts else node.name or 'unknown'
    
    def _generate_chunk_id(self, node: CodeNode) -> str:
        """生成块ID"""
        import hashlib
        
        # 使用完全限定词作为ID的一部分
        fully_qualified_name = self._generate_fully_qualified_name(node)
        id_string = f"{node.file_path}:{node.node_type}:{fully_qualified_name}:{node.start_line}"
        return hashlib.md5(id_string.encode()).hexdigest()[:16]