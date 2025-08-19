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
        
        # 语言特定的清洗
        if language == 'python':
            content = self._clean_python_code(content)
        elif language in ['javascript', 'typescript']:
            content = self._clean_js_code(content)
        elif language == 'java':
            content = self._clean_java_code(content)
        
        return content
    
    def _clean_python_code(self, content: str) -> str:
        """Python代码特定清洗"""
        # 移除单行注释（保留文档字符串）
        lines = content.split('\n')
        cleaned_lines = []
        in_docstring = False
        
        for line in lines:
            stripped = line.strip()
            
            # 检测文档字符串
            if '"""' in stripped or "'''" in stripped:
                in_docstring = not in_docstring
                cleaned_lines.append(line)
            elif in_docstring:
                cleaned_lines.append(line)
            elif not stripped.startswith('#'):
                # 移除行内注释，但保留字符串中的#
                if '#' in line:
                    # 简单的字符串检测
                    in_string = False
                    quote_char = None
                    for i, char in enumerate(line):
                        if char in ['"', "'"] and (i == 0 or line[i-1] != '\\'):
                            if not in_string:
                                in_string = True
                                quote_char = char
                            elif char == quote_char:
                                in_string = False
                        elif char == '#' and not in_string:
                            line = line[:i].rstrip()
                            break
                cleaned_lines.append(line)
            else:
                # 跳过纯注释行
                continue
        
        return '\n'.join(cleaned_lines)
    
    def _clean_js_code(self, content: str) -> str:
        """JavaScript/TypeScript代码清洗"""
        # 移除单行注释
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)
        
        # 移除多行注释（保留JSDoc）
        content = re.sub(r'/\*(?!\*).*?\*/', '', content, flags=re.DOTALL)
        
        return content
    
    def _clean_java_code(self, content: str) -> str:
        """Java代码清洗"""
        # 移除单行注释
        content = re.sub(r'//.*$', '', content, flags=re.MULTILINE)
        
        # 移除多行注释（保留JavaDoc）
        content = re.sub(r'/\*(?!\*).*?\*/', '', content, flags=re.DOTALL)
        
        return content
    
    def chunk_code_nodes(self, nodes: List[CodeNode], show_progress: bool = True) -> List[CodeChunk]:
        """将代码节点切分为块，带进度条显示"""
        chunks = []
        
        # 创建进度条
        iterator = tqdm(nodes, desc="预处理代码节点", unit="节点") if show_progress else nodes
        
        for node in iterator:
            # 清洗代码
            cleaned_content = self.clean_code(node.content, node.language)
            
            # 计算token数量
            token_count = len(self.encoding.encode(cleaned_content))
            
            if token_count <= config.max_tokens_per_chunk:
                # 单个节点作为一个块
                chunk = self._create_chunk_from_node(node, cleaned_content, token_count)
                chunks.append(chunk)
            else:
                # 大节点需要进一步切分
                sub_chunks = self._split_large_node(node, cleaned_content)
                chunks.extend(sub_chunks)
            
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
        enhanced_content = self._enhance_content(node, content)
        
        metadata = {
            'file_path': node.file_path,
            'language': node.language,
            'node_type': node.node_type,
            'node_name': node.name,
            'start_line': node.start_line,
            'end_line': node.end_line,
            'parent_context': node.parent_context,
            'docstring': node.docstring
        }
        
        chunk_id = self._generate_chunk_id(node)
        
        return CodeChunk(
            content=enhanced_content,
            metadata=metadata,
            chunk_id=chunk_id,
            token_count=token_count
        )
    
    def _enhance_content(self, node: CodeNode, content: str) -> str:
        """增强代码内容，添加上下文信息"""
        enhanced_parts = []
        
        # 添加文件路径信息
        enhanced_parts.append(f"# File: {node.file_path}")
        
        # 添加父级上下文
        if node.parent_context:
            enhanced_parts.append(f"# Class: {node.parent_context}")
        
        # 添加函数/类签名
        enhanced_parts.append(f"# {node.node_type.replace('_', ' ').title()}: {node.name}")
        
        # 添加文档字符串
        if node.docstring:
            enhanced_parts.append(f"# Description: {node.docstring}")
        
        enhanced_parts.append("")
        enhanced_parts.append(content)
        
        return "\n".join(enhanced_parts)
    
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
                    'chunk_index': len(chunks)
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
                'chunk_index': len(chunks)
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
    
    def _generate_chunk_id(self, node: CodeNode) -> str:
        """生成块ID"""
        import hashlib
        
        id_string = f"{node.file_path}:{node.node_type}:{node.name}:{node.start_line}"
        return hashlib.md5(id_string.encode()).hexdigest()[:16]