# Code parsing utilities
import os
import re
import hashlib
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import tree_sitter
from tree_sitter import Language, Parser
import yaml
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import re

@dataclass
class CodeNode:
    """代码节点数据结构"""
    node_type: str
    name: str
    content: str
    start_line: int
    end_line: int
    file_path: str
    language: str
    parent_context: Optional[str] = None
    docstring: Optional[str] = None
    # 层级关系信息
    class_name: Optional[str] = None  # 所属类名
    module_name: Optional[str] = None  # 所属模块名
    microservice_name: Optional[str] = None  # 所属微服务名
    # 方法调用关系
    called_methods: List[str] = None  # 调用的方法列表
    called_by_methods: List[str] = None  # 被调用的方法列表
    
    def __post_init__(self):
        if self.called_methods is None:
            self.called_methods = []
        if self.called_by_methods is None:
            self.called_by_methods = []

class TreeSitterParser:
    """基于Tree-sitter的多语言代码解析器"""
    
    def __init__(self):
        self.parsers = {}
        self.languages = {}
        self._init_languages()
        # 线程本地存储，为每个线程创建独立的解析器实例
        self._thread_local = threading.local()
    
    def _init_languages(self):
        """初始化支持的编程语言"""
        language_configs = {
            'python': ('tree_sitter_python', 'language'),
            'javascript': ('tree_sitter_javascript', 'language'), 
            'typescript': ('tree_sitter_typescript', 'language_typescript'),
            'go': ('tree_sitter_go', 'language'),
            'rust': ('tree_sitter_rust', 'language'),
            'java': ('tree_sitter_java', 'language')
        }
        
        for lang, (module_name, func_name) in language_configs.items():
            try:
                # 动态导入语言模块
                module = __import__(module_name)
                language_func = getattr(module, func_name)
                language = Language(language_func())
                parser = Parser(language)
                
                self.languages[lang] = language
                self.parsers[lang] = parser
            except ImportError:
                print(f"Warning: {module_name} not installed, {lang} parsing disabled")
    
    def _get_thread_local_parser(self, language: str):
        """获取线程本地的解析器实例"""
        if not hasattr(self._thread_local, 'parsers'):
            self._thread_local.parsers = {}
        
        if language not in self._thread_local.parsers:
            if language in self.languages:
                parser = Parser(self.languages[language])
                self._thread_local.parsers[language] = parser
            else:
                return None
        
        return self._thread_local.parsers[language]
    
    def detect_language(self, file_path: str) -> Optional[str]:
        """根据文件扩展名检测编程语言"""
        ext_map = {
            '.py': 'python',
            '.js': 'javascript',
            '.ts': 'typescript',
            '.tsx': 'typescript',
            '.jsx': 'javascript',
            '.java': 'java',
            '.cpp': 'cpp',
            '.cc': 'cpp',
            '.cxx': 'cpp',
            '.c': 'c',
            '.h': 'c',
            '.hpp': 'cpp',
            '.go': 'go',
            '.rs': 'rust'
        }
        
        suffix = Path(file_path).suffix.lower()
        return ext_map.get(suffix)
    
    def parse_file(self, file_path: str) -> List[CodeNode]:
        """解析单个文件，提取代码节点"""
        language = self.detect_language(file_path)
        if not language:
            return []
        
        # 获取线程本地的解析器实例
        parser = self._get_thread_local_parser(language)
        if not parser:
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except (UnicodeDecodeError, FileNotFoundError):
            return []
        
        tree = parser.parse(bytes(content, 'utf8'))
        
        nodes = []
        self._extract_nodes(tree.root_node, content, file_path, language, nodes)
        return nodes
    
    def parse_files_batch(self, file_infos: List[Dict[str, Any]], show_progress: bool = True, max_workers: int = None) -> List[CodeNode]:
        """批量解析文件，提取代码节点，支持并发处理"""
        if max_workers is None:
            max_workers = min(32, (os.cpu_count() or 1) + 4)  # 默认线程数
        
        all_nodes = []
        lock = threading.Lock()
        
        def parse_single_file(file_info):
            """解析单个文件的内部函数"""
            try:
                file_path = file_info.get('path', '')
                nodes = self.parse_file(file_path)
                return nodes, file_path, None
            except Exception as e:
                return [], file_info.get('path', 'unknown'), str(e)
        
        # 使用线程池并发处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_file = {executor.submit(parse_single_file, file_info): file_info for file_info in file_infos}
            
            # 创建进度条
            if show_progress:
                progress_bar = tqdm(total=len(file_infos), desc="解析代码文件", unit="文件")
            
            # 处理完成的任务
            for future in as_completed(future_to_file):
                nodes, file_path, error = future.result()
                
                with lock:
                    all_nodes.extend(nodes)
                
                if show_progress:
                    if error:
                        progress_bar.write(f"警告: 解析文件失败 {file_path}: {error}")
                    
                    progress_bar.set_postfix({
                        '当前文件': os.path.basename(file_path) if file_path else 'unknown',
                        '已提取节点': len(all_nodes)
                    })
                    progress_bar.update(1)
            
            if show_progress:
                progress_bar.close()
        
        return all_nodes
    
    def _extract_nodes(self, node, content: str, file_path: str, language: str, nodes: List[CodeNode]):
        """递归提取AST节点"""
        lines = content.split('\n')
        
        # 定义需要提取的节点类型
        target_node_types = {
            'python': ['function_definition', 'class_definition', 'async_function_definition'],
            'javascript': ['function_declaration', 'method_definition', 'class_declaration', 'arrow_function'],
            'typescript': ['function_declaration', 'method_definition', 'class_declaration', 'arrow_function'],
            'java': ['method_declaration', 'class_declaration', 'interface_declaration'],
            'cpp': ['function_definition', 'class_specifier', 'struct_specifier'],
            'c': ['function_definition', 'struct_specifier'],
            'go': ['function_declaration', 'type_declaration', 'method_declaration'],
            'rust': ['function_item', 'impl_item', 'struct_item', 'enum_item']
        }
        
        if node.type in target_node_types.get(language, []):
            # 提取节点名称
            name = self._extract_node_name(node, content, language)
            if name:
                # 提取节点内容
                start_line = node.start_point[0]
                end_line = node.end_point[0]
                node_content = '\n'.join(lines[start_line:end_line + 1])
                
                # 提取文档字符串
                docstring = self._extract_docstring(node, content, language)
                
                # 提取父级上下文
                parent_context = self._extract_parent_context(node, content)
                
                # 提取层级关系信息
                class_name = self._extract_class_name(node, content, language)
                module_name = self._extract_module_name(file_path)
                
                # 提取方法调用关系
                called_methods = self._extract_method_calls(node, content, language)
                
                code_node = CodeNode(
                    node_type=node.type,
                    name=name,
                    content=node_content,
                    start_line=start_line + 1,  # 转为1-based行号
                    end_line=end_line + 1,
                    file_path=file_path,
                    language=language,
                    parent_context=parent_context,
                    docstring=docstring,
                    class_name=class_name,
                    module_name=module_name,
                    called_methods=called_methods
                )
                nodes.append(code_node)
        
        # 递归处理子节点
        for child in node.children:
            self._extract_nodes(child, content, file_path, language, nodes)
    
    def _extract_node_name(self, node, content: str, language: str) -> Optional[str]:
        """提取节点名称"""
        # 根据不同语言的AST结构提取名称
        name_fields = {
            'python': ['name'],
            'javascript': ['name', 'property'],
            'typescript': ['name', 'property'],
            'java': ['name'],
            'cpp': ['declarator', 'name'],
            'c': ['declarator', 'name'],
            'go': ['name'],
            'rust': ['name']
        }
        
        for field in name_fields.get(language, ['name']):
            name_node = node.child_by_field_name(field)
            if name_node:
                return content[name_node.start_byte:name_node.end_byte]
        
        return None
    
    def _extract_docstring(self, node, content: str, language: str) -> Optional[str]:
        """提取文档字符串"""
        if language == 'python':
            # Python文档字符串通常是函数/类的第一个字符串字面量
            for child in node.children:
                if child.type == 'block':
                    for stmt in child.children:
                        if stmt.type == 'expression_statement':
                            expr = stmt.children[0] if stmt.children else None
                            if expr and expr.type == 'string':
                                return content[expr.start_byte:expr.end_byte].strip('"\'')
        return None
    
    def _extract_parent_context(self, node, content: str) -> Optional[str]:
        """提取父级上下文信息"""
        parent = node.parent
        while parent:
            if parent.type in ['class_definition', 'class_declaration', 'interface_declaration']:
                # 提取类名
                name_node = parent.child_by_field_name('name')
                if name_node:
                    return content[name_node.start_byte:name_node.end_byte]
            parent = parent.parent
        return None
    
    def _extract_class_name(self, node, content: str, language: str) -> Optional[str]:
        """提取所属类名"""
        parent = node.parent
        while parent:
            if parent.type in ['class_definition', 'class_declaration', 'interface_declaration']:
                name_node = parent.child_by_field_name('name')
                if name_node:
                    return content[name_node.start_byte:name_node.end_byte]
            parent = parent.parent
        return None
    
    def _extract_module_name(self, file_path: str) -> str:
        """从文件路径提取模块名"""
        import os
        return os.path.splitext(os.path.basename(file_path))[0]
    
    def _extract_method_calls(self, node, content: str, language: str) -> List[str]:
        """提取方法调用关系"""
        called_methods = []
        
        def traverse_node(n):
            # 根据不同语言提取方法调用
            if language == 'python':
                if n.type == 'call':
                    # 提取函数调用
                    func_node = n.child_by_field_name('function')
                    if func_node:
                        if func_node.type == 'identifier':
                            method_name = content[func_node.start_byte:func_node.end_byte]
                            called_methods.append(method_name)
                        elif func_node.type == 'attribute':
                            # 处理 obj.method() 形式的调用
                            attr_node = func_node.child_by_field_name('attribute')
                            if attr_node:
                                method_name = content[attr_node.start_byte:attr_node.end_byte]
                                called_methods.append(method_name)
            elif language in ['javascript', 'typescript']:
                if n.type == 'call_expression':
                    func_node = n.child_by_field_name('function')
                    if func_node:
                        if func_node.type == 'identifier':
                            method_name = content[func_node.start_byte:func_node.end_byte]
                            called_methods.append(method_name)
                        elif func_node.type == 'member_expression':
                            prop_node = func_node.child_by_field_name('property')
                            if prop_node:
                                method_name = content[prop_node.start_byte:prop_node.end_byte]
                                called_methods.append(method_name)
            elif language == 'java':
                if n.type == 'method_invocation':
                    name_node = n.child_by_field_name('name')
                    if name_node:
                        method_name = content[name_node.start_byte:name_node.end_byte]
                        called_methods.append(method_name)
            
            # 递归遍历子节点
            for child in n.children:
                traverse_node(child)
        
        traverse_node(node)
        return list(set(called_methods))  # 去重

def extract_server_name_from_yaml(yaml_file):
    """从 YAML 文件中提取 server 名称"""
    with open(yaml_file, 'r') as file:
        try:
            data = yaml.safe_load(file)
            return data.get('server')  # 假设 server 键在 YAML 文件的顶层
        except yaml.YAMLError as e:
            print(f"Error reading YAML file {yaml_file}: {e}")
            return None