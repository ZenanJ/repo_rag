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
# 移除并发相关导入，改为单线程处理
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
    # 文件级别元数据
    file_imports: List[str] = None  # 文件的import语句
    file_constants: List[str] = None  # 文件的常量定义
    file_variables: List[str] = None  # 文件的变量定义
    file_package: Optional[str] = None  # 文件的包名
    
    def __post_init__(self):
        if self.called_methods is None:
            self.called_methods = []
        if self.called_by_methods is None:
            self.called_by_methods = []
        if self.file_imports is None:
            self.file_imports = []
        if self.file_constants is None:
            self.file_constants = []
        if self.file_variables is None:
            self.file_variables = []

class TreeSitterParser:
    """基于Tree-sitter的多语言代码解析器"""
    
    def __init__(self):
        self.parsers = {}
        self.languages = {}
        self._init_languages()
        # 单线程处理，不需要线程本地存储
    
    def _init_languages(self):
        """初始化支持的编程语言"""
        language_configs = {
            'go': ('tree_sitter_go', 'language')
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
    
    def _get_parser(self, language: str):
        """获取指定语言的解析器实例"""
        if language in self.parsers:
            return self.parsers[language]
        return None
    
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
        
        # 获取解析器实例
        parser = self._get_parser(language)
        if not parser:
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except (UnicodeDecodeError, FileNotFoundError):
            return []
        
        tree = parser.parse(bytes(content, 'utf8'))
        
        # 第一阶段：提取文件级别的元数据（import、constant、var、package）
        file_metadata = self._extract_file_metadata(tree.root_node, content, language)
        # 第二阶段：提取function和method节点，并附加文件级别元数据
        nodes = []
        self._extract_nodes(tree.root_node, content, file_path, language, nodes, file_metadata)
        return nodes
    
    def _extract_file_metadata(self, node, content: str, language: str) -> Dict[str, Any]:
        """提取文件级别的元数据（import、constant、var、package）"""
        metadata = {
            'imports': [],
            'constants': [],
            'variables': [],
            'package': None
        }
        
        # 定义不同语言的元数据节点类型
        metadata_node_types = {
            'go': {
                'imports': ['import_declaration'],
                'constants': ['const_declaration'],
                'variables': ['var_declaration'],
                'package': ['package_clause']
            },
            'python': {
                'imports': ['import_statement', 'import_from_statement'],
                'constants': [],  # Python没有明确的常量声明
                'variables': ['assignment'],
                'package': []
            },
            'javascript': {
                'imports': ['import_statement'],
                'constants': ['lexical_declaration'],  # const声明
                'variables': ['variable_declaration'],
                'package': []
            }
        }
        
        def traverse_for_metadata(n, depth=0):
            # 只在顶层或较浅层级查找元数据节点
            if depth > 2:
                return
                
            node_types = metadata_node_types.get(language, {})
            
            # 提取import信息
            if n.type in node_types.get('imports', []):
                import_info = self._extract_import_info(n, content, language)
                if import_info:
                    metadata['imports'].extend(import_info)
            
            # 提取常量信息
            elif n.type in node_types.get('constants', []):
                const_info = self._extract_constant_info(n, content, language)
                if const_info:
                    metadata['constants'].extend(const_info)
            
            # 提取变量信息
            elif n.type in node_types.get('variables', []):
                var_info = self._extract_variable_info(n, content, language)
                if var_info:
                    metadata['variables'].extend(var_info)
            
            # 提取包信息
            elif n.type in node_types.get('package', []):
                package_info = self._extract_package_info(n, content, language)
                if package_info:
                    metadata['package'] = package_info
            
            # 递归处理子节点
            for child in n.children:
                traverse_for_metadata(child, depth + 1)
        
        traverse_for_metadata(node)
        return metadata
    
    def _extract_import_info(self, node, content: str, language: str) -> List[str]:
        """提取import信息，返回具体的导入地址列表"""
        imports = []
        content_bytes = content.encode('utf-8')
        
        if language == 'go':
            # 遍历import_declaration的子节点
            for child in node.children:
                if child.type == 'import_spec':
                    # 单个import声明
                    self._process_go_import_spec(child, content_bytes, imports)
                elif child.type == 'import_spec_list':
                    # 多个import声明在同一个import块中
                    for spec_child in child.children:
                        if spec_child.type == 'import_spec':
                            self._process_go_import_spec(spec_child, content_bytes, imports)
        
        return imports
    
    def _process_go_import_spec(self, import_spec_node, content_bytes: bytes, imports: List[str]):
        """处理单个Go import_spec节点"""
        alias = None
        import_path = None
        is_anonymous = False
        
        # 遍历import_spec的子节点，查找别名和路径
        for spec_child in import_spec_node.children:
            if spec_child.type == 'blank_identifier':
                # 这是匿名导入 (_)
                is_anonymous = True
                alias = content_bytes[spec_child.start_byte:spec_child.end_byte].decode('utf-8')
            elif spec_child.type == 'package_identifier':
                # 这是别名导入
                alias = content_bytes[spec_child.start_byte:spec_child.end_byte].decode('utf-8')
            elif spec_child.type == 'interpreted_string_literal':
                # 这是导入路径
                import_path = content_bytes[spec_child.start_byte:spec_child.end_byte].decode('utf-8')
                # 去掉引号
                import_path = import_path.strip('"')
        
        # 根据用户要求处理不同情况
        if import_path:
            if is_anonymous:
                # 1. 匿名导入，跳过不添加
                return
            elif alias and not is_anonymous:
                # 2. 有别名的导入，保存为"别名 + 空格 + 路径"格式
                imports.append(f"{alias} {import_path}")
            else:
                # 3. 普通导入，保持原来的存储形式
                imports.append(import_path)
    
    def _extract_constant_info(self, node, content: str, language: str) -> List[str]:
        """提取常量信息，返回完整的常量声明代码"""
        constants = []
        content_bytes = content.encode('utf-8')
        
        if language == 'go':
            # Go语言的const声明可能包含多个常量
            for child in node.children:
                if child.type == 'const_spec':
                    # 提取整个const_spec的代码
                    const_code = content_bytes[child.start_byte:child.end_byte].decode('utf-8')
                    constants.append(const_code.strip())
        
        return constants
    
    def _extract_variable_info(self, node, content: str, language: str) -> List[str]:
        """提取变量信息，返回完整的变量声明代码"""
        variables = []
        content_bytes = content.encode('utf-8')
        
        if language == 'go' and node.type == 'var_declaration':
            for child in node.children:
                if child.type == 'var_spec':
                    # 单个变量声明，提取整个var_spec的代码
                    var_code = content_bytes[child.start_byte:child.end_byte].decode('utf-8')
                    variables.append(var_code.strip())
                elif child.type == 'var_spec_list':
                    # 多个变量声明在同一个var块中
                    for spec_child in child.children:
                        if spec_child.type == 'var_spec':
                            var_code = content_bytes[spec_child.start_byte:spec_child.end_byte].decode('utf-8')
                            variables.append(var_code.strip())
        return variables
    
    def _extract_package_info(self, node, content: str, language: str) -> Optional[str]:
        """提取包信息"""
        content_bytes = content.encode('utf-8')
        
        if language == 'go':
            # Go语言的package声明，查找package_identifier子节点
            for child in node.children:
                if child.type == 'package_identifier':
                    package_name = content_bytes[child.start_byte:child.end_byte].decode('utf-8')
                    return package_name.strip()
        
        return None
    
    def _extract_nodes(self, node, content: str, file_path: str, language: str, nodes: List[CodeNode], file_metadata: Dict[str, Any] = None):
        """递归提取AST节点"""
        lines = content.split('\n')
        
        # 定义需要提取的节点类型
        target_node_types = {
            'go': ['function_declaration', 'type_declaration', 'method_declaration']
        }
        
        if node.type in target_node_types.get(language, []):
            # 提取节点名称
            name = self._extract_node_name(node, content, language)
            if name:
                # 提取节点内容
                start_line = node.start_point[0]
                end_line = node.end_point[0]
                node_content = '\n'.join(lines[start_line:end_line + 1])
                
                # 提取父级上下文
                parent_context = self._extract_parent_context(node, content)
                
                # 提取层级关系信息
                class_name = self._extract_class_name(node, content, language)
                module_name = self._extract_module_name(file_path)
                
                # 提取方法调用关系
                called_methods = self._extract_method_calls(node, content, language)
                
                # 获取文件级别元数据，如果没有提供则使用空值
                if file_metadata is None:
                    file_metadata = {'imports': [], 'constants': [], 'variables': [], 'package': None}
                
                code_node = CodeNode(
                    node_type=node.type,
                    name=name,  # 使用完全限定名
                    content=node_content,
                    start_line=start_line + 1,  # 转为1-based行号
                    end_line=end_line + 1,
                    file_path=file_path,
                    language=language,
                    parent_context=parent_context,
                    docstring="",
                    class_name=class_name,
                    module_name=module_name,
                    called_methods=called_methods,
                    # 添加文件级别元数据
                    file_imports=file_metadata.get('imports', []),
                    file_constants=file_metadata.get('constants', []),
                    file_variables=file_metadata.get('variables', []),
                    file_package=file_metadata.get('package')
                )
                nodes.append(code_node)
        
        # 递归处理子节点
        for child in node.children:
            self._extract_nodes(child, content, file_path, language, nodes, file_metadata)
    
    def _extract_node_name(self, node, content: str, language: str) -> Optional[str]:
        """提取节点名称"""
        # 根据不同语言的AST结构提取名称
        name_fields = {
            'python': ['name'],
            'javascript': ['name'],
            'typescript': ['name'],
            'java': ['name'],
            'cpp': ['name'],
            'c': ['name'],
            'go': ['name'],
            'rust': ['name']
        }
        
        # 将content转换为bytes以确保正确的字节偏移计算
        content_bytes = content.encode('utf-8')
        
        for field in name_fields.get(language, ['name']):
            name_node = node.child_by_field_name(field)
            if name_node:
                # 使用字节偏移提取名称
                raw_name_bytes = content_bytes[name_node.start_byte:name_node.end_byte]
                try:
                    raw_name = raw_name_bytes.decode('utf-8')
                    
                    # 验证提取的名称是否合理
                    if raw_name and not any(char in raw_name for char in ['(', ')', '{', '}', '\n', '\r']):
                        clean_name = raw_name.strip()
                        if clean_name and len(clean_name) <= 100:
                            return clean_name
                except UnicodeDecodeError:
                    continue
        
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
        if language == 'go' and node.type == 'method_declaration':
            # Go语言的method，从receiver中提取类型信息
            # 使用field_name查找receiver
            receiver_node = node.child_by_field_name('receiver')
            if receiver_node and receiver_node.type == 'parameter_list':
                # 将content转换为bytes以确保正确的字节偏移计算
                content_bytes = content.encode('utf-8')
                
                # 在receiver的parameter_list中查找parameter_declaration
                for param_child in receiver_node.children:
                    if param_child.type == 'parameter_declaration':
                        # 在parameter_declaration中找类型信息
                        for type_child in param_child.children:
                            if type_child.type == 'pointer_type':
                                # 处理指针类型 *UserService
                                for ptr_child in type_child.children:
                                    if ptr_child.type == 'type_identifier':
                                        try:
                                            class_name_bytes = content_bytes[ptr_child.start_byte:ptr_child.end_byte]
                                            return class_name_bytes.decode('utf-8')
                                        except (UnicodeDecodeError, IndexError):
                                            continue
                            elif type_child.type == 'type_identifier':
                                # 处理普通类型 UserService
                                try:
                                    class_name_bytes = content_bytes[type_child.start_byte:type_child.end_byte]
                                    return class_name_bytes.decode('utf-8')
                                except (UnicodeDecodeError, IndexError):
                                    continue
                        break  # 只处理第一个parameter_declaration
        
        # 其他语言的类名提取逻辑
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
            if language == 'go':
                if n.type == 'call_expression':
                    # Go语言的函数调用
                    func_node = n.child_by_field_name('function')
                    if func_node:
                        if func_node.type == 'identifier':
                            # 直接函数调用: func()
                            method_name = content[func_node.start_byte:func_node.end_byte]
                            called_methods.append(method_name)
                        elif func_node.type == 'selector_expression':
                            # 方法调用: obj.method()
                            field_node = func_node.child_by_field_name('field')
                            if field_node:
                                method_name = content[field_node.start_byte:field_node.end_byte]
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