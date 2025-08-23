"""AST分析器

提供代码语法树分析和代码块跳转功能
"""

import ast
import logging
import os
from typing import List, Dict, Optional, Any, Set, Tuple
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class ASTNode:
    """AST节点信息"""
    node_type: str  # 'function', 'class', 'import', 'call'
    name: str
    file_path: str
    line_number: int
    end_line: Optional[int] = None
    parent_class: Optional[str] = None
    parameters: List[str] = None
    return_type: Optional[str] = None
    dependencies: List[str] = None
    calls: List[str] = None
    
    def __post_init__(self):
        if self.parameters is None:
            self.parameters = []
        if self.dependencies is None:
            self.dependencies = []
        if self.calls is None:
            self.calls = []
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "node_type": self.node_type,
            "name": self.name,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "end_line": self.end_line,
            "parent_class": self.parent_class,
            "parameters": self.parameters,
            "return_type": self.return_type,
            "dependencies": self.dependencies,
            "calls": self.calls
        }

class PythonASTVisitor(ast.NodeVisitor):
    """Python AST访问器"""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.nodes = []
        self.current_class = None
        self.imports = set()
        self.function_calls = []
    
    def visit_Import(self, node):
        """访问import语句"""
        for alias in node.names:
            self.imports.add(alias.name)
            ast_node = ASTNode(
                node_type="import",
                name=alias.name,
                file_path=self.file_path,
                line_number=node.lineno
            )
            self.nodes.append(ast_node)
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node):
        """访问from import语句"""
        module = node.module or ""
        for alias in node.names:
            import_name = f"{module}.{alias.name}" if module else alias.name
            self.imports.add(import_name)
            ast_node = ASTNode(
                node_type="import",
                name=import_name,
                file_path=self.file_path,
                line_number=node.lineno
            )
            self.nodes.append(ast_node)
        self.generic_visit(node)
    
    def visit_ClassDef(self, node):
        """访问类定义"""
        old_class = self.current_class
        self.current_class = node.name
        
        # 提取基类
        base_classes = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                base_classes.append(base.id)
            elif isinstance(base, ast.Attribute):
                base_classes.append(self._get_attribute_name(base))
        
        ast_node = ASTNode(
            node_type="class",
            name=node.name,
            file_path=self.file_path,
            line_number=node.lineno,
            end_line=getattr(node, 'end_lineno', None),
            dependencies=base_classes
        )
        self.nodes.append(ast_node)
        
        self.generic_visit(node)
        self.current_class = old_class
    
    def visit_FunctionDef(self, node):
        """访问函数定义"""
        # 提取参数
        parameters = []
        for arg in node.args.args:
            parameters.append(arg.arg)
        
        # 提取返回类型
        return_type = None
        if node.returns:
            if isinstance(node.returns, ast.Name):
                return_type = node.returns.id
            elif isinstance(node.returns, ast.Attribute):
                return_type = self._get_attribute_name(node.returns)
        
        # 提取函数调用
        call_visitor = FunctionCallVisitor()
        call_visitor.visit(node)
        
        ast_node = ASTNode(
            node_type="function",
            name=node.name,
            file_path=self.file_path,
            line_number=node.lineno,
            end_line=getattr(node, 'end_lineno', None),
            parent_class=self.current_class,
            parameters=parameters,
            return_type=return_type,
            calls=call_visitor.calls
        )
        self.nodes.append(ast_node)
        
        self.generic_visit(node)
    
    def visit_AsyncFunctionDef(self, node):
        """访问异步函数定义"""
        self.visit_FunctionDef(node)  # 复用同步函数的逻辑
    
    def _get_attribute_name(self, node):
        """获取属性名称"""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._get_attribute_name(node.value)}.{node.attr}"
        else:
            return str(node)

class FunctionCallVisitor(ast.NodeVisitor):
    """函数调用访问器"""
    
    def __init__(self):
        self.calls = []
    
    def visit_Call(self, node):
        """访问函数调用"""
        if isinstance(node.func, ast.Name):
            self.calls.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            self.calls.append(self._get_call_name(node.func))
        
        self.generic_visit(node)
    
    def _get_call_name(self, node):
        """获取调用名称"""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            base = self._get_call_name(node.value)
            return f"{base}.{node.attr}"
        else:
            return "unknown"

class ASTAnalyzer:
    """AST分析器"""
    
    def __init__(self):
        self.supported_extensions = {'.py', '.pyx'}  # 支持的文件扩展名
        self.node_cache = {}  # 节点缓存
        self.dependency_graph = {}  # 依赖图
    
    async def analyze_file(self, file_path: str) -> List[ASTNode]:
        """分析单个文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            List[ASTNode]: AST节点列表
        """
        logger.debug(f"分析文件: {file_path}")
        
        # 检查缓存
        if file_path in self.node_cache:
            return self.node_cache[file_path]
        
        if not os.path.exists(file_path):
            logger.warning(f"文件不存在: {file_path}")
            return []
        
        # 检查文件扩展名
        if not any(file_path.endswith(ext) for ext in self.supported_extensions):
            logger.debug(f"不支持的文件类型: {file_path}")
            return []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 解析AST
            tree = ast.parse(content, filename=file_path)
            
            # 访问AST节点
            visitor = PythonASTVisitor(file_path)
            visitor.visit(tree)
            
            # 缓存结果
            self.node_cache[file_path] = visitor.nodes
            
            logger.debug(f"文件 {file_path} 分析完成，找到 {len(visitor.nodes)} 个节点")
            return visitor.nodes
            
        except SyntaxError as e:
            logger.error(f"语法错误 {file_path}: {e}")
            return []
        except Exception as e:
            logger.error(f"分析文件失败 {file_path}: {e}")
            return []
    
    async def analyze_directory(self, directory_path: str) -> Dict[str, List[ASTNode]]:
        """分析目录中的所有文件
        
        Args:
            directory_path: 目录路径
            
        Returns:
            Dict[str, List[ASTNode]]: 文件路径到AST节点列表的映射
        """
        logger.info(f"分析目录: {directory_path}")
        
        results = {}
        
        for root, dirs, files in os.walk(directory_path):
            # 跳过隐藏目录和常见的忽略目录
            dirs[:] = [d for d in dirs if not d.startswith('.') and d not in {
                '__pycache__', 'node_modules', 'venv', 'env', '.git'
            }]
            
            for file in files:
                if any(file.endswith(ext) for ext in self.supported_extensions):
                    file_path = os.path.join(root, file)
                    nodes = await self.analyze_file(file_path)
                    if nodes:
                        results[file_path] = nodes
        
        logger.info(f"目录分析完成，处理了 {len(results)} 个文件")
        return results
    
    async def find_function(self, directory_path: str, function_name: str) -> List[ASTNode]:
        """查找指定函数
        
        Args:
            directory_path: 搜索目录
            function_name: 函数名
            
        Returns:
            List[ASTNode]: 匹配的函数节点列表
        """
        logger.debug(f"查找函数: {function_name}")
        
        results = []
        file_nodes = await self.analyze_directory(directory_path)
        
        for file_path, nodes in file_nodes.items():
            for node in nodes:
                if node.node_type == "function" and node.name == function_name:
                    results.append(node)
        
        logger.debug(f"找到 {len(results)} 个匹配的函数")
        return results
    
    async def find_class(self, directory_path: str, class_name: str) -> List[ASTNode]:
        """查找指定类
        
        Args:
            directory_path: 搜索目录
            class_name: 类名
            
        Returns:
            List[ASTNode]: 匹配的类节点列表
        """
        logger.debug(f"查找类: {class_name}")
        
        results = []
        file_nodes = await self.analyze_directory(directory_path)
        
        for file_path, nodes in file_nodes.items():
            for node in nodes:
                if node.node_type == "class" and node.name == class_name:
                    results.append(node)
        
        logger.debug(f"找到 {len(results)} 个匹配的类")
        return results
    
    async def get_function_dependencies(self, function_node: ASTNode) -> List[ASTNode]:
        """获取函数的依赖
        
        Args:
            function_node: 函数节点
            
        Returns:
            List[ASTNode]: 依赖的节点列表
        """
        logger.debug(f"获取函数 {function_node.name} 的依赖")
        
        dependencies = []
        
        # 获取函数调用的依赖
        for call in function_node.calls:
            # 在同一文件中查找
            file_nodes = await self.analyze_file(function_node.file_path)
            for node in file_nodes:
                if node.node_type == "function" and node.name == call:
                    dependencies.append(node)
        
        return dependencies
    
    async def build_call_graph(self, directory_path: str) -> Dict[str, List[str]]:
        """构建调用图
        
        Args:
            directory_path: 目录路径
            
        Returns:
            Dict[str, List[str]]: 调用图，键为函数名，值为被调用的函数列表
        """
        logger.info("构建调用图")
        
        call_graph = {}
        file_nodes = await self.analyze_directory(directory_path)
        
        for file_path, nodes in file_nodes.items():
            for node in nodes:
                if node.node_type == "function":
                    function_key = f"{file_path}:{node.name}"
                    call_graph[function_key] = node.calls
        
        logger.info(f"调用图构建完成，包含 {len(call_graph)} 个函数")
        return call_graph
    
    async def find_callers(self, directory_path: str, target_function: str) -> List[ASTNode]:
        """查找调用指定函数的所有函数
        
        Args:
            directory_path: 搜索目录
            target_function: 目标函数名
            
        Returns:
            List[ASTNode]: 调用者函数节点列表
        """
        logger.debug(f"查找调用 {target_function} 的函数")
        
        callers = []
        file_nodes = await self.analyze_directory(directory_path)
        
        for file_path, nodes in file_nodes.items():
            for node in nodes:
                if node.node_type == "function" and target_function in node.calls:
                    callers.append(node)
        
        logger.debug(f"找到 {len(callers)} 个调用者")
        return callers
    
    def clear_cache(self):
        """清空缓存"""
        self.node_cache.clear()
        self.dependency_graph.clear()
        logger.debug("AST缓存已清空")