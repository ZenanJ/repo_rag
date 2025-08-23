"""错误日志解析器

解析各种格式的错误日志，提取关键信息
"""

import re
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class ErrorType(Enum):
    """错误类型枚举"""
    RUNTIME_ERROR = "runtime_error"
    COMPILE_ERROR = "compile_error"
    SYNTAX_ERROR = "syntax_error"
    IMPORT_ERROR = "import_error"
    TYPE_ERROR = "type_error"
    ATTRIBUTE_ERROR = "attribute_error"
    KEY_ERROR = "key_error"
    INDEX_ERROR = "index_error"
    VALUE_ERROR = "value_error"
    NETWORK_ERROR = "network_error"
    DATABASE_ERROR = "database_error"
    UNKNOWN = "unknown"

@dataclass
class ErrorInfo:
    """错误信息数据结构"""
    error_type: ErrorType
    error_message: str
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    function_name: Optional[str] = None
    class_name: Optional[str] = None
    stack_trace: List[str] = None
    error_keywords: List[str] = None
    context_lines: List[str] = None
    timestamp: Optional[str] = None
    service_name: Optional[str] = None
    
    def __post_init__(self):
        if self.stack_trace is None:
            self.stack_trace = []
        if self.error_keywords is None:
            self.error_keywords = []
        if self.context_lines is None:
            self.context_lines = []
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "error_type": self.error_type.value,
            "error_message": self.error_message,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "function_name": self.function_name,
            "class_name": self.class_name,
            "stack_trace": self.stack_trace,
            "error_keywords": self.error_keywords,
            "context_lines": self.context_lines,
            "timestamp": self.timestamp,
            "service_name": self.service_name
        }

class ErrorLogParser:
    """错误日志解析器"""
    
    def __init__(self):
        self._init_patterns()
    
    def _init_patterns(self):
        """初始化正则表达式模式"""
        # Python错误模式
        self.python_patterns = {
            'traceback': re.compile(r'Traceback \(most recent call last\):'),
            'file_line': re.compile(r'File "([^"]+)", line (\d+)'),
            'function': re.compile(r'in (\w+)'),
            'error_type': re.compile(r'(\w+Error|\w+Exception): (.+)'),
            'syntax_error': re.compile(r'SyntaxError: (.+)'),
        }
        
        # Java错误模式
        self.java_patterns = {
            'exception': re.compile(r'(\w+(?:\.\w+)*Exception): (.+)'),
            'at_line': re.compile(r'at ([\w\.]+)\(([^:]+):(\d+)\)'),
            'caused_by': re.compile(r'Caused by: (.+)'),
        }
        
        # Go错误模式
        self.go_patterns = {
            'panic': re.compile(r'panic: (.+)'),
            'goroutine': re.compile(r'goroutine \d+ \[.+\]:'),
            'file_line': re.compile(r'([^\s]+):(\d+)'),
        }
        
        # JavaScript错误模式
        self.js_patterns = {
            'error': re.compile(r'(\w+Error): (.+)'),
            'at_line': re.compile(r'at (.+) \(([^:]+):(\d+):(\d+)\)'),
            'stack': re.compile(r'\s+at .+'),
        }
        
        # 通用错误关键词
        self.error_keywords = [
            'error', 'exception', 'failed', 'failure', 'panic', 'fatal',
            'timeout', 'connection', 'refused', 'denied', 'not found',
            'invalid', 'illegal', 'null', 'undefined', 'missing'
        ]
    
    async def parse(self, error_log: str) -> ErrorInfo:
        """解析错误日志
        
        Args:
            error_log: 错误日志内容
            
        Returns:
            ErrorInfo: 解析后的错误信息
        """
        logger.debug("开始解析错误日志")
        
        # 预处理日志
        lines = error_log.strip().split('\n')
        
        # 检测编程语言和错误类型
        language = self._detect_language(error_log)
        logger.debug(f"检测到编程语言: {language}")
        
        # 根据语言选择解析方法
        if language == 'python':
            return await self._parse_python_error(lines)
        elif language == 'java':
            return await self._parse_java_error(lines)
        elif language == 'go':
            return await self._parse_go_error(lines)
        elif language == 'javascript':
            return await self._parse_javascript_error(lines)
        else:
            return await self._parse_generic_error(lines)
    
    def _detect_language(self, error_log: str) -> str:
        """检测编程语言"""
        if 'Traceback' in error_log and 'File "' in error_log:
            return 'python'
        elif 'Exception in thread' in error_log or '.java:' in error_log:
            return 'java'
        elif 'panic:' in error_log or 'goroutine' in error_log:
            return 'go'
        elif 'Error:' in error_log and '.js:' in error_log:
            return 'javascript'
        else:
            return 'unknown'
    
    async def _parse_python_error(self, lines: List[str]) -> ErrorInfo:
        """解析Python错误"""
        error_info = ErrorInfo(
            error_type=ErrorType.UNKNOWN,
            error_message=""
        )
        
        stack_trace = []
        in_traceback = False
        
        for line in lines:
            line = line.strip()
            
            # 检测Traceback开始
            if self.python_patterns['traceback'].search(line):
                in_traceback = True
                continue
            
            if in_traceback:
                stack_trace.append(line)
                
                # 提取文件和行号
                file_match = self.python_patterns['file_line'].search(line)
                if file_match:
                    error_info.file_path = file_match.group(1)
                    error_info.line_number = int(file_match.group(2))
                
                # 提取函数名
                func_match = self.python_patterns['function'].search(line)
                if func_match:
                    error_info.function_name = func_match.group(1)
                
                # 提取错误类型和消息
                error_match = self.python_patterns['error_type'].search(line)
                if error_match:
                    error_type_str = error_match.group(1)
                    error_info.error_message = error_match.group(2)
                    error_info.error_type = self._map_error_type(error_type_str)
        
        error_info.stack_trace = stack_trace
        error_info.error_keywords = self._extract_keywords(error_info.error_message)
        
        return error_info
    
    async def _parse_java_error(self, lines: List[str]) -> ErrorInfo:
        """解析Java错误"""
        error_info = ErrorInfo(
            error_type=ErrorType.UNKNOWN,
            error_message=""
        )
        
        stack_trace = []
        
        for line in lines:
            line = line.strip()
            stack_trace.append(line)
            
            # 提取异常类型和消息
            exception_match = self.java_patterns['exception'].search(line)
            if exception_match:
                error_type_str = exception_match.group(1)
                error_info.error_message = exception_match.group(2)
                error_info.error_type = self._map_error_type(error_type_str)
            
            # 提取文件、方法和行号
            at_match = self.java_patterns['at_line'].search(line)
            if at_match and not error_info.file_path:
                error_info.function_name = at_match.group(1)
                error_info.file_path = at_match.group(2)
                error_info.line_number = int(at_match.group(3))
        
        error_info.stack_trace = stack_trace
        error_info.error_keywords = self._extract_keywords(error_info.error_message)
        
        return error_info
    
    async def _parse_go_error(self, lines: List[str]) -> ErrorInfo:
        """解析Go错误"""
        error_info = ErrorInfo(
            error_type=ErrorType.RUNTIME_ERROR,
            error_message=""
        )
        
        stack_trace = []
        
        for line in lines:
            line = line.strip()
            stack_trace.append(line)
            
            # 提取panic消息
            panic_match = self.go_patterns['panic'].search(line)
            if panic_match:
                error_info.error_message = panic_match.group(1)
            
            # 提取文件和行号
            file_match = self.go_patterns['file_line'].search(line)
            if file_match and not error_info.file_path:
                error_info.file_path = file_match.group(1)
                error_info.line_number = int(file_match.group(2))
        
        error_info.stack_trace = stack_trace
        error_info.error_keywords = self._extract_keywords(error_info.error_message)
        
        return error_info
    
    async def _parse_javascript_error(self, lines: List[str]) -> ErrorInfo:
        """解析JavaScript错误"""
        error_info = ErrorInfo(
            error_type=ErrorType.UNKNOWN,
            error_message=""
        )
        
        stack_trace = []
        
        for line in lines:
            line = line.strip()
            stack_trace.append(line)
            
            # 提取错误类型和消息
            error_match = self.js_patterns['error'].search(line)
            if error_match:
                error_type_str = error_match.group(1)
                error_info.error_message = error_match.group(2)
                error_info.error_type = self._map_error_type(error_type_str)
            
            # 提取文件、函数和行号
            at_match = self.js_patterns['at_line'].search(line)
            if at_match and not error_info.file_path:
                error_info.function_name = at_match.group(1)
                error_info.file_path = at_match.group(2)
                error_info.line_number = int(at_match.group(3))
        
        error_info.stack_trace = stack_trace
        error_info.error_keywords = self._extract_keywords(error_info.error_message)
        
        return error_info
    
    async def _parse_generic_error(self, lines: List[str]) -> ErrorInfo:
        """解析通用错误"""
        error_info = ErrorInfo(
            error_type=ErrorType.UNKNOWN,
            error_message=" ".join(lines)
        )
        
        # 尝试提取关键信息
        for line in lines:
            # 查找文件路径模式
            file_patterns = [
                r'([\w/\\.-]+\.(py|java|go|js|cpp|c|h)):(\d+)',
                r'File "([^"]+)", line (\d+)',
                r'at ([^(]+)\(([^:]+):(\d+)'
            ]
            
            for pattern in file_patterns:
                match = re.search(pattern, line)
                if match and not error_info.file_path:
                    if len(match.groups()) >= 3:
                        error_info.file_path = match.group(1)
                        error_info.line_number = int(match.group(3))
                    elif len(match.groups()) >= 2:
                        error_info.file_path = match.group(1)
                        error_info.line_number = int(match.group(2))
                    break
        
        error_info.stack_trace = lines
        error_info.error_keywords = self._extract_keywords(error_info.error_message)
        
        return error_info
    
    def _map_error_type(self, error_type_str: str) -> ErrorType:
        """映射错误类型字符串到枚举"""
        error_type_lower = error_type_str.lower()
        
        if 'syntax' in error_type_lower:
            return ErrorType.SYNTAX_ERROR
        elif 'import' in error_type_lower or 'module' in error_type_lower:
            return ErrorType.IMPORT_ERROR
        elif 'type' in error_type_lower:
            return ErrorType.TYPE_ERROR
        elif 'attribute' in error_type_lower:
            return ErrorType.ATTRIBUTE_ERROR
        elif 'key' in error_type_lower:
            return ErrorType.KEY_ERROR
        elif 'index' in error_type_lower:
            return ErrorType.INDEX_ERROR
        elif 'value' in error_type_lower:
            return ErrorType.VALUE_ERROR
        elif 'network' in error_type_lower or 'connection' in error_type_lower:
            return ErrorType.NETWORK_ERROR
        elif 'database' in error_type_lower or 'sql' in error_type_lower:
            return ErrorType.DATABASE_ERROR
        elif 'compile' in error_type_lower:
            return ErrorType.COMPILE_ERROR
        else:
            return ErrorType.RUNTIME_ERROR
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取错误关键词"""
        if not text:
            return []
            
        text_lower = text.lower()
        keywords = []
        
        for keyword in self.error_keywords:
            if keyword in text_lower:
                keywords.append(keyword)
        
        # 提取引号中的内容
        quoted_content = re.findall(r'["\']([^"\']+)["\']', text)
        keywords.extend(quoted_content)
        
        # 提取可能的变量名或函数名
        identifiers = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', text)
        keywords.extend([identifier for identifier in identifiers if len(identifier) > 2])
        
        return list(set(keywords))  # 去重