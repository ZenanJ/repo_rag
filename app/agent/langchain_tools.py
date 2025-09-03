from typing import Optional, Dict, Any
from langchain.tools import tool
import logging

from ..storage.code_query_functions import get_code_by_file_and_line, get_code_by_qualified_name
from ..search.code_block_search import CodeBlockSearch

logger = logging.getLogger(__name__)


@tool
def code_by_file_line(file_path: str, line_number: int) -> str:
    """根据文件路径和行号查询对应的代码内容"""
    logger.info(f"[code_by_file_line] 输入参数: file_path={file_path}, line_number={line_number}")
    try:
        result = get_code_by_file_and_line(file_path, line_number)
        if result:
            output = f"找到代码块:\n文件: {result.get('file_path')}\n行号: {result.get('start_line')}-{result.get('end_line')}\n代码内容:\n{result.get('content')}"
            logger.info(f"[code_by_file_line] 输出结果: 成功找到代码块，文件={result.get('file_path')}, 行号={result.get('start_line')}-{result.get('end_line')}")
            return output
        else:
            output = f"未找到文件 {file_path} 第 {line_number} 行的代码"
            logger.info(f"[code_by_file_line] 输出结果: {output}")
            return output
    except Exception as e:
        logger.error(f"查询代码时出错: {e}")
        output = f"查询代码时出错: {str(e)}"
        return output


@tool
def code_by_qualified_name(service_name: str, package_name: str, class_name: Optional[str], method_name: str) -> str:
    """根据服务名、包名、类名、方法名查询对应的代码内容"""
    logger.info(f"[code_by_qualified_name] 输入参数: service_name={service_name}, package_name={package_name}, class_name={class_name}, method_name={method_name}")
    try:
        result = get_code_by_qualified_name(service_name, package_name, class_name, method_name)
        if result:
            output = f"找到代码块:\n服务: {service_name}\n包: {package_name}\n类: {class_name or 'N/A'}\n方法: {method_name}\n文件: {result.get('file_path')}\n行号: {result.get('start_line')}-{result.get('end_line')}\n代码内容:\n{result.get('code_content')}"
            logger.info(f"[code_by_qualified_name] 输出结果: 成功找到代码块，文件={result.get('file_path')}, 行号={result.get('start_line')}-{result.get('end_line')}")
            return output
        else:
            output = f"未找到 {service_name}.{package_name}.{class_name or ''}.{method_name} 的代码"
            logger.info(f"[code_by_qualified_name] 输出结果: {output}")
            return output
    except Exception as e:
        logger.error(f"查询代码时出错: {e}")
        output = f"查询代码时出错: {str(e)}"
        return output


# 全局变量用于缓存CodeBlockSearch实例
_code_block_search = None

def get_code_block_search():
    """获取CodeBlockSearch实例（单例模式）"""
    global _code_block_search
    if _code_block_search is None:
        _code_block_search = CodeBlockSearch()
    return _code_block_search

@tool
def downstream_code_analysis(import_path: str, method_name: str) -> str:
    """根据import路径和方法名查询下游代码，用于分析代码依赖关系"""
    logger.info(f"[downstream_code_analysis] 输入参数: import_path={import_path}, method_name={method_name}")
    try:
        code_block_search = get_code_block_search()
        result = code_block_search.get_code_block_by_import_path_and_method_name(import_path, method_name)
        if result:
            output = f"找到下游代码块:\nImport路径: {import_path}\n方法: {method_name}\n文件: {result.get('file_path')}\n行号: {result.get('start_line')}-{result.get('end_line')}\n代码内容:\n{result.get('code_content')}"
            logger.info(f"[downstream_code_analysis] 输出结果: 成功找到下游代码块，文件={result.get('file_path')}, 行号={result.get('start_line')}-{result.get('end_line')}")
            return output
        else:
            output = f"未找到 {import_path}.{method_name} 的下游代码"
            logger.info(f"[downstream_code_analysis] 输出结果: {output}")
            return output
    except Exception as e:
        logger.error(f"查询下游代码时出错: {e}")
        output = f"查询下游代码时出错: {str(e)}"
        return output


# 工具列表
LANGCHAIN_TOOLS = [
    code_by_file_line,
    code_by_qualified_name,
    downstream_code_analysis
]