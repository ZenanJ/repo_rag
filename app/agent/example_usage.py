#!/usr/bin/env python3
"""
智能错误分析工作流使用示例

本文件展示如何使用基于LangChain的智能错误分析工作流
"""

import os
import sys
from typing import Dict, Any

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.agent.workflow_interface import WorkflowInterface, analyze_error_simple


def example_basic_usage():
    """基本使用示例"""
    print("=== 基本使用示例 ===")
    
    # 示例错误信息
    file_path = "workspace/backend/application/group/invite/internal/domain/service/verified/verified.go"
    line_number = 88
    error_log = """
decorateVerifyRsp-Failure && err:type:framework, code:102, msg:fullLinkDeadline has already passed invite:&{ID:0 GuildID:667507004048657448 ChannelID:0 ChannelType:0 Mark:1 CreatorUIN:3440639948 Code:2qtxB7P1bC8 Type:13 Flag:1 ExpireTime:2053-01-18 23:59:59 +0000 UTC CreateTime:2025-09-03 02:47:52 +0000 UTC MemberID:0 BusinessParam:business_type:TYPE_GUILD_BATCH_C2C  business_param:"\\x08\\xcc\\xff\\xcf\\xe8\\x0c\\x12\\x05\\xa1\\xf3\\x8b\\xb6\\x07" Renewal:0 Share:0xc0045ed530}
"""
    
    # 使用简单函数进行分析
    result = analyze_error_simple(
        file_path=file_path,
        line_number=line_number,
        error_log=error_log,
        config={
            # "model_name": "gpt-4",
            # "openai_api_key": "your-api-key-here"  # 或设置环境变量
        }
    )
    
    if result["success"]:
        print("分析成功！")
        print("分析结果:")
        print(result["analysis_result"])
    else:
        print(f"分析失败: {result['error']}")


def example_advanced_usage():
    """高级使用示例"""
    print("\n=== 高级使用示例 ===")
    
    # 创建工作流接口
    workflow = WorkflowInterface({
        "model_name": "gpt-4",
        # "openai_api_key": "your-api-key-here"
    })
    
    # 示例错误信息
    file_path = "/app/service/user_service.py"
    line_number = 156
    error_log = """
ERROR: Database connection failed
psycopg2.OperationalError: could not connect to server: Connection refused
    Is the server running on host "localhost" and accepting TCP/IP connections on port 5432?
"""
    
    # 进行初始分析
    result = workflow.analyze_error(file_path, line_number, error_log)
    
    if result["success"]:
        print("初始分析完成:")
        print(result["analysis_result"])
        
        # 继续分析，添加额外上下文
        additional_context = "请检查数据库配置和连接池设置，这个错误在生产环境中偶尔出现。"
        continue_result = workflow.continue_analysis(additional_context)
        
        if continue_result["success"]:
            print("\n继续分析结果:")
            print(continue_result["analysis_result"])
        
        # 获取完整分析报告
        report = workflow.get_analysis_report()
        if report["success"]:
            print("\n=== 完整分析报告 ===")
            print(f"对话轮次: {len(report['report']['conversation_summary'])}")
            print(f"最终结论: {report['report']['final_conclusion'][:200]}...")
    
    else:
        print(f"分析失败: {result['error']}")


def example_workflow_status():
    """工作流状态示例"""
    print("\n=== 工作流状态示例 ===")
    
    workflow = WorkflowInterface()
    status = workflow.get_workflow_status()
    
    print(f"工作流已初始化: {status['initialized']}")
    print(f"模型名称: {status['config']['model_name']}")
    print(f"有API密钥: {status['config']['has_api_key']}")
    print(f"记忆大小: {status['memory_size']}")


if __name__ == "__main__":
    print("智能错误分析工作流使用示例")
    print("注意: 需要设置OPENAI_API_KEY环境变量或在配置中提供API密钥")
    
    try:
        # 检查API密钥
        if not os.getenv("OPENAI_API_KEY"):
            print("\n警告: 未设置OPENAI_API_KEY环境变量，示例将无法正常运行")
            print("请设置环境变量: export OPENAI_API_KEY='your-api-key'")
        
        # 运行示例
        example_workflow_status()
        example_basic_usage()  # 取消注释以运行基本示例
        # example_advanced_usage()  # 取消注释以运行高级示例
        
    except Exception as e:
        print(f"运行示例时出错: {e}")
        import traceback
        traceback.print_exc()