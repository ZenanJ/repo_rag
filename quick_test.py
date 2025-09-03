#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试脚本：验证大模型工具调用和多轮思考

使用方法：
    python quick_test.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from repo_rag.app.agent.workflow_interface import analyze_error_simple

def quick_test():
    """
    快速测试：验证大模型是否能正确进行多轮分析
    """
    
    print("🔍 快速测试：大模型多轮思考能力")
    print("-" * 50)
    
    # 设计一个需要下探分析的场景
    file_path = "workspace/backend/application/service/user_service.go"
    line_number = 89
    error_log = """
ERROR: Database connection timeout
Time: 2024-01-15 14:20:30
Error: failed to execute query after 30s timeout
Query: SELECT * FROM users WHERE status = 'active' AND last_login > ?
Stack trace:
  at executeQuery (database/connection.go:156)
  at findActiveUsers (service/user_service.go:89)
  at handleUserRequest (handler/user_handler.go:45)

Connection pool status: 95% utilized
Active connections: 190/200
Query queue length: 45
"""
    
    print(f"📁 文件: {file_path}")
    print(f"📍 行号: {line_number}")
    print(f"❌ 错误: Database connection timeout")
    print("-" * 50)
    
    try:
        print("🤖 开始分析...")
        result = analyze_error_simple(
            file_path=file_path,
            line_number=line_number, 
            error_log=error_log
        )
        
        if result["success"]:
            print("\n✅ 分析完成！")
            print("\n📋 分析结果:")
            print("=" * 60)
            print(result["analysis_result"])
            print("=" * 60)
            
            # 简单验证
            analysis = result["analysis_result"].lower()
            
            checks = {
                "包含初步分析": any(x in analysis for x in ["第一步", "初步", "首先"]),
                "包含判断步骤": any(x in analysis for x in ["第二步", "判断", "是否需要"]),
                "包含深度分析": any(x in analysis for x in ["第三步", "深度", "下游"]),
                "包含结论建议": any(x in analysis for x in ["第四步", "结论", "建议"])
            }
            
            print("\n🔍 验证结果:")
            for check, passed in checks.items():
                status = "✅" if passed else "❌"
                print(f"  {status} {check}")
                
            passed_count = sum(checks.values())
            print(f"\n📊 通过率: {passed_count}/{len(checks)} ({passed_count/len(checks)*100:.0f}%)")
            
            if passed_count >= 3:
                print("🎉 测试通过！大模型表现良好")
            else:
                print("⚠️  测试部分通过，可能需要调优")
                
        else:
            print("❌ 分析失败")
            print(f"错误: {result.get('error')}")
            
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    quick_test()