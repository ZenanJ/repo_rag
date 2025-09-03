#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试用例：验证大模型多轮思考和工具调用能力

这个测试用例设计了一个需要多轮分析的错误场景，
用于验证大模型是否能够：
1. 正确分析初始代码块
2. 判断信息是否足够
3. 主动调用downstream_code_analysis工具
4. 进行多轮迭代分析
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from repo_rag.app.agent.workflow_interface import analyze_error_simple
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_multi_round_analysis():
    """
    测试多轮分析能力
    
    场景描述：
    - 错误发生在一个调用链中：main -> processData -> validateInput
    - 初始代码块只显示了main函数，错误信息指向数据验证失败
    - 大模型需要下探到processData和validateInput函数才能找到根本原因
    """
    
    # 测试参数
    file_path = "workspace/backend/application/data/processor/main.go"
    line_number = 45
    error_log = """
ERROR: Data validation failed
Time: 2024-01-15 10:30:45
Error: invalid input format: expected JSON but got malformed data
Stack trace:
  at validateInput (processor/validator.go:23)
  at processData (processor/main.go:67)
  at main (processor/main.go:45)

Input data: {"user_id": 123, "data": [malformed_json_here}
Expected format: {"user_id": number, "data": valid_json_array}
"""
    
    print("=" * 80)
    print("开始测试：多轮分析和工具调用能力")
    print("=" * 80)
    print(f"文件路径: {file_path}")
    print(f"错误行号: {line_number}")
    print(f"错误日志:\n{error_log}")
    print("=" * 80)
    
    try:
        # 执行分析
        result = analyze_error_simple(
            file_path=file_path,
            line_number=line_number,
            error_log=error_log
        )
        
        # 检查结果
        if result["success"]:
            print("\n✅ 分析成功完成")
            print("\n📋 分析结果:")
            print("-" * 60)
            print(result["analysis_result"])
            print("-" * 60)
            
            # 检查是否包含多轮思考的证据
            analysis_text = result["analysis_result"].lower()
            
            # 验证点1: 是否进行了初步分析
            has_initial_analysis = any(keyword in analysis_text for keyword in [
                "第一步", "初步分析", "initial analysis", "首先分析"
            ])
            
            # 验证点2: 是否判断了信息充分性
            has_sufficiency_check = any(keyword in analysis_text for keyword in [
                "第二步", "判断", "是否需要", "信息", "足够", "不足"
            ])
            
            # 验证点3: 是否进行了深度分析
            has_deep_analysis = any(keyword in analysis_text for keyword in [
                "第三步", "深度分析", "下游", "调用", "downstream"
            ])
            
            # 验证点4: 是否给出了结论
            has_conclusion = any(keyword in analysis_text for keyword in [
                "第四步", "结论", "建议", "修复", "解决方案"
            ])
            
            # 验证点5: 检查对话历史中是否有工具调用
            chat_history = result.get("chat_history", [])
            tool_calls = []
            for message in chat_history:
                if hasattr(message, 'content') and 'downstream_code_analysis' in str(message.content):
                    tool_calls.append(message)
            
            print("\n🔍 验证结果:")
            print(f"✓ 初步分析: {'是' if has_initial_analysis else '否'}")
            print(f"✓ 信息充分性判断: {'是' if has_sufficiency_check else '否'}")
            print(f"✓ 深度分析: {'是' if has_deep_analysis else '否'}")
            print(f"✓ 结论和建议: {'是' if has_conclusion else '否'}")
            print(f"✓ 工具调用次数: {len(tool_calls)}")
            
            # 综合评分
            score = sum([
                has_initial_analysis,
                has_sufficiency_check, 
                has_deep_analysis,
                has_conclusion,
                len(tool_calls) > 0
            ])
            
            print(f"\n📊 综合评分: {score}/5")
            
            if score >= 4:
                print("🎉 测试通过！大模型表现优秀")
            elif score >= 3:
                print("⚠️  测试基本通过，但有改进空间")
            else:
                print("❌ 测试未通过，需要优化")
                
            # 显示对话历史（可选）
            if len(chat_history) > 0:
                print("\n💬 对话历史摘要:")
                for i, message in enumerate(chat_history[:5]):  # 只显示前5条
                    msg_type = type(message).__name__
                    content_preview = str(message.content)[:100] + "..." if len(str(message.content)) > 100 else str(message.content)
                    print(f"  {i+1}. [{msg_type}] {content_preview}")
                    
        else:
            print("❌ 分析失败")
            print(f"错误信息: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ 测试执行失败: {e}")
        import traceback
        traceback.print_exc()

def test_simple_case():
    """
    测试简单案例（不需要多轮分析）
    
    用于对比验证，确保大模型能够识别简单问题并直接给出答案
    """
    
    file_path = "workspace/backend/application/utils/helper.go"
    line_number = 15
    error_log = """
ERROR: Null pointer dereference
Time: 2024-01-15 10:35:20
Error: attempted to access field of nil pointer
Stack trace:
  at helper.go:15

Code context: user.Name = "John"  // user is nil here
"""
    
    print("\n" + "=" * 80)
    print("开始测试：简单案例（对比测试）")
    print("=" * 80)
    
    try:
        result = analyze_error_simple(
            file_path=file_path,
            line_number=line_number,
            error_log=error_log
        )
        
        if result["success"]:
            print("✅ 简单案例分析成功")
            analysis_text = result["analysis_result"].lower()
            
            # 对于简单案例，应该能直接给出结论，不需要太多工具调用
            chat_history = result.get("chat_history", [])
            tool_calls = len([msg for msg in chat_history if 'downstream_code_analysis' in str(getattr(msg, 'content', ''))])
            
            print(f"工具调用次数: {tool_calls} (简单案例应该较少)")
            
            if tool_calls <= 1:
                print("✅ 简单案例处理正确，没有过度分析")
            else:
                print("⚠️  简单案例可能存在过度分析")
        else:
            print("❌ 简单案例分析失败")
            
    except Exception as e:
        print(f"❌ 简单案例测试失败: {e}")

if __name__ == "__main__":
    print("🚀 启动错误分析工作流测试")
    print("\n测试目标:")
    print("1. 验证大模型是否能进行多轮思考")
    print("2. 验证是否能正确调用downstream_code_analysis工具")
    print("3. 验证是否能按照四步分析流程执行")
    print("4. 对比简单案例和复杂案例的处理差异")
    
    # 执行测试
    test_multi_round_analysis()
    test_simple_case()
    
    print("\n🏁 测试完成")