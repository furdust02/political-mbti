"""
政治人格MBTI测试 - 命令行入口
"""

import json
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.mbti.test_engine import MBTITest


def display_results(analysis: dict):
    """显示分析结果"""
    print("\n" + "=" * 60)
    print("你的政治人格分析报告")
    print("=" * 60 + "\n")

    print(f"意识形态标签: {analysis['ideology_label']}\n")

    print("各维度立场:")
    print("-" * 60)
    for dim, stance in analysis['dimensions'].items():
        print(f"• {dim}: {stance}")

    print("\n" + "=" * 60)
    print("详细解析:")
    print("=" * 60)
    print(f"\n{analysis['analysis']}\n")
    print("=" * 60)


def save_results(questions: dict, answers: list, analysis: dict):
    """保存测试结果"""
    result = {
        "questions": questions,
        "answers": answers,
        "analysis": analysis
    }

    filename = "political_personality_result.json"
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n测试结果已保存到: {filename}")


def main():
    """主函数"""
    print("=" * 60)
    print("欢迎参加政治人格MBTI测试")
    print("=" * 60)
    print("\n正在生成测试问题...\n")

    test = MBTITest()

    # 生成问题
    questions = test.generate_questions()
    if not questions:
        print("问题生成失败，请检查API配置后重试。")
        return

    print(f"已生成 {len(questions['questions'])} 个问题\n")
    print("=" * 60)

    # 收集用户回答
    answers = []
    for q in questions['questions']:
        print(f"\n问题 {q['id']}:")
        print(f"{q['question']}")
        print(f"(维度: {q['dimension']})")
        print("-" * 60)
        answer = input("请输入你的回答: ")
        answers.append(answer)
        print()

    print("\n" + "=" * 60)
    print("正在分析你的回答...")
    print("=" * 60 + "\n")

    # 分析回答
    analysis = test.analyze_responses(questions, answers)
    if not analysis:
        print("分析失败，请重试。")
        return

    # 显示结果
    display_results(analysis)

    # 保存结果
    save_results(questions, answers, analysis)


if __name__ == "__main__":
    main()
