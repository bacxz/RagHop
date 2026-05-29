"""
测试文件上传功能
"""
import sys
from pathlib import Path

def test_upload_validation():
    """测试上传验证功能"""
    print("=" * 60)
    print("测试1: 文件上传验证")
    print("=" * 60)

    test_cases = [
        {
            "name": "空文件路径",
            "file_path": "",
            "kb_name": "test_kb",
            "expected": "应返回错误: 请选择要上传的文件"
        },
        {
            "name": "空知识库名称",
            "file_path": str(Path("test.pdf")),
            "kb_name": "",
            "expected": "应返回错误: 请输入知识库名称"
        },
        {
            "name": "纯空格知识库名称",
            "file_path": str(Path("test.pdf")),
            "kb_name": "   ",
            "expected": "应返回错误: 知识库名称不能为空或仅包含空格"
        },
        {
            "name": "不存在的文件",
            "file_path": str(Path("nonexistent.pdf")),
            "kb_name": "test_kb",
            "expected": "应返回错误: 文件不存在或路径无效"
        },
        {
            "name": "非PDF文件",
            "file_path": str(Path("test.txt")),
            "kb_name": "test_kb",
            "expected": "应返回错误: 只支持上传PDF格式的文件"
        }
    ]

    from app import MedicalRAGInterface
    interface = MedicalRAGInterface()

    for i, test in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {test['name']}")
        result = interface.upload_documents([test['file_path']], test['kb_name'])
        print(f"  结果: {result}")
        print(f"  期望: {test['expected']}")
        if "❌" in result:
            print("  ✅ 测试通过")
        else:
            print("  ❌ 测试失败")

def test_launch_interface():
    """测试启动界面配置"""
    print("\n" + "=" * 60)
    print("测试2: 启动界面配置")
    print("=" * 60)

    try:
        from app import launch_interface
        import inspect
        sig = inspect.signature(launch_interface)
        params = sig.parameters

        print(f"\nlaunch_interface 函数参数:")
        for name, param in params.items():
            default = param.default if param.default != inspect.Parameter.empty else "无"
            print(f"  - {name}: 默认值 = {default}")

        if 'max_file_size' in params:
            print("\n✅ max_file_size 参数已添加")
        else:
            print("\n❌ max_file_size 参数未找到")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")

def test_document_processing():
    """测试文档处理功能"""
    print("\n" + "=" * 60)
    print("测试3: 文档处理验证")
    print("=" * 60)

    try:
        from questions_processing import MedicalRAGPipeline
        from config import MedicalRAGConfig
        from pathlib import Path

        config = MedicalRAGConfig()
        pipeline = MedicalRAGPipeline(
            kb_base_dir=Path("./test_knowledge_bases"),
            config=config
        )

        test_cases = [
            {
                "name": "不存在的文件",
                "file_path": Path("nonexistent.pdf"),
                "kb_name": "test_kb",
                "should_fail": True
            },
            {
                "name": "非PDF文件",
                "file_path": Path("test.txt"),
                "kb_name": "test_kb",
                "should_fail": True
            }
        ]

        for i, test in enumerate(test_cases, 1):
            print(f"\n测试 {i}: {test['name']}")
            result = pipeline.process_document(test['file_path'], test['kb_name'])
            print(f"  结果: {result}")

            if test['should_fail'] and "❌" in result:
                print("  ✅ 测试通过")
            elif not test['should_fail'] and "✅" in result:
                print("  ✅ 测试通过")
            else:
                print("  ❌ 测试失败")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("开始测试文件上传功能...\n")

    try:
        test_upload_validation()
        test_launch_interface()
        test_document_processing()

        print("\n" + "=" * 60)
        print("所有测试完成")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
