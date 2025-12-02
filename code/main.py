"""
年龄Persona对比解码实验主程序
使用7B模型作为主模型，7B模型作为对比模型
"""
# RTX 5090兼容性修复：必须在导入transformers之前应用
import torch

def fix_transformers_isin():
    """修复transformers中的isin_mps_friendly函数以支持RTX 5090"""
    try:
        import transformers.pytorch_utils as pytorch_utils
        
        original_isin = pytorch_utils.isin_mps_friendly
        
        def isin_mps_friendly_fixed(elements, test_elements):
            """修复版本：如果CUDA失败，回退到CPU"""
            try:
                return original_isin(elements, test_elements)
            except RuntimeError as e:
                if "no kernel image" in str(e) or "CUDA error" in str(e):
                    # CUDA失败，回退到CPU
                    elements_cpu = elements.cpu() if elements.is_cuda else elements
                    test_elements_cpu = test_elements.cpu() if test_elements.is_cuda else test_elements
                    result = torch.isin(elements_cpu, test_elements_cpu)
                    # 将结果移回原设备
                    if elements.is_cuda:
                        return result.to(elements.device)
                    return result
                else:
                    raise
        
        # 替换函数
        pytorch_utils.isin_mps_friendly = isin_mps_friendly_fixed
        return True
    except Exception:
        return False

def fix_transformers_generation():
    """修复transformers generation中的CUDA操作 - 保持GPU模式，只修复有问题的操作"""
    try:
        import transformers.generation.utils as gen_utils
        
        # 修复generate方法中的torch.sum(比较)操作
        original_generate = gen_utils.GenerationMixin.generate
        
        def generate_fixed(self, inputs=None, **kwargs):
            """修复版本：修复有问题的CUDA操作（torch.sum(比较)），但保持模型在GPU上"""
            # 在generation开始前，修复generation_config中的tensor操作
            if 'generation_config' in kwargs and kwargs['generation_config'] is not None:
                gen_config = kwargs['generation_config']
                # 修复_pad_token_tensor：如果它在CUDA上，确保相关操作在CPU上执行
                if hasattr(gen_config, '_pad_token_tensor') and gen_config._pad_token_tensor is not None:
                    if isinstance(gen_config._pad_token_tensor, torch.Tensor) and gen_config._pad_token_tensor.is_cuda:
                        # 保存原始tensor
                        original_pad_tensor = gen_config._pad_token_tensor
                        # 创建一个包装器，在需要比较操作时使用CPU版本
                        # 但保持tensor本身在CUDA上（用于其他操作）
                        pass  # 暂时不修改，让它在需要时失败并捕获
            
            # 调用原始generate方法，捕获CUDA错误并修复
            try:
                return original_generate(self, inputs, **kwargs)
            except RuntimeError as e:
                if "no kernel image" in str(e) or "CUDA error" in str(e):
                    # 检查错误是否来自torch.sum(比较)操作
                    error_str = str(e)
                    if "torch.sum" in error_str or "==" in error_str or "index_select" in error_str:
                        # 修复generation_config中的tensor，使其在CPU上执行比较操作
                        if 'generation_config' in kwargs and kwargs['generation_config'] is not None:
                            gen_config = kwargs['generation_config']
                            if hasattr(gen_config, '_pad_token_tensor') and gen_config._pad_token_tensor is not None:
                                if isinstance(gen_config._pad_token_tensor, torch.Tensor) and gen_config._pad_token_tensor.is_cuda:
                                    # 临时移到CPU（仅用于比较操作，模型仍在GPU上）
                                    gen_config._pad_token_tensor = gen_config._pad_token_tensor.cpu()
                        
                        # 重试
                        try:
                            return original_generate(self, inputs, **kwargs)
                        except RuntimeError as e2:
                            # 如果还是失败，尝试修复inputs中的tensor
                            if isinstance(inputs, torch.Tensor) and inputs.is_cuda:
                                # 只修复有问题的操作，不移动整个tensor
                                pass
                            raise e2
                raise
        
        gen_utils.GenerationMixin.generate = generate_fixed
        
        # 修复_prepare_special_tokens方法中的torch.sum(比较)操作
        original_prepare_special_tokens = gen_utils.GenerationMixin._prepare_special_tokens
        
        def _prepare_special_tokens_fixed(self, generation_config, kwargs_has_attention_mask, device=None):
            """修复版本：修复torch.sum(比较)操作，但保持device为CUDA"""
            try:
                return original_prepare_special_tokens(self, generation_config, kwargs_has_attention_mask, device)
            except RuntimeError as e:
                if "no kernel image" in str(e) or "CUDA error" in str(e):
                    # 修复_pad_token_tensor：如果它在CUDA上，移到CPU执行比较操作
                    if hasattr(generation_config, '_pad_token_tensor') and generation_config._pad_token_tensor is not None:
                        if isinstance(generation_config._pad_token_tensor, torch.Tensor) and generation_config._pad_token_tensor.is_cuda:
                            # 移到CPU（仅用于比较操作）
                            generation_config._pad_token_tensor = generation_config._pad_token_tensor.cpu()
                    
                    # 重试
                    return original_prepare_special_tokens(self, generation_config, kwargs_has_attention_mask, device)
                else:
                    raise
        
        gen_utils.GenerationMixin._prepare_special_tokens = _prepare_special_tokens_fixed
        
        return True
    except Exception as e:
        print(f"Warning: Could not fix transformers generation: {e}")
        return False

# 应用修复（在导入transformers之前）
fix_transformers_isin()
# 注意：fix_transformers_generation需要在transformers导入后调用

import argparse
import os
import time
from datetime import datetime
# 在导入transformers相关模块后应用generation修复
fix_transformers_generation()

from model_loader import load_quantized_model
from data_loader import load_data
from experiment import run_experiment
from utils import create_output_dir
from age_persona_prompts import get_all_age_groups

def main():
    parser = argparse.ArgumentParser(
        description="年龄Persona对比解码实验 - 使用Counterfactual-Persona-Simulation数据"
    )
    
    # 数据参数（确保路径在autodl-tmp中）
    parser.add_argument(
        "--data_path", 
        default="/root/autodl-tmp/Counterfactual-Persona-Simulation/data/dataset.json",
        help="数据集路径（JSON格式，应在autodl-tmp中）"
    )
    
    # 模型参数（确保路径在autodl-tmp中）
    # 注意：ModelScope下载的模型路径格式为 Qwen3-32B 或 Qwen2.5-7B-Instruct
    parser.add_argument(
        "--model_path", 
        default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct",
        help="主模型路径（应在autodl-tmp中，默认使用Qwen2.5-7B-Instruct）"
    )
    parser.add_argument(
        "--contrast_model_path", 
        default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct",
        help="对比模型路径（小模型，应在autodl-tmp中，默认使用Qwen2.5-7B-Instruct，可选，如果提供则启用对比解码）"
    )
    
    # 实验参数
    parser.add_argument(
        "--num_samples", 
        type=int, 
        default=100,
        help="测试样本数量"
    )
    parser.add_argument(
        "--alphas", 
        nargs="+", 
        type=float, 
        default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 2.0],
        help="Alpha值列表（对比解码强度，优化后包含更小的值）"
    )
    parser.add_argument(
        "--age_groups",
        nargs="+",
        default=["6-8", "9-10", "11-13", "14-16"],
        help="年龄组列表，如: 6-8 9-10 11-13 14-16"
    )
    parser.add_argument(
        "--max_new_tokens", 
        type=int, 
        default=300,
        help="最大生成token数"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=8,  # 单GPU 5090（24GB），两个7B模型（float16约28GB），使用较小的batch_size
        help="批处理大小（根据GPU显存调整，单GPU 5090建议使用4-8）"
    )
    parser.add_argument(
        "--existing_results_dir",
        default=None,
        help="已有结果目录，用于继续运行（跳过已完成的组合）"
    )
    
    args = parser.parse_args()

    # 创建输出目录
    output_root = "experiment_results"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_root, f"run_{run_id}")
    create_output_dir(output_dir)
    samples_dir = os.path.join(output_dir, "individual_samples")
    os.makedirs(samples_dir, exist_ok=True)

    # 验证年龄组
    valid_age_groups = get_all_age_groups()
    for age_group in args.age_groups:
        if age_group not in valid_age_groups and age_group != "no_persona":
            raise ValueError(f"无效的年龄组: {age_group}，可选: {valid_age_groups}")

    # 加载主模型和数据
    print(f"加载主模型（Qwen2.5-7B-Instruct，16-bit float16）: {args.model_path}")
    # 单GPU配置：使用cuda:0
    model, tokenizer = load_quantized_model(
        args.model_path,
        device_map="cuda:0",  # 单GPU 5090，明确指定使用cuda:0
        is_contrast_model=False
    )
    
    print(f"加载数据集: {args.data_path}")
    data = load_data(args.data_path)
    print(f"成功加载数据集: {len(data)}个样本")

    # 加载对比模型（如果提供）
    contrast_model = None
    contrast_tokenizer = None
    if args.contrast_model_path:
        # 优化：如果主模型和对比模型路径相同，共享模型实例以节省显存
        if args.model_path == args.contrast_model_path:
            print(f"⚠️  主模型和对比模型路径相同，共享模型实例以节省显存")
            contrast_model = model
            contrast_tokenizer = tokenizer
        else:
            print(f"加载对比模型（与主模型不同，用于对比解码）: {args.contrast_model_path}")
            # 单GPU配置：对比模型也使用cuda:0
            contrast_model, contrast_tokenizer = load_quantized_model(
                args.contrast_model_path,
                device_map="cuda:0",  # 单GPU 5090，明确指定使用cuda:0
                is_contrast_model=True
            )
            print(f"✅ 对比模型加载成功（模型路径与主模型不同，确保对比解码正常工作）")
            print(f"   - 主模型: {args.model_path}")
            print(f"   - 对比模型: {args.contrast_model_path}")
        print("✅ 对比解码将在 alpha > 0 时启用。")
    else:
        print("⚠️  未提供对比模型。对比解码将被禁用（alpha > 0 时使用普通生成）。")

    # 运行实验
    start_time = time.time()
    run_experiment(
        model=model,
        tokenizer=tokenizer,
        data=data,
        alphas=args.alphas,
        age_groups=args.age_groups,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        output_dir=output_dir,
        samples_dir=samples_dir,
        contrast_model=contrast_model,
        contrast_tokenizer=contrast_tokenizer,
        existing_results_dir=args.existing_results_dir
    )

    total_time = time.time() - start_time
    print(f"\n实验完成！总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
    print(f"结果保存至: {output_dir}")

if __name__ == "__main__":
    main()

