"""
生成方法：支持对比解码
"""
import time
import re
import torch
from loguru import logger
from typing import List, Tuple, Optional
from generation_utils import ContrastiveLogitsProcessor

def clean_response(response: str, prompt: str) -> str:
    """
    清理响应，移除重复的prompt片段和乱码
    
    Args:
        response: 原始响应
        prompt: 原始prompt
    
    Returns:
        清理后的响应
    """
    cleaned = response.strip()
    
    # 移除响应开头可能重复的prompt片段
    # 检查是否以prompt的结尾部分开始（常见问题）
    prompt_endings = [
        "at the end. For example",
        "For example, if the answer is 42",
        "please write \\boxed{42}",
        "} at the end",
        "format \\boxed{answer}",
    ]
    
    for ending in prompt_endings:
        if cleaned.startswith(ending) or cleaned.startswith("} " + ending):
            # 找到第一个句号或换行后的内容
            idx = cleaned.find(". ")
            if idx > 0:
                cleaned = cleaned[idx + 2:].strip()
            else:
                idx = cleaned.find("\n")
                if idx > 0:
                    cleaned = cleaned[idx + 1:].strip()
            break
    
    # 移除开头的孤立字符（如 "} "）
    if cleaned.startswith("} "):
        cleaned = cleaned[2:].strip()
    if cleaned.startswith("}") and len(cleaned) > 1 and cleaned[1] != "}":
        cleaned = cleaned[1:].strip()
    
    # 移除重复的问题文本（如果响应开头重复了问题）
    # 简单检查：如果响应开头50个字符与prompt中的问题高度相似，则移除
    if len(prompt) > 50 and len(cleaned) > 50:
        question_start = prompt.find("Question:") + len("Question:")
        if question_start > len("Question:"):
            question_text = prompt[question_start:question_start + 100].strip()
            if cleaned[:100].strip().startswith(question_text[:50]):
                # 找到问题文本后的内容
                idx = cleaned.find("\n")
                if idx > 20:
                    cleaned = cleaned[idx + 1:].strip()
    
    return cleaned.strip()

def generate_with_contrastive_decoding(
    model,
    tokenizer,
    prompts: List[str],
    alpha: float = 0.0,
    max_new_tokens: int = 300,
    contrast_model: Optional = None,
    contrast_tokenizer: Optional = None,
    contrast_prompts: Optional[List[str]] = None,
    persona_ability: Optional[float] = None,
    use_adaptive_mechanism: bool = True,
    adaptive_config: Optional[dict] = None
) -> Tuple[List[str], List[float]]:
    """
    使用对比解码进行批量生成
    
    Args:
        model: 主模型
        tokenizer: 主模型的tokenizer
        prompts: 提示词列表
        alpha: 对比强度参数
        max_new_tokens: 最大生成token数
        contrast_model: 对比模型（可选）
        contrast_tokenizer: 对比模型的tokenizer（可选）
        contrast_prompts: 对比模型使用的prompts（可选，通常为no_persona prompts）
        persona_ability: Persona的预期准确率（可选，用于调整对比解码方向）
            - 高能力（>0.35）：增强准确率，提高相对于基线的表现
            - 低能力（<0.25）：降低准确率，降低相对于基线的表现
    
    Returns:
        (生成的响应列表, 延迟列表)
    """
    start_time = time.time()
    batch_size = len(prompts)
    generated_responses = []
    latencies = []

    # 编码提示词
    # 获取模型实际所在的设备
    if hasattr(model, 'hf_device_map') and model.hf_device_map:
        first_device = list(model.hf_device_map.values())[0]
        if isinstance(first_device, (list, tuple)):
            first_device = first_device[0]
        device = torch.device(first_device)
    else:
        device = next(model.parameters()).device
    
    # RTX 5090兼容性：检查模型是否强制使用CPU
    force_cpu = getattr(model, '_force_cpu', False)
    target_device = getattr(model, '_target_device', None)
    
    # 如果模型在CPU上，确保使用CPU
    if device.type == 'cpu' or force_cpu or target_device == "cpu":
        device = torch.device("cpu")
        logger.info("🔄 使用CPU模式生成（模型在CPU上）")
    else:
        logger.debug(f"使用GPU模式生成（设备: {device})")
    
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )
    # 将输入移到正确的设备（CPU模式）
    inputs = {k: v.to(device) for k, v in inputs.items()}
    logger.debug(f"输入已移到设备: {device}")

    # 关键优化：根据persona能力动态调整temperature（即使alpha=0时也应用）
    # 低能力（低准确率）-> 高temperature（增加随机性，更容易出错）
    # 高能力（高准确率）-> 低temperature（提高确定性，更准确）
    dynamic_temperature = 0.5  # 默认值
    if persona_ability is not None:
        # 将expected_accuracy映射到temperature范围 [0.2, 1.0]
        # 低能力(0.2) -> 高temperature(1.0)，高能力(0.75) -> 低temperature(0.2)
        # 调整：让最高能力组(0.75)的temperature更低，确保比次高能力组(0.60)更准确
        base_temp = 0.2  # 高能力时的最低temperature（降低以提高确定性）
        max_temp = 1.0  # 低能力时的最高temperature
        min_acc = 0.2  # 最低准确率
        max_acc = 0.75  # 最高准确率
        # 反向映射：accuracy越低，temperature越高
        # 使用非线性映射，让高能力组的temperature差异更明显
        if persona_ability >= 0.70:  # 19-21 (0.75)
            # 最高能力组：使用较低temperature，但不要太低（避免过度确定）
            dynamic_temperature = 0.25  # 调整：从0.2提高到0.25
        elif persona_ability >= 0.55:  # 15-18 (0.60)
            # 次高能力组：使用稍高的temperature
            dynamic_temperature = 0.40  # 调整：从0.35提高到0.40，确保19-21更准确
        else:
            # 其他组：使用线性插值
            dynamic_temperature = base_temp + (max_acc - persona_ability) / (max_acc - min_acc) * (max_temp - base_temp)
        # 限制在合理范围内
        dynamic_temperature = max(0.2, min(1.0, dynamic_temperature))
        logger.info(f"Persona能力: {persona_ability:.2f} -> 动态temperature: {dynamic_temperature:.2f}")
    
    # 生成配置（优化：使用更快的参数，同时保持质量）
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False if alpha == 0.0 and persona_ability is None else True,  # 根据情况选择贪婪或采样
        "temperature": dynamic_temperature,  # 使用动态temperature
        "top_p": 0.95 if alpha > 0 else 1.0,  # Alpha>0时使用nucleus sampling
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "output_scores": False,
        "return_dict_in_generate": False,
        "attention_mask": inputs["attention_mask"],
        "repetition_penalty": 1.1,  # 减少重复
        # 优化：使用KV cache优化，提升速度
        "use_cache": True,
        # 优化：禁用不必要的输出，减少开销
        "output_attentions": False,
        "output_hidden_states": False
    }

    # 普通生成（alpha=0.0 或没有对比模型）
    if alpha == 0.0 or contrast_model is None:
        # RTX 5090兼容性修复：修复transformers内部的CUDA操作，但保持模型在GPU上
        # 在generation前修复generation_config中的tensor（将有问题的操作移到CPU）
        if 'generation_config' in gen_kwargs and gen_kwargs['generation_config'] is not None:
            gen_config = gen_kwargs['generation_config']
            # 修复_pad_token_tensor：如果它在CUDA上，移到CPU（仅用于比较操作）
            # 这样可以避免torch.sum(比较)失败，但模型和主要计算仍在GPU上
            if hasattr(gen_config, '_pad_token_tensor') and gen_config._pad_token_tensor is not None:
                if isinstance(gen_config._pad_token_tensor, torch.Tensor) and gen_config._pad_token_tensor.is_cuda:
                    # 移到CPU（仅用于比较操作，模型仍在GPU上）
                    gen_config._pad_token_tensor = gen_config._pad_token_tensor.cpu()
        
        # 使用GPU模式生成（模型和主要计算在GPU上）
        with torch.no_grad(), torch.amp.autocast('cuda'):
            with torch.inference_mode():
                outputs = model.generate(inputs["input_ids"], **gen_kwargs)
        
        # 优化：生成后立即清理显存
        torch.cuda.empty_cache()

        # 解码生成部分
        for i in range(batch_size):
            input_token_len = int(inputs['attention_mask'][i].sum().item())
            gen_ids = outputs[i, input_token_len:]
            generated = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            
            # 清理响应：移除可能重复的prompt片段
            generated = clean_response(generated, prompts[i])
            
            generated_responses.append(generated)
            latencies.append((time.time() - start_time) / batch_size)

    # 对比解码（alpha>0 且有对比模型）
    else:
        logger.info(f"使用改进的对比解码，alpha={alpha}")
        logger.info(f"  - Contrast model: {type(contrast_model).__name__}")
        logger.info(f"  - Contrast prompts provided: {contrast_prompts is not None}")
        logger.info(f"  - Persona ability: {persona_ability}")
        logger.info(f"  - 采样参数: temperature=0.5, top_p=0.9, top_k=40")
        
        # 关键改进：为对比模型准备no_persona prompts（如果提供了contrast_prompts）
        contrast_input_ids = None
        if contrast_prompts is not None and contrast_tokenizer is not None:
            contrast_inputs = contrast_tokenizer(
                contrast_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            # 确保在对比模型的设备上
            if hasattr(contrast_model, 'device'):
                contrast_device = contrast_model.device
            else:
                contrast_device = next(contrast_model.parameters()).device
            contrast_input_ids = contrast_inputs["input_ids"].to(contrast_device)
            logger.info("使用persona-aware对比解码：对比模型使用no_persona prompt")
        
        # 创建改进的对比解码处理器（专门用于persona模拟）
        # 配置优化后的自适应机制（根据实验结果优化）
        if adaptive_config is None:
            adaptive_config = {
                "uncertainty_threshold": 0.3,      # 降低阈值，更敏感地检测不确定性
                "kl_threshold": 1.0,               # 保持KL散度阈值
                "adaptation_rate": 0.05,          # 降低调整速率，更温和的调整（从0.1降到0.05）
                "use_uncertainty_aware": True,     # 启用不确定性感知
                "use_lookback": True,              # 启用Look-back机制
                "use_sda_alignment": True,         # 启用SDA对齐
                "history_window": 5                # 历史窗口大小
            }
        
        contrast_processor = ContrastiveLogitsProcessor(
            main_model=model,
            contrast_model=contrast_model,
            alpha=alpha,
            main_tokenizer=tokenizer,
            contrast_tokenizer=contrast_tokenizer,
            temperature=0.8,  # 使用适中温度
            use_adaptive_alpha=True,  # 启用自适应alpha（向后兼容）
            contrast_input_ids=contrast_input_ids,  # 传递对比模型的输入
            persona_ability=persona_ability,  # 传递persona能力水平（用于调整对比解码方向）
            use_adaptive_mechanism=use_adaptive_mechanism,  # 启用新的自适应机制
            adaptive_config=adaptive_config if use_adaptive_mechanism else None  # 传递自适应配置
        )
        
        # 对于对比解码，使用动态调整的采样策略（temperature已在前面计算）
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = dynamic_temperature  # 使用前面计算的动态temperature
        gen_kwargs["top_p"] = 0.9
        gen_kwargs["top_k"] = 40  # 限制候选token数量（从50降到40）
        gen_kwargs["repetition_penalty"] = 1.2  # 增加重复惩罚（从1.15增加到1.2）
        
        # 添加 logits_processor 到生成配置
        gen_kwargs["logits_processor"] = [contrast_processor]
        
        # RTX 5090兼容性修复：捕获CUDA错误并回退到CPU
        try:
            # 优化：使用混合精度和推理模式，进一步提升速度
            with torch.no_grad(), torch.amp.autocast('cuda'):
                # 优化：使用torch.inference_mode()进一步提升速度
                with torch.inference_mode():
                    outputs = model.generate(inputs["input_ids"], **gen_kwargs)
        except RuntimeError as e:
            if "no kernel image" in str(e) or "CUDA error" in str(e):
                logger.warning("CUDA操作失败，尝试将输入移到CPU执行...")
                # 将输入移到CPU
                inputs_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                # 将模型也移到CPU（临时）
                model_cpu = model.cpu()
                try:
                    with torch.no_grad():
                        outputs = model_cpu.generate(inputs_cpu["input_ids"], **gen_kwargs)
                    # 将输出移回GPU
                    if outputs.is_cuda:
                        outputs = outputs.to(device)
                    # 将模型移回GPU
                    model = model_cpu.to(device)
                except Exception as e2:
                    logger.error(f"CPU回退也失败: {e2}")
                    # 将模型移回GPU
                    model = model_cpu.to(device)
                    raise e
            else:
                raise
        
        # 优化：生成后立即清理显存
        torch.cuda.empty_cache()

        for i in range(batch_size):
            input_token_len = int(inputs['attention_mask'][i].sum().item())
            gen_ids = outputs[i, input_token_len:]
            generated = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            
            # 清理响应：移除可能重复的prompt片段
            generated = clean_response(generated, prompts[i])
            
            generated_responses.append(generated)
            latencies.append((time.time() - start_time) / batch_size)

    return generated_responses, latencies

