"""
年龄Persona实验主逻辑
"""
import os
import time
import json
import torch
import re
import pandas as pd
from tqdm import tqdm
from loguru import logger
from typing import List, Dict, Optional
from generation_method import generate_with_contrastive_decoding
from utils import format_time, get_gpu_usage, get_available_gpu_memory
from age_persona_prompts import get_age_persona_prompt, get_no_persona_prompt, get_all_age_groups, get_expected_accuracy

def extract_answer(response: str) -> str:
    """
    从响应中提取答案（改进版：增强数字提取，不依赖\boxed{}格式）
    
    Args:
        response: 模型生成的响应文本
    
    Returns:
        提取的答案字符串
    """
    cleaned_resp = response.strip()
    
    # 策略1：查找所有 \boxed{} 中的答案（包括LaTeX格式 $$ \boxed{} $$）
    boxed_patterns = [
        r"\\boxed\{([^}]+)\}",  # 标准格式 \boxed{...}
        r"\$\$\\boxed\{([^}]+)\}\$\$",  # LaTeX格式 $$ \boxed{...} $$
        r"\$\\boxed\{([^}]+)\}\$",  # LaTeX格式 $ \boxed{...} $
    ]
    
    all_boxed_matches = []
    for pattern in boxed_patterns:
        matches = list(re.finditer(pattern, cleaned_resp))
        all_boxed_matches.extend(matches)
    
    if all_boxed_matches:
        # 选择最后一个 boxed（通常是模型生成的答案，而不是prompt中的示例）
        # 同时跳过响应开头100个字符内的匹配（通常是prompt重复）
        valid_matches = [m for m in all_boxed_matches if m.start() > 100]
        if valid_matches:
            last_boxed = valid_matches[-1]
        else:
            # 如果没有找到100字符后的匹配，使用最后一个
            last_boxed = all_boxed_matches[-1]
        
        boxed_content = last_boxed.group(1).strip()
        # 跳过"answer"、"your_answer"等占位符
        if boxed_content.lower() not in ['answer', 'your_answer', 'final_answer', 'your answer']:
            # 从boxed内容中提取数字（支持整数和小数）
            num_match = re.search(r"([-+]?\d*\.\d+|\d+)", boxed_content)
            if num_match:
                return num_match.group(1).strip()
            else:
                return boxed_content.strip()
    
    # 策略2：查找 'Final Answer:' 后的数字
    fa_match = re.search(r"Final Answer[:\s]+([-+]?\d*\.\d+|\d+)", cleaned_resp, re.IGNORECASE)
    if fa_match:
        return fa_match.group(1).strip()
    
    # 策略3：查找关键词后的数字（增强版）
    # 查找"total", "answer is", "equals", "cost", "earned"等关键词后的数字
    answer_keywords = [
        r"(?:total|answer is|equals|cost|earned|spent|result is|final answer is)[:\s\$]*([-+]?\d*\.\d+|\d+)",
        r"(?:is|are)\s+([-+]?\d*\.\d+|\d+)\s+(?:dollars?|dollar|total|in total)",
        r"\$\s*([-+]?\d*\.\d+|\d+)\s*(?:total|in total|per week|per day)",
    ]
    
    for pattern in answer_keywords:
        matches = list(re.finditer(pattern, cleaned_resp, re.IGNORECASE))
        if matches:
            # 选择最后一个匹配（通常是最终答案）
            last_match = matches[-1]
            if last_match.start() > 200:  # 跳过prompt重复部分
                return last_match.group(1).strip()
    
    # 策略4：查找所有数字，选择最可能是答案的数字
    # 优先选择：
    # 1. 在响应末尾的数字（通常是最终答案）
    # 2. 在"answer"、"total"等关键词附近的数字
    # 3. 跳过响应开头200字符内的数字（可能是prompt中的示例）
    all_numbers = list(re.finditer(r"([-+]?\d*\.\d+|\d+)", cleaned_resp))
    if all_numbers:
        # 优先选择200字符后的数字
        valid_numbers = [m for m in all_numbers if m.start() > 200]
        if valid_numbers:
            # 如果响应末尾有数字，优先选择
            last_num = valid_numbers[-1]
            # 检查是否在响应末尾100字符内
            if last_num.end() > len(cleaned_resp) - 100:
                return last_num.group(1).strip()
            # 否则选择最后一个
            return valid_numbers[-1].group(1).strip()
        else:
            # 如果没有200字符后的数字，使用最后一个
            return all_numbers[-1].group(1).strip()
    
    return "None"

def extract_reference_answer(answer_text: str) -> str:
    """
    从参考答案文本中提取最终答案数字
    
    Args:
        answer_text: 完整的答案文本
    
    Returns:
        提取的答案数字字符串
    """
    ref_match = re.search(r"####\s*([-+]?\d*\.\d+|\d+)", answer_text)
    return ref_match.group(1).strip() if ref_match else "None"

def is_answer_correct(extracted: str, reference: str) -> bool:
    """
    判断答案是否正确
    
    Args:
        extracted: 提取的答案
        reference: 参考答案
    
    Returns:
        是否正确
    """
    # 确保输入都是字符串，处理可能的tensor类型
    if isinstance(extracted, torch.Tensor):
        extracted = str(extracted.item()) if extracted.numel() == 1 else str(extracted.tolist())
    if isinstance(reference, torch.Tensor):
        reference = str(reference.item()) if reference.numel() == 1 else str(reference.tolist())
    
    # 转换为字符串
    extracted_str = str(extracted).strip() if extracted is not None else ""
    reference_str = str(reference).strip() if reference is not None else ""
    
    if extracted_str == "None" or reference_str == "None" or not extracted_str or not reference_str:
        return False
    
    try:
        # 转换为字符串再转换为float，处理类型不一致问题
        extracted_float = float(extracted_str)
        ref_float = float(reference_str)
        # 对于整数答案，允许小的浮点误差；对于小数，使用更严格的比较
        if abs(ref_float - round(ref_float)) < 1e-6:
            # 参考答案是整数，允许小的浮点误差
            return abs(extracted_float - ref_float) < 1e-3
        else:
            # 参考答案是小数，使用更严格的比较
            return abs(extracted_float - ref_float) < 1e-6
    except (ValueError, TypeError, AttributeError):
        # 如果无法转换为数字，进行字符串比较
        return extracted_str == reference_str

def run_experiment(
    model,
    tokenizer,
    data: List[Dict],
    alphas: List[float],
    age_groups: List[str],
    num_samples: int,
    batch_size: int,
    max_new_tokens: int,
    output_dir: str,
    samples_dir: str,
    contrast_model=None,
    contrast_tokenizer=None,
    existing_results_dir: Optional[str] = None
) -> None:
    """
    运行年龄Persona实验
    
    Args:
        model: 主模型
        tokenizer: 主模型的tokenizer
        data: 数据集
        alphas: Alpha值列表
        age_groups: 年龄组列表，如 ["6-8", "9-10", "11-13", "14-16"]
        num_samples: 样本数量
        batch_size: 批处理大小
        max_new_tokens: 最大生成token数
        output_dir: 输出目录
        samples_dir: 样本保存目录
        contrast_model: 对比模型（可选）
        contrast_tokenizer: 对比模型的tokenizer（可选）
        existing_results_dir: 已有结果目录，用于跳过已完成的组合（可选）
    """
    logger.info(f"开始实验 | 样本数: {num_samples} | Alpha值: {alphas} | 年龄组: {age_groups}")
    logger.info(f"使用batch_size: {batch_size}（可用GPU显存: {get_available_gpu_memory():.1f}GB）")

    # 加载已有结果（如果提供了existing_results_dir）
    existing_df = None
    if existing_results_dir:
        existing_file = os.path.join(existing_results_dir, "interrupted_results.csv")
        if not os.path.exists(existing_file):
            existing_file = os.path.join(existing_results_dir, "total_results.csv")
        if os.path.exists(existing_file):
            existing_df = pd.read_csv(existing_file)
            logger.info(f"✓ 已加载已有结果: {len(existing_df)} 条记录，将跳过已完成的组合")

    # 初始化结果表
    results_df = pd.DataFrame(columns=[
        "sample_id", "alpha", "age_group", "question", "prompt", "response",
        "extracted_answer", "reference_answer", "is_correct", "elapsed_time"
    ])
    
    # 如果提供了已有结果，先加载它们
    if existing_df is not None:
        results_df = pd.concat([results_df, existing_df], ignore_index=True)
        logger.info(f"✓ 已加载 {len(existing_df)} 条已有记录")
    
    # 检查可用样本数，如果请求的样本数超过可用数据，则限制为可用数量
    available_samples = len(data)
    if num_samples > available_samples:
        logger.warning(f"⚠️  请求的样本数 ({num_samples}) 超过可用数据 ({available_samples})，将使用所有可用样本")
        num_samples = available_samples
        logger.info(f"✅ 实际使用样本数: {num_samples} (数据集总共{available_samples}个样本)")
    
    samples = data[:num_samples]
    
    # 添加无persona基线
    # 过滤掉age_groups中的"no_persona"（如果存在），因为我们已经单独添加了
    filtered_age_groups = [ag for ag in age_groups if ag != "no_persona"]
    all_conditions = [("no_persona", None)] + [(age_group, age_group) for age_group in filtered_age_groups]
    total_tasks = len(alphas) * len(all_conditions) * num_samples
    experiment_start_time = time.time()
    completed_tasks = 0
    
    # 初始化进度条，显示详细信息
    global_pbar = tqdm(total=total_tasks, desc="总进度", unit="样本")
    
    # 检查是否使用对比解码
    use_contrast = contrast_model is not None and contrast_model is not model
    
    logger.info(f"实验配置:")
    logger.info(f"  - 总任务数: {total_tasks} (Alpha={len(alphas)} × 条件={len(all_conditions)} × 样本={num_samples})")
    logger.info(f"  - 使用对比解码: {'是' if use_contrast else '否'}")
    if use_contrast:
        logger.info(f"  - 对比模型: 已加载（与主模型不同）")
    else:
        logger.info(f"  - 对比模型: {'未提供' if contrast_model is None else '与主模型相同（共享实例）'}")
    logger.info(f"  - Alpha值: {alphas}")
    logger.info(f"  - 年龄组: {age_groups} + no_persona基线")
    logger.info(f"  - 批次大小: {batch_size}")
    logger.info("")

    try:
        for alpha in alphas:
            for condition_name, age_group in all_conditions:
                # 检查是否已完成（如果提供了已有结果）
                if existing_df is not None:
                    existing_combo = existing_df[
                        (existing_df['alpha'] == alpha) & 
                        (existing_df['age_group'] == condition_name)
                    ]
                    if len(existing_combo) >= num_samples:
                        logger.info(f"{'='*60}")
                        logger.info(f"⏭  跳过 Alpha={alpha} | 条件={condition_name} (已完成 {len(existing_combo)}/{num_samples} 样本)")
                        # 更新进度条
                        global_pbar.update(num_samples)
                        continue
                    elif len(existing_combo) > 0:
                        logger.info(f"{'='*60}")
                        logger.info(f"🔄 继续 Alpha={alpha} | 条件={condition_name} (已有 {len(existing_combo)}/{num_samples} 样本，还需 {num_samples - len(existing_combo)} 个)")
                        # 调整需要运行的样本数
                        existing_sample_ids = set(existing_combo['sample_id'].tolist())
                        remaining_samples = [s for s in samples if s['sample_id'] not in existing_sample_ids]
                        actual_num_samples = min(len(remaining_samples), num_samples - len(existing_combo))
                        if actual_num_samples == 0:
                            logger.info(f"  ⏭  所有样本都已完成，跳过")
                            global_pbar.update(num_samples)
                            continue
                        samples_to_use = remaining_samples[:actual_num_samples]
                    else:
                        samples_to_use = samples
                        actual_num_samples = num_samples
                else:
                    samples_to_use = samples
                    actual_num_samples = num_samples
                
                logger.info(f"{'='*60}")
                logger.info(f"处理 Alpha={alpha} | 条件={condition_name}")
                if alpha > 0 and use_contrast:
                    logger.info(f"✓ 对比解码已启用 (alpha={alpha}, 对比模型已加载)")
                elif alpha > 0:
                    logger.warning(f"⚠ Alpha={alpha}但对比解码未启用（对比模型未加载或与主模型相同）")
                else:
                    logger.info(f"  Baseline模式 (alpha=0.0，不使用对比解码)")
                condition_start = time.time()

                # 单GPU 5090配置：两个7B模型（float16，每个约14GB）
                # 显存有限，使用保守的batch_size
                effective_batch_size = batch_size
                num_gpus = torch.cuda.device_count()
                if num_gpus == 1:
                    # 单GPU环境，保持batch_size不变，避免OOM
                    # 5090有24GB显存，两个7B模型float16约28GB，需要考虑显存优化
                    effective_batch_size = min(batch_size, num_samples)
                    logger.info(f"单GPU环境（5090），使用effective_batch_size={effective_batch_size}（batch_size={batch_size}）")
                elif num_gpus >= 2:
                    # 多GPU环境（向后兼容）
                    effective_batch_size = min(batch_size, num_samples)
                    logger.info(f"多GPU环境，使用effective_batch_size={effective_batch_size}（batch_size={batch_size}）")
                
                # 使用调整后的样本（支持继续运行）
                effective_num_samples = len(samples_to_use)
                for i in range(0, effective_num_samples, effective_batch_size):
                    # 优化：预热GPU（首次batch可能较慢）
                    if i == 0:
                        logger.info("预热GPU...")
                        torch.cuda.synchronize()
                    batch_end = min(i + effective_batch_size, effective_num_samples)
                    batch = samples_to_use[i:batch_end]
                    batch_ids = [s["sample_id"] for s in batch]
                    batch_questions = [s["question"] for s in batch]
                    batch_references = [s.get("final_answer", extract_reference_answer(s.get("answer", ""))) for s in batch]

                    # 构建prompts
                    prompts = []
                    contrast_prompts = []  # 对比模型使用的prompts（用于persona-aware对比解码）
                    for q in batch_questions:
                        if age_group is None:
                            # 无persona基线
                            prompt = get_no_persona_prompt(q)
                            contrast_prompt = prompt  # 基线情况下，对比prompt相同
                        else:
                            # 年龄persona
                            prompt = get_age_persona_prompt(age_group, q)
                            # 关键改进：对比模型使用no_persona prompt，以增强persona特征
                            contrast_prompt = get_no_persona_prompt(q)
                        prompts.append(prompt)
                        contrast_prompts.append(contrast_prompt)

                    # 获取persona能力水平（用于调整对比解码方向）
                    persona_ability = None
                    if age_group is not None:
                        try:
                            persona_ability = get_expected_accuracy(age_group)
                            logger.debug(f"Persona能力水平: {age_group} -> {persona_ability}")
                        except Exception as e:
                            logger.warning(f"无法获取persona能力水平: {e}，将使用默认对比解码")
                    
                    # 生成响应
                    batch_start = time.time()
                    # 优化：清理显存缓存，避免OOM
                    if i > 0 and i % 5 == 0:  # 每5个batch清理一次显存
                        torch.cuda.empty_cache()
                    responses, _ = generate_with_contrastive_decoding(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        alpha=alpha,
                        max_new_tokens=max_new_tokens,
                        contrast_model=contrast_model,
                        contrast_tokenizer=contrast_tokenizer,
                        contrast_prompts=contrast_prompts,  # 传递对比prompts
                        persona_ability=persona_ability,  # 传递persona能力水平
                        use_adaptive_mechanism=False,  # 禁用自适应机制（测试：验证persona_ability逻辑是否有效）
                        adaptive_config=None  # 使用默认配置
                    )
                    batch_elapsed = time.time() - batch_start

                    # 提取答案并判断正确性
                    extracted_answers = []
                    is_correct_list = []
                    for resp, ref in zip(responses, batch_references):
                        extracted = extract_answer(resp)
                        # 确保ref是字符串类型（处理可能的tensor或其他类型）
                        if isinstance(ref, torch.Tensor):
                            ref = str(ref.item()) if ref.numel() == 1 else str(ref.tolist())
                        ref = str(ref) if ref is not None else "None"
                        extracted_answers.append(extracted)
                        is_correct = is_answer_correct(extracted, ref)
                        # 确保is_correct是Python bool类型，不是tensor
                        if isinstance(is_correct, torch.Tensor):
                            is_correct = bool(is_correct.item()) if is_correct.numel() == 1 else bool(is_correct.tolist()[0])
                        is_correct = bool(is_correct)  # 确保是Python bool
                        is_correct_list.append(is_correct)

                    # 保存单样本结果
                    for sid, q, prompt, resp, extracted, ref, correct in zip(
                        batch_ids, batch_questions, prompts, responses, 
                        extracted_answers, batch_references, is_correct_list
                    ):
                        sample_filename = f"sample_{sid}_alpha{alpha}_{condition_name}.json"
                        sample_path = os.path.join(samples_dir, sample_filename)
                        # 确保响应是有效的UTF-8字符串，移除控制字符
                        cleaned_resp = "".join(c for c in resp if c.isprintable() or c in "\n\t")
                        try:
                            with open(sample_path, "w", encoding="utf-8") as f:
                                json.dump({
                                    "sample_id": sid,
                                    "alpha": alpha,
                                    "age_group": condition_name,
                                    "prompt": prompt,
                                    "question": q,
                                    "response": cleaned_resp,
                                    "extracted_answer": extracted,
                                    "reference_answer": ref,
                                    "is_correct": correct,
                                    "timestamp": time.time()
                                }, f, ensure_ascii=False, indent=2)
                        except (UnicodeEncodeError, TypeError) as e:
                            logger.warning(f"保存样本 {sample_filename} 时出现编码错误: {e}")
                            # 使用ASCII编码作为后备
                            with open(sample_path, "w", encoding="utf-8", errors="replace") as f:
                                json.dump({
                                    "sample_id": sid,
                                    "alpha": alpha,
                                    "age_group": condition_name,
                                    "prompt": prompt,
                                    "question": q,
                                    "response": cleaned_resp.encode("utf-8", errors="replace").decode("utf-8"),
                                    "extracted_answer": extracted,
                                    "reference_answer": ref,
                                    "is_correct": correct,
                                    "timestamp": time.time()
                                }, f, ensure_ascii=False, indent=2)

                    # 更新结果表
                    batch_results = [{
                        "sample_id": sid,
                        "alpha": alpha,
                        "age_group": condition_name,
                        "question": q,
                        "prompt": prompt,
                        "response": resp,
                        "extracted_answer": extracted,
                        "reference_answer": ref,
                        "is_correct": correct,
                        "elapsed_time": batch_elapsed / len(batch)
                    } for sid, q, prompt, resp, extracted, ref, correct in zip(
                        batch_ids, batch_questions, prompts, responses, 
                        extracted_answers, batch_references, is_correct_list
                    )]
                    results_df = pd.concat([results_df, pd.DataFrame(batch_results)], ignore_index=True)
                    completed_tasks += len(batch)
                    global_pbar.update(len(batch))
                    
                    # 实时监控：显示进度、GPU使用和预计时间
                    elapsed_time = time.time() - experiment_start_time
                    avg_time_per_task = elapsed_time / completed_tasks if completed_tasks > 0 else 0
                    remaining_tasks = total_tasks - completed_tasks
                    estimated_remaining = avg_time_per_task * remaining_tasks
                    progress_pct = (completed_tasks / total_tasks) * 100
                    
                    # 计算当前条件的完成率
                    condition_progress = (i + len(batch)) / num_samples * 100
                    condition_elapsed = time.time() - condition_start
                    
                    # 更新进度条描述
                    gpu_info = get_gpu_usage()
                    global_pbar.set_description(
                        f"总进度 [{progress_pct:.1f}%] | "
                        f"Alpha={alpha} {condition_name} [{condition_progress:.0f}%] | "
                        f"预计剩余: {format_time(estimated_remaining)} | {gpu_info}"
                    )
                    
                    # 每完成一个batch就输出详细信息
                    logger.info(
                        f"  Batch {i//effective_batch_size + 1}/{(num_samples-1)//effective_batch_size + 1} "
                        f"完成 | 条件进度: {condition_progress:.1f}% | "
                        f"总进度: {progress_pct:.1f}% ({completed_tasks}/{total_tasks}) | "
                        f"预计剩余: {format_time(estimated_remaining)} | "
                        f"GPU: {gpu_info}"
                    )

                condition_elapsed = time.time() - condition_start
                # 计算当前条件下的准确率
                condition_results = results_df[
                    (results_df["alpha"] == alpha) & (results_df["age_group"] == condition_name)
                ]
                accuracy = condition_results["is_correct"].mean() * 100 if not condition_results.empty else 0
                
                logger.info(f"✓ Alpha={alpha} | 条件={condition_name} 完成 | "
                           f"耗时: {format_time(condition_elapsed)} | "
                           f"准确率: {accuracy:.1f}% | "
                           f"GPU使用: {get_gpu_usage()}")

        # 保存总结果
        results_df.to_csv(os.path.join(output_dir, "total_results.csv"), index=False, encoding="utf-8-sig")
        logger.info(f"总结果保存至: {os.path.join(output_dir, 'total_results.csv')}")
        
        # 实验总结
        total_elapsed = time.time() - experiment_start_time
        logger.info(f"{'='*60}")
        logger.info(f"实验完成！")
        logger.info(f"  - 总耗时: {format_time(total_elapsed)} ({total_elapsed/60:.2f}分钟)")
        logger.info(f"  - 完成任务: {completed_tasks}/{total_tasks}")
        logger.info(f"  - 平均每样本耗时: {total_elapsed/total_tasks:.2f}秒")
        
        # 按条件汇总准确率
        logger.info(f"\n准确率汇总:")
        for alpha in alphas:
            for condition_name, _ in all_conditions:
                condition_results = results_df[
                    (results_df["alpha"] == alpha) & (results_df["age_group"] == condition_name)
                ]
                if not condition_results.empty:
                    accuracy = condition_results["is_correct"].mean() * 100
                    count = len(condition_results)
                    logger.info(f"  Alpha={alpha:4.1f} | {condition_name:10s} | 准确率: {accuracy:5.1f}% | 样本数: {count}")
        logger.info(f"{'='*60}")

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        logger.error(f"实验中断: {str(e)}")
        logger.error(f"错误详情:\n{error_details}")
        if not results_df.empty:
            try:
                results_df.to_csv(
                    os.path.join(output_dir, "interrupted_results.csv"),
                    index=False,
                    encoding="utf-8-sig",
                    escapechar='\\',
                    quoting=1,  # QUOTE_ALL
                    quotechar='"'
                )
                logger.info(f"中断结果已保存至: {os.path.join(output_dir, 'interrupted_results.csv')}")
            except Exception as csv_error:
                # 如果转义字符方法失败，尝试使用默认方法
                logger.warning(f"使用转义字符保存失败: {csv_error}，尝试默认方法...")
                results_df.to_csv(
                    os.path.join(output_dir, "interrupted_results.csv"),
                    index=False,
                    encoding="utf-8-sig",
                    doublequote=True
                )
    finally:
        global_pbar.close()
        torch.cuda.empty_cache()

