"""
对比解码工具：改进的ContrastiveLogitsProcessor，专门用于Persona模拟任务
"""
import torch
import torch.nn.functional as F
from transformers import LogitsProcessor
from loguru import logger
from typing import Optional
from adaptive_mechanism import AdaptiveImitationMechanism

# 导入torch._dynamo用于禁用编译（修复CUDA graph问题）
try:
    import torch._dynamo
    HAS_DYNAMO = True
except ImportError:
    HAS_DYNAMO = False

class PersonaAwareContrastiveLogitsProcessor(LogitsProcessor):
    """
    改进的对比解码处理器，专门用于Persona模拟任务
    
    核心思想：
    - 主模型：生成符合persona的响应（如6-8岁学生）
    - 对比模型：生成基线响应（no_persona）
    - 通过对比解码，根据persona能力水平调整效果
    
    关键改进：
    1. 对比模型使用no_persona prompt（而非相同persona prompt）
    2. 能力感知的融合公式：
       - 高能力persona（如14-16岁）：增强主模型相对于对比模型的差异，提高准确率
       - 低能力persona（如6-8岁）：抑制主模型相对于对比模型的差异，降低准确率
    3. 自适应alpha，根据logits差异动态调整
    4. 温度缩放和logits归一化，提高数值稳定性
    
    目标：
    随着alpha值的增加，通过对比解码使得：
    - 能力高的persona准确率更高（相对于基线）
    - 能力低的persona准确率更低（相对于基线）
    """
    
    def __init__(
        self, 
        main_model, 
        contrast_model, 
        alpha: float, 
        main_tokenizer=None, 
        contrast_tokenizer=None,
        temperature: float = 1.0,
        use_adaptive_alpha: bool = True,
        contrast_input_ids: Optional[torch.LongTensor] = None,
        persona_ability: Optional[float] = None,
        use_adaptive_mechanism: bool = True,
        adaptive_config: Optional[dict] = None
    ):
        self.main_model = main_model
        self.contrast_model = contrast_model
        self.alpha = alpha
        self.temperature = temperature
        self.use_adaptive_alpha = use_adaptive_alpha
        self.main_tokenizer = main_tokenizer
        self.contrast_tokenizer = contrast_tokenizer
        self.contrast_input_ids = contrast_input_ids  # 对比模型使用的输入（no_persona prompt）
        self.generated_tokens = []  # 存储已生成的tokens，用于同步对比模型
        self.main_prompt_len = None  # 主模型prompt长度，在第一次调用时设置
        self.persona_ability = persona_ability  # Persona的预期准确率（用于调整对比解码方向）
        self.use_adaptive_mechanism = use_adaptive_mechanism
        self.current_step = 0  # 当前生成步骤
        self.is_first_call = True  # 标记是否是第一次调用
        
        # 初始化自适应机制
        if self.use_adaptive_mechanism:
            adaptive_config = adaptive_config or {}
            self.adaptive_mechanism = AdaptiveImitationMechanism(
                initial_alpha=alpha,
                persona_ability=persona_ability,
                **adaptive_config
            )
            logger.info(f"✅ 自适应机制已启用: {adaptive_config}")
        else:
            self.adaptive_mechanism = None
        
        # 预先计算词汇表映射（如果tokenizer可用）
        self.vocab_mapping = None
        if main_tokenizer is not None and contrast_tokenizer is not None:
            self._build_vocab_mapping()
    
    def _build_vocab_mapping(self):
        """构建从对比模型词汇表到主模型词汇表的映射"""
        try:
            main_vocab = self.main_tokenizer.get_vocab()
            contrast_vocab = self.contrast_tokenizer.get_vocab()
            
            # 创建映射：对比模型的token_id -> 主模型的token_id
            self.vocab_mapping = torch.zeros(
                len(contrast_vocab), 
                dtype=torch.long
            ).fill_(-1)
            
            for token, contrast_id in contrast_vocab.items():
                if token in main_vocab:
                    main_id = main_vocab[token]
                    self.vocab_mapping[contrast_id] = main_id
            
            logger.info(f"词汇表映射构建完成: 对比模型 {len(contrast_vocab)} tokens, "
                       f"主模型 {len(main_vocab)} tokens, "
                       f"共同tokens: {(self.vocab_mapping >= 0).sum().item()}")
        except Exception as e:
            logger.warning(f"无法构建词汇表映射: {e}，将使用简化策略")
            self.vocab_mapping = None

    def _map_contrast_logits(self, contrast_logits, main_vocab_size, device):
        """将对比模型的logits映射到主模型的词汇表空间"""
        contrast_vocab_size = contrast_logits.shape[-1]
        
        if contrast_vocab_size == main_vocab_size:
            # 词汇表大小相同，直接使用
            return contrast_logits
        elif self.vocab_mapping is not None:
            # 使用预先构建的映射
            if self.vocab_mapping.device != device:
                vocab_mapping = self.vocab_mapping.to(device)
            else:
                vocab_mapping = self.vocab_mapping
            
            # 将对比模型的logits映射到主模型词汇表
            mapped_logits = torch.zeros(
                (contrast_logits.shape[0], main_vocab_size),
                dtype=contrast_logits.dtype,
                device=device
            )
            
            # 对于每个对比模型的token，如果映射存在，则复制logit值
            valid_mask = vocab_mapping >= 0
            valid_contrast_ids = torch.where(valid_mask)[0]
            valid_main_ids = vocab_mapping[valid_contrast_ids]
            
            mapped_logits[:, valid_main_ids] = contrast_logits[:, valid_contrast_ids]
            return mapped_logits
        else:
            # 简化策略：只使用前min(vocab_size)个tokens
            min_vocab_size = min(main_vocab_size, contrast_vocab_size)
            mapped_logits = contrast_logits[:, :min_vocab_size]
            
            # 如果主模型词汇表更大，用0填充
            if main_vocab_size > min_vocab_size:
                padding = torch.zeros(
                    (contrast_logits.shape[0], main_vocab_size - min_vocab_size),
                    dtype=contrast_logits.dtype,
                    device=device
                )
                mapped_logits = torch.cat([mapped_logits, padding], dim=-1)
            # 如果对比模型词汇表更大，截断
            elif main_vocab_size < min_vocab_size:
                mapped_logits = mapped_logits[:, :main_vocab_size]
            
            return mapped_logits

    def __call__(self, input_ids: torch.LongTensor, logits: torch.FloatTensor) -> torch.FloatTensor:
        """
        改进的对比解码 logits 处理
        
        改进的公式：
        1. 归一化logits（使用温度缩放）
        2. 计算对比差异：diff = main_logits - contrast_logits
        3. 使用自适应alpha：根据logits的差异动态调整
        4. 融合：combined = main_logits - alpha * diff
        
        这样可以：
        - 增强主模型相对于对比模型的差异（persona特征）
        - 抑制主模型和对比模型都高概率的token（通用特征）
        """
        # 优化：使用inference_mode进一步提升速度，并添加显存管理
        try:
            with torch.inference_mode():
                # 确保 input_ids 在对比模型的设备上
                if hasattr(self.contrast_model, 'device'):
                    contrast_device = self.contrast_model.device
                else:
                    contrast_device = next(self.contrast_model.parameters()).device
            
            # 关键改进：如果提供了contrast_input_ids（no_persona prompt的初始输入）
            # 需要将主模型已生成的tokens追加到contrast_input_ids
            if self.contrast_input_ids is not None:
                contrast_prompt_len = self.contrast_input_ids.shape[1]
                
                # 将contrast_input_ids移到正确的设备
                if self.contrast_input_ids.device != contrast_device:
                    contrast_base = self.contrast_input_ids.to(contrast_device)
                else:
                    contrast_base = self.contrast_input_ids
                
                # 计算主模型已生成的tokens数量
                # 第一次调用时，记录主模型prompt长度并重置自适应机制
                if self.main_prompt_len is None:
                    self.main_prompt_len = input_ids.shape[1]
                    # 重置自适应机制（每次新生成开始时）
                    if self.use_adaptive_mechanism and self.adaptive_mechanism is not None:
                        self.adaptive_mechanism.reset()
                        self.current_step = 0
                        self.is_first_call = True
                
                # 计算已生成的tokens数量
                num_generated = input_ids.shape[1] - self.main_prompt_len
                
                # 如果主模型已经生成了新tokens
                if num_generated > 0:
                    # 获取新生成的tokens（从main_prompt_len位置开始）
                    new_tokens = input_ids[:, self.main_prompt_len:]
                    # 追加到对比模型的输入
                    input_ids_contrast = torch.cat([contrast_base, new_tokens.to(contrast_device)], dim=1)
                else:
                    # 还没有生成新tokens，使用原始contrast_input_ids
                    input_ids_contrast = contrast_base
            else:
                # 向后兼容：使用主模型的input_ids
                if input_ids.device != contrast_device:
                    input_ids_contrast = input_ids.to(contrast_device)
                else:
                    input_ids_contrast = input_ids
            
            # 计算对比模型的 logits（使用no_persona prompt + 已生成的tokens）
            try:
                # 确保输入长度不超过模型最大长度
                max_length = getattr(self.contrast_model.config, 'max_position_embeddings', 2048)
                if input_ids_contrast.shape[1] > max_length:
                    # 截断到最大长度，保留最后的部分
                    input_ids_contrast = input_ids_contrast[:, -max_length:]
                
                # 显存优化：使用torch.cuda.empty_cache()和更激进的显存管理
                # 对于大batch，可能需要分批处理
                batch_size = input_ids_contrast.shape[0]
                
                # 如果batch太大，分批处理（显存优化）
                if batch_size > 8:  # 对于对比模型，使用更小的batch
                    # 分批处理以减少显存压力
                    contrast_logits_list = []
                    for i in range(0, batch_size, 8):
                        end_idx = min(i + 8, batch_size)
                        batch_input = input_ids_contrast[i:end_idx]
                        
                        # 修复：禁用CUDA graph和torch.compile以避免AssertionError
                        if HAS_DYNAMO:
                            with torch.amp.autocast('cuda'), torch.inference_mode(), torch._dynamo.config.patch(disable=True):
                                # 创建attention_mask
                                attention_mask = torch.ones_like(batch_input, dtype=torch.long)
                                # 如果模型被torch.compile包装，使用原始模型
                                if hasattr(self.contrast_model, '_orig_mod'):
                                    batch_outputs = self.contrast_model._orig_mod(batch_input, attention_mask=attention_mask)
                                else:
                                    batch_outputs = self.contrast_model(batch_input, attention_mask=attention_mask)
                                batch_logits = batch_outputs.logits[:, -1, :]  # 只取最后一个token
                                contrast_logits_list.append(batch_logits.cpu())  # 移到CPU释放显存
                                torch.cuda.synchronize()  # 同步CUDA操作
                        else:
                            with torch.amp.autocast('cuda'), torch.inference_mode():
                                attention_mask = torch.ones_like(batch_input, dtype=torch.long)
                                if hasattr(self.contrast_model, '_orig_mod'):
                                    batch_outputs = self.contrast_model._orig_mod(batch_input, attention_mask=attention_mask)
                                else:
                                    batch_outputs = self.contrast_model(batch_input, attention_mask=attention_mask)
                                batch_logits = batch_outputs.logits[:, -1, :]  # 只取最后一个token
                                contrast_logits_list.append(batch_logits.cpu())  # 移到CPU释放显存
                                torch.cuda.synchronize()  # 同步CUDA操作
                        
                        # 立即清理显存（确保batch_logits已定义）
                        if 'batch_outputs' in locals():
                            del batch_outputs
                        if 'batch_logits' in locals():
                            del batch_logits
                        torch.cuda.empty_cache()
                    
                    # 合并结果
                    contrast_logits_last = torch.cat(contrast_logits_list, dim=0).to(contrast_device)
                    del contrast_logits_list
                else:
                    # 小batch，直接处理
                    # 修复：禁用CUDA graph和torch.compile以避免AssertionError
                    # 使用torch.inference_mode()和torch._dynamo来完全禁用编译
                    if HAS_DYNAMO:
                        with torch.amp.autocast('cuda'), torch.inference_mode(), torch._dynamo.config.patch(disable=True):
                            # 创建attention_mask
                            attention_mask = torch.ones_like(input_ids_contrast, dtype=torch.long)
                            # 如果模型被torch.compile包装，使用原始模型
                            if hasattr(self.contrast_model, '_orig_mod'):
                                original_model = self.contrast_model._orig_mod
                                contrast_outputs = original_model(input_ids_contrast, attention_mask=attention_mask)
                            else:
                                contrast_outputs = self.contrast_model(input_ids_contrast, attention_mask=attention_mask)
                            contrast_logits = contrast_outputs.logits
                            contrast_logits_last = contrast_logits[:, -1, :]  # (batch, vocab_contrast)
                            # 立即删除不需要的中间变量
                            del contrast_outputs, contrast_logits
                            torch.cuda.synchronize()  # 同步CUDA操作
                    else:
                        with torch.amp.autocast('cuda'), torch.inference_mode():
                            attention_mask = torch.ones_like(input_ids_contrast, dtype=torch.long)
                            if hasattr(self.contrast_model, '_orig_mod'):
                                original_model = self.contrast_model._orig_mod
                                contrast_outputs = original_model(input_ids_contrast, attention_mask=attention_mask)
                            else:
                                contrast_outputs = self.contrast_model(input_ids_contrast, attention_mask=attention_mask)
                            contrast_logits = contrast_outputs.logits
                            contrast_logits_last = contrast_logits[:, -1, :]
                            del contrast_outputs, contrast_logits
                            torch.cuda.synchronize()
                
                # 立即清理显存
                torch.cuda.empty_cache()
                
            except torch.cuda.OutOfMemoryError as e:
                logger.warning(f"对比模型显存不足: {str(e)}，使用主模型logits")
                torch.cuda.empty_cache()
                return logits
            except Exception as e:
                import traceback
                error_msg = str(e) if str(e) else type(e).__name__
                # 只在第一次失败时记录详细错误，避免日志过多
                if not hasattr(self, '_contrast_error_logged'):
                    logger.error(f"对比模型生成失败: {error_msg}，使用主模型logits")
                    logger.error(f"对比模型错误详情:\n{traceback.format_exc()}")
                    logger.error(f"input_ids_contrast shape: {input_ids_contrast.shape if 'input_ids_contrast' in locals() else 'N/A'}")
                    logger.error(f"batch_size: {batch_size if 'batch_size' in locals() else 'N/A'}")
                    self._contrast_error_logged = True
                else:
                    logger.debug(f"对比模型生成失败: {error_msg}（已记录详细错误）")
                torch.cuda.empty_cache()
                return logits
            
            # 将对比模型的 logits 映射到主模型的词汇表空间
            main_vocab_size = logits.shape[-1]
            mapped_contrast_logits = self._map_contrast_logits(
                contrast_logits_last, main_vocab_size, contrast_device
            )
            
            # 将映射后的logits移回主模型的设备
            if logits.device != contrast_device:
                mapped_contrast_logits = mapped_contrast_logits.to(logits.device)
            
            # 归一化logits（使用温度缩放，提高数值稳定性）
            main_logits_norm = logits / self.temperature
            contrast_logits_norm = mapped_contrast_logits / self.temperature
            
            # 应用自适应机制（如果启用）
            if self.use_adaptive_mechanism and self.adaptive_mechanism is not None:
                # 使用自适应机制调整logits和alpha
                # 注意：自适应机制内部会处理SDA对齐和Look-back检查
                adjusted_logits, adaptive_alpha = self.adaptive_mechanism.adaptive_logits_adjustment(
                    main_logits_norm * self.temperature,  # 恢复原始scale
                    contrast_logits_norm * self.temperature,  # 恢复原始scale
                    self.current_step
                )
                # 重新归一化
                adjusted_logits = adjusted_logits / self.temperature
                # 使用调整后的logits
                main_logits_norm = adjusted_logits
                effective_alpha = adaptive_alpha
                # 重新计算logits差异（基于调整后的logits）
                logits_diff = main_logits_norm - contrast_logits_norm
                self.current_step += 1
            else:
                # 计算logits差异（主模型相对于对比模型的增强）
                logits_diff = main_logits_norm - contrast_logits_norm
                
                # 原有的自适应alpha逻辑（向后兼容）
                if self.use_adaptive_alpha:
                    # 计算差异的统计量
                    diff_std = logits_diff.std(dim=-1, keepdim=True)
                    diff_mean = logits_diff.mean(dim=-1, keepdim=True)
                    
                    # 如果差异很小，降低alpha（避免过度干扰）
                    # 如果差异很大，保持alpha（增强persona特征）
                    adaptive_factor = torch.clamp(diff_std / (diff_std.abs() + 1.0), 0.5, 1.5)
                    effective_alpha = self.alpha * adaptive_factor
                else:
                    effective_alpha = self.alpha
            
            # 重新设计contrastive decoding公式 - 最终修复版本
            # 目标：
            # 1. 高能力组（15-18, 19-21）：提高准确率，增强main的准确性
            # 2. 低能力组（6-9, 10-14）：降低准确率，增强contrast的影响（降低main）
            # 3. Baseline（no_persona）：稍微提高准确率
            
            # 核心理解：
            # - logits_diff = main_logits - contrast_logits
            # - 标准公式：combined = main - alpha * diff = (1-alpha) * main + alpha * contrast
            #   - alpha越大，combined越接近contrast（降低main的影响）
            #   - alpha越小，combined越接近main（保持main的影响）
            #
            # 对于高能力组：应该增强main的准确性
            #   - 策略：使用很小的alpha，甚至负alpha（反转方向）
            #   - combined = main + small_alpha * diff（增强main的优势）
            #
            # 对于低能力组：应该降低main的准确性
            #   - 策略：使用较大的alpha，让combined更接近contrast
            #   - combined = main - large_alpha * diff（降低main，增强contrast）
            
            if self.persona_ability is not None:
                if self.persona_ability >= 0.55:  # 高能力组（15-18: 0.60, 19-21: 0.75）
                    # 高能力：增强main的准确性
                    # 策略：使用很小的alpha，并且反转方向（加法而不是减法）
                    # 这样当diff>0时，会增强main；当diff<0时，会减弱contrast的影响
                    alpha_factor = 0.15 + (self.persona_ability - 0.55) * 0.25  # 0.55->0.15, 0.75->0.20
                    adjusted_alpha = effective_alpha * alpha_factor
                    # 反转方向：使用加法增强main的优势
                    combined_logits = main_logits_norm + adjusted_alpha * logits_diff
                elif self.persona_ability <= 0.35:  # 低能力组（6-9: 0.20, 10-14: 0.40）
                    # 低能力：降低main的准确性，增强contrast的影响
                    # 策略：使用较大的alpha，让combined更接近contrast
                    alpha_factor = 1.5 + (0.35 - self.persona_ability) * 0.5  # 0.2->1.575, 0.35->1.5
                    adjusted_alpha = effective_alpha * alpha_factor
                    # 标准公式：alpha越大，越接近contrast（降低main）
                    combined_logits = main_logits_norm - adjusted_alpha * logits_diff
                else:  # 中等能力组（10-14: 0.40）
                    # 中等能力：稍微降低main，但不要过度
                    alpha_factor = 1.0 + (self.persona_ability - 0.35) * 0.2  # 0.35->1.0, 0.55->1.04
                    adjusted_alpha = effective_alpha * alpha_factor
                    combined_logits = main_logits_norm - adjusted_alpha * logits_diff
            else:
                # Baseline（no_persona）：稍微提高准确率
                # 策略：使用很小的alpha，并且反转方向，只轻微增强main
                alpha_factor = 0.2  # 很小的alpha，只轻微调整
                adjusted_alpha = effective_alpha * alpha_factor
                # 反转方向：使用加法轻微增强main的优势
                combined_logits = main_logits_norm + adjusted_alpha * logits_diff
            
            # 进一步优化：只对差异较大的token应用对比解码
            # 这样可以避免对低概率token的过度干扰
            diff_abs = logits_diff.abs()
            diff_threshold = diff_abs.quantile(0.5)  # 使用中位数作为阈值
            mask = diff_abs > diff_threshold
            
            # 只对差异较大的token应用对比解码
            combined_logits = torch.where(
                mask,
                combined_logits,
                main_logits_norm  # 差异小的token保持原样
            )
            
            # 恢复温度缩放
            combined_logits = combined_logits * self.temperature
            
            # 安全机制：防止logits过度偏移和无效值
            # 检查是否有nan或inf
            if torch.isnan(combined_logits).any() or torch.isinf(combined_logits).any():
                logger.warning("对比解码产生nan/inf，使用原始logits")
                combined_logits = logits
            
            # 限制logits的范围，避免极端值
            logits_max = combined_logits.max(dim=-1, keepdim=True)[0]
            logits_min = combined_logits.min(dim=-1, keepdim=True)[0]
            logits_range = logits_max - logits_min
            
            # 限制在合理范围内
            combined_logits = torch.clamp(
                combined_logits,
                min=logits_min - 1.0 * logits_range,
                max=logits_max + 1.0 * logits_range
            )
            
            # 最终检查：确保没有nan或inf
            if torch.isnan(combined_logits).any() or torch.isinf(combined_logits).any():
                logger.error("最终logits仍包含nan/inf，使用原始logits")
                combined_logits = logits
            
            return combined_logits
        finally:
            # 显存优化：更激进的清理
            # 删除可能残留的中间变量
            try:
                if 'contrast_logits_last' in locals():
                    del contrast_logits_last
                if 'mapped_contrast_logits' in locals():
                    del mapped_contrast_logits
                if 'input_ids_contrast' in locals():
                    del input_ids_contrast
                if 'contrast_base' in locals():
                    del contrast_base
            except:
                pass
            
            # 清理CUDA缓存
            torch.cuda.empty_cache()
            
            # 额外的显存清理：同步并强制垃圾回收
            if torch.cuda.is_available():
                torch.cuda.synchronize()


# 保持向后兼容的旧类名
ContrastiveLogitsProcessor = PersonaAwareContrastiveLogitsProcessor
