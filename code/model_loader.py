"""
Model Loader: Supports loading 7B main model and 7B contrast model with 16-bit (float16) precision
Optimized for single GPU (RTX 5090)
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from loguru import logger
import torch
import os
from typing import Optional, Tuple

def load_quantized_model(
    model_path: str,
    device_map: Optional[str] = "auto",
    is_contrast_model: bool = False
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load model with 16-bit (float16) precision
    
    Args:
        model_path: Model path (local path or HuggingFace model ID)
        device_map: Device mapping strategy
            - "auto": Automatic allocation (single GPU)
            - "cuda:0": Explicitly use GPU 0
        is_contrast_model: Whether this is a contrast model (for optimizing device allocation)
    
    Returns:
        (model, tokenizer) tuple
    """
    num_gpus = torch.cuda.device_count()
    logger.info(f"Loading model: {model_path} ({'contrast model' if is_contrast_model else 'main model'})")
    logger.info(f"Available GPUs: {num_gpus}")
    
    # For single GPU setup, use cuda:0 explicitly
    if device_map == "auto" and num_gpus == 1:
        device_map = "cuda:0"
        logger.info("Single GPU detected, using cuda:0")
    
    # Check if path is a local directory
    is_local_path = os.path.isdir(model_path) and os.path.exists(model_path)
    if is_local_path:
        logger.info(f"Using local model path: {model_path}")
        # Verify model files exist
        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"Model directory exists but config.json not found: {config_path}\n"
                f"Please ensure the model is properly downloaded."
            )
    else:
        logger.info(f"Using HuggingFace model ID: {model_path}")
    
    # Load tokenizer with local_files_only for local paths
    tokenizer_kwargs = {
        "trust_remote_code": True
    }
    if is_local_path:
        tokenizer_kwargs["local_files_only"] = True
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    # For single GPU setup, both models use the same device
    if is_contrast_model:
        logger.info(f"Loading contrast model (16-bit float16): {model_path}")
    else:
        logger.info(f"Loading main model (16-bit float16): {model_path}")

    # Load model with 16-bit (float16) precision
    # Note: For single GPU RTX 5090 (24GB VRAM), two 7B models (float16, ~14GB each) 
    # may exceed memory. If main and contrast models are the same, they will share the same instance.
    # 兼容性修复：RTX 5090 (sm_120) 需要特殊处理 - 先加载到CPU再转移到GPU
    # 临时禁用low_cpu_mem_usage以避免CUDA kernel兼容性问题
    import os as os_module
    use_low_cpu_mem = os_module.environ.get("USE_LOW_CPU_MEM", "False").lower() == "true"
    
    model_kwargs = {
        "device_map": "cpu" if not use_low_cpu_mem else device_map,  # 先加载到CPU
        "trust_remote_code": True,
        "low_cpu_mem_usage": use_low_cpu_mem,  # 禁用以避免CUDA kernel问题
        "dtype": torch.float16,  # Use dtype instead of torch_dtype (deprecated)
    }
    if is_local_path:
        model_kwargs["local_files_only"] = True
    
    logger.info("正在加载模型（兼容模式：先加载到CPU）...")
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    
    # 确保模型完全在CPU上（先清理可能的GPU残留）
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 如果加载到CPU，现在转移到GPU
    if not use_low_cpu_mem and torch.cuda.is_available():
        logger.info("将模型转移到GPU...")
        try:
            # 对于有hf_device_map的模型，需要特殊处理
            if hasattr(model, 'hf_device_map') and model.hf_device_map:
                # 使用device_map重新分配
                from accelerate import dispatch_model
                model = dispatch_model(model, device_map={"": "cuda:0"})
            else:
                # 普通模型直接转移
                model = model.to("cuda:0")
            # 验证模型确实在GPU上
            device_check = next(model.parameters()).device
            logger.info(f"✅ 模型已转移到设备: {device_check}")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"GPU显存不足，模型保持在CPU: {e}")
                # 确保模型完全在CPU上
                model = model.cpu()
                # 清理GPU显存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                logger.warning(f"模型转移到GPU失败: {e}，尝试直接.to()方法")
                try:
                    model = model.to("cuda:0")
                    device_check = next(model.parameters()).device
                    logger.info(f"✅ 使用.to()方法成功，模型在设备: {device_check}")
                except Exception as e2:
                    logger.warning(f"所有转移方法都失败: {e2}，模型保持在CPU")
                    model = model.cpu()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # 优化：启用gradient checkpointing以节省显存（单GPU 5090，两个7B模型）
    # 虽然会稍微降低速度，但可以避免OOM错误
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        logger.info("✅ 已启用gradient checkpointing以节省显存")
    
    # 优化：使用torch.compile加速（PyTorch 2.0+）
    # 注意：对比模型不启用torch.compile，因为会与CUDA graph产生冲突导致AssertionError
    # 注意：RTX 5090 (sm_120) 可能不支持torch.compile，暂时禁用以避免CUDA kernel错误
    # 注意：这可能会增加首次运行的编译时间，但后续运行会更快
    use_torch_compile = os.environ.get("USE_TORCH_COMPILE", "False").lower() == "true"
    if not is_contrast_model and use_torch_compile:  # 只对主模型启用torch.compile（如果环境变量允许）
        try:
            if hasattr(torch, 'compile') and torch.__version__ >= "2.0.0":
                logger.info("使用torch.compile加速模型推理...")
                model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
                logger.info("✅ torch.compile已启用，将加速推理")
        except Exception as e:
            logger.warning(f"torch.compile不可用或失败: {e}，继续使用标准模式")
    else:
        if is_contrast_model:
            logger.info("对比模型不使用torch.compile，避免CUDA graph冲突")
        else:
            logger.info("torch.compile已禁用（RTX 5090兼容性），使用标准模式")
    
    # Log model device information
    if hasattr(model, 'hf_device_map'):
        logger.info(f"Model device mapping: {model.hf_device_map}")
    else:
        device = next(model.parameters()).device
        logger.info(f"Model loaded on device: {device}")
    
    logger.info(f"Model loaded successfully. Available GPUs: {torch.cuda.device_count()}")
    return model, tokenizer

