"""
数据加载器：从Counterfactual-Persona-Simulation加载数据
"""
import json
import os
from typing import List, Dict
from loguru import logger

def load_counterfactual_dataset(dataset_path: str) -> List[Dict]:
    """
    加载Counterfactual-Persona-Simulation的数据集
    
    Args:
        dataset_path: 数据集JSON文件路径
    
    Returns:
        样本列表，每个样本包含"question"和"answer"
    """
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 为每个样本添加唯一ID并提取答案
        processed_data = []
        for idx, sample in enumerate(data):
            question = sample.get("question", "")
            answer_text = sample.get("answer", "")
            
            # 从答案文本中提取最终答案（格式：#### 数字）
            import re
            answer_match = re.search(r"####\s*([-+]?\d*\.\d+|\d+)", answer_text)
            final_answer = answer_match.group(1).strip() if answer_match else ""
            
            processed_data.append({
                "sample_id": idx,
                "question": question,
                "answer": answer_text,  # 保留完整答案文本
                "final_answer": final_answer  # 提取的最终答案数字
            })
        
        logger.info(f"成功加载数据集: {len(processed_data)}个样本（来自{dataset_path}）")
        return processed_data
    
    except FileNotFoundError:
        logger.error(f"数据集文件不存在: {dataset_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"数据集格式错误: {dataset_path}, 错误: {e}")
        raise
    except Exception as e:
        logger.error(f"加载数据集时出错: {e}")
        raise

def load_data(file_path: str) -> List[Dict]:
    """
    通用的数据加载函数（兼容原有接口）
    
    Args:
        file_path: 数据文件路径
    
    Returns:
        样本列表
    """
    if file_path.endswith('.json'):
        return load_counterfactual_dataset(file_path)
    elif file_path.endswith('.jsonl'):
        # 支持JSONL格式
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if line.strip():
                    sample = json.loads(line)
                    sample["sample_id"] = idx
                    data.append(sample)
        logger.info(f"成功加载JSONL数据集: {len(data)}个样本")
        return data
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")

