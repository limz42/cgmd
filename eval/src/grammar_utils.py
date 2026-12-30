"""语法文件工具模块，用于根据模板名称自动选择对应的BNF语法文件。"""

import os
from pathlib import Path
from typing import Optional, Dict
import yaml


GRAMMAR_DIR = Path(__file__).parent.parent / "grammars"
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"


def load_template_grammar_map(config_path: Optional[str] = None) -> Dict[str, str]:
    """
    从配置文件加载模板和语法文件的映射关系
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认路径
        
    Returns:
        模板名称到语法文件名的映射字典
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        print(f"警告: 配置文件不存在: {config_path}，使用空映射")
        return {}
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        template_grammar_map = config.get('template_grammar_map', {})
        
        if not template_grammar_map:
            print(f"警告: 配置文件中未找到 template_grammar_map 配置项")
        
        return template_grammar_map
    except Exception as e:
        print(f"警告: 加载配置文件失败: {e}，使用空映射")
        return {}


TEMPLATE_GRAMMAR_MAP = load_template_grammar_map()


def get_grammar_path_for_template(template_path: Optional[str], config_path: Optional[str] = None) -> Optional[str]:
    """
    根据模板路径自动获取对应的BNF语法文件路径
    
    Args:
        template_path: 模板文件路径或模板名称
        config_path: 配置文件路径，如果为None则使用默认路径
        
    Returns:
        对应的BNF语法文件路径，如果没有匹配则返回None
    """
    if not template_path:
        return None
    
    grammar_map = load_template_grammar_map(config_path) if config_path else TEMPLATE_GRAMMAR_MAP
    
    template_name = os.path.basename(template_path)
    if "." in template_name:
        template_name = os.path.splitext(template_name)[0]
    
    grammar_filename = grammar_map.get(template_name)
    if not grammar_filename:
        return None
    
    grammar_path = GRAMMAR_DIR / grammar_filename
    if grammar_path.exists():
        return str(grammar_path)
    
    return None


def list_available_grammars() -> dict:
    """
    列出所有可用的BNF语法文件
    
    Returns:
        语法文件名称到路径的映射字典
    """
    grammars = {}
    if GRAMMAR_DIR.exists():
        for grammar_file in GRAMMAR_DIR.glob("*.bnf"):
            grammars[grammar_file.name] = str(grammar_file)
    return grammars
