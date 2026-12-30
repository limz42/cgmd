"""模板管理模块，负责加载、解析和渲染测试模板。"""

import string
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class TemplateManager:
    """模板管理器，负责模板的加载、解析和渲染。"""

    def __init__(self, template_dir: str, helper_dir: Optional[str] = None, default_k: int = 3):
        """
        初始化模板管理器

        Args:
            template_dir: 测试模板目录路径
            helper_dir: 辅助模板目录路径，默认为template_dir/helper
            default_k: 默认的fewshot样本数量，默认为3
        """
        self.template_dir = Path(template_dir)
        self.helper_dir = Path(helper_dir) if helper_dir else self.template_dir / "helper"
        self.default_k = default_k
        self._templates: Dict[str, str] = {}
        self._helper_templates: Dict[str, str] = {}
        self._role_content: Optional[str] = None

    def load_template(self, template_name: str) -> str:
        """
        加载模板文件

        Args:
            template_name: 模板文件名

        Returns:
            模板内容字符串
        """
        if template_name in self._templates:
            return self._templates[template_name]

        template_path = self.template_dir / template_name
        if not template_path.exists():
            raise FileNotFoundError(f"模板文件不存在: {template_path}")

        content = template_path.read_text(encoding="utf-8")
        self._templates[template_name] = content
        logger.info(f"已加载模板: {template_name}")
        return content

    def load_helper_template(self, helper_name: str) -> str:
        """
        加载辅助模板文件

        Args:
            helper_name: 辅助模板文件名

        Returns:
            辅助模板内容字符串
        """
        if helper_name in self._helper_templates:
            return self._helper_templates[helper_name]

        helper_path = self.helper_dir / helper_name
        if not helper_path.exists():
            raise FileNotFoundError(f"辅助模板文件不存在: {helper_path}")

        content = helper_path.read_text(encoding="utf-8")
        self._helper_templates[helper_name] = content
        logger.info(f"已加载辅助模板: {helper_name}")
        return content

    def load_role_content(self) -> str:
        """
        加载角色声明内容

        Returns:
            角色声明文本
        """
        if self._role_content is not None:
            return self._role_content

        role_path = self.helper_dir / "role.md"
        if not role_path.exists():
            logger.warning(f"角色声明文件不存在: {role_path}")
            self._role_content = ""
            return self._role_content

        self._role_content = role_path.read_text(encoding="utf-8").strip()
        logger.info("已加载角色声明")
        return self._role_content

    def extract_fields(self, template: str) -> Set[str]:
        """
        提取模板中的字段占位符

        Args:
            template: 模板内容字符串

        Returns:
            占位符字段名集合
        """
        formatter = string.Formatter()
        fields = set()
        for _, field_name, _, _ in formatter.parse(template):
            if field_name is not None:
                fields.add(field_name)
        return fields

    def render_fewshot_examples(
        self,
        helper_template: str,
        fewshot_data: List[dict],
        k: int = 3,
    ) -> str:
        """
        渲染few-shot示例

        使用辅助模板格式化每个fewshot样本，拼接为examples字段内容

        Args:
            helper_template: 辅助模板内容
            fewshot_data: fewshot样本数据列表
            k: 选取的fewshot样本数量

        Returns:
            格式化后的fewshot示例文本
        """
        examples = []
        selected = fewshot_data[:k]
        # logger.info(f"选取 {len(selected)} 个fewshot示例 (k={k})")

        for i, example in enumerate(selected, 1):
            values = dict(example)
            values["index"] = str(i)
            try:
                rendered = helper_template.format(**values)
                examples.append(rendered)
            except KeyError as e:
                logger.warning(f"Fewshot示例 {i} 渲染失败，缺失字段: {e}")
                examples.append("")

        return "\n\n".join(examples)

    def render_template(
        self,
        template: str,
        sample: dict,
        fewshot_data: Optional[List[dict]] = None,
        fewshot_helper: Optional[str] = None,
        fewshot_k: Optional[int] = None,
    ) -> str:
        """
        渲染模板，填充字段值

        处理规则：
        - role字段使用role.md内容填充
        - examples字段使用fewshot辅助模板格式化后的内容填充
        - 其他字段使用样本的对应字段填充（支持嵌套字段展平）

        Args:
            template: 模板内容字符串
            sample: 样本数据字典
            fewshot_data: fewshot样本数据列表
            fewshot_helper: fewshot辅助模板文件名
            fewshot_k: fewshot样本数量，None时使用default_k

        Returns:
            渲染后的提示词文本
        """
        fields = self.extract_fields(template)
        values: Dict[str, str] = {}

        if "role" in fields:
            values["role"] = self.load_role_content()

        if "examples" in fields:
            if fewshot_data and fewshot_helper:
                helper_content = self.load_helper_template(fewshot_helper)
                k = fewshot_k if fewshot_k is not None else self.default_k
                values["examples"] = self.render_fewshot_examples(
                    helper_content, fewshot_data, k
                )
            else:
                values["examples"] = ""
                logger.warning("模板需要examples字段但未提供fewshot数据或辅助模板")

        flat_sample = self._flatten_sample(sample)
        for field in fields:
            if field not in values:
                if field in flat_sample:
                    values[field] = str(flat_sample[field])
                else:
                    values[field] = ""
                    logger.warning(f"模板字段 '{field}' 在样本中未找到，使用空字符串")

        try:
            return template.format(**values)
        except KeyError as e:
            logger.error(f"模板渲染失败，缺失字段: {e}")
            raise

    def _flatten_sample(self, sample: dict) -> dict:
        """
        将嵌套的样本数据展平为一维字典

        展平规则：对于嵌套字典，同时添加带前缀和不带前缀的键
        例如: {"positive": {"dag": "..."}} → {"dag": "...", "positive_dag": "..."}

        Args:
            sample: 原始样本数据

        Returns:
            展平后的样本数据
        """
        flat = {}
        for key, value in sample.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    flat[subkey] = subvalue
                    flat[f"{key}_{subkey}"] = subvalue
            else:
                flat[key] = value
        return flat

    def validate_template(self, template: str, required_fields: Set[str]) -> bool:
        """
        验证模板是否包含所有必需字段

        Args:
            template: 模板内容字符串
            required_fields: 必需字段集合

        Returns:
            模板是否有效
        """
        actual_fields = self.extract_fields(template)
        missing = required_fields - actual_fields
        if missing:
            logger.warning(f"模板缺少必需字段: {missing}")
            return False
        return True

    def list_templates(self) -> List[str]:
        """列出模板目录中的所有模板文件"""
        if not self.template_dir.exists():
            return []
        return [f.name for f in self.template_dir.glob("*.md") if f.is_file()]

    def list_helper_templates(self) -> List[str]:
        """列出辅助模板目录中的所有辅助模板文件"""
        if not self.helper_dir.exists():
            return []
        return [f.name for f in self.helper_dir.glob("*.md") if f.is_file()]
