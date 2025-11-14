"""通用工具函数"""
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional


def project_root() -> Path:
    """返回项目根目录"""
    return Path(__file__).resolve().parents[2]


def stable_hash(text: str, length: int = 12) -> str:
    """生成稳定 hash（用于 tag_id）"""
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:length]


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """加载 YAML 配置"""
    import yaml
    
    if config_path is None:
        config_path = project_root() / "conf" / "tagging.yaml"
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dir(path: Path) -> Path:
    """确保目录存在"""
    path.mkdir(parents=True, exist_ok=True)
    return path
