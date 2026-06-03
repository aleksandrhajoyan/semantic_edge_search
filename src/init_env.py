import os
from pathlib import Path

def setup_strict_cache_paths(base_dir: str = "."):
    project_root = Path(base_dir).resolve()
    cache_dir = project_root / "cache"
    
    os.environ["HF_HOME"] = str(cache_dir / "huggingface")
    os.environ["TORCH_HOME"] = str(cache_dir / "torch")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    
    print(f"✅ Окружение настроено. Кэш направлен в: {cache_dir}")

if __name__ == "__main__":
    setup_strict_cache_paths()