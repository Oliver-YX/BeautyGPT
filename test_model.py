python - <<'PY'
from transformers import AutoConfig
print("✅ Transformers:", __import__("transformers").__version__)
print("✅ Model type:", AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct").model_type)
import llamafactory; print("✅ LLaMA-Factory:", llamafactory.__version__)
PY
