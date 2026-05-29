
import sys
print("Python version:", sys.version)
print("Working directory:", sys.path[0])

try:
    import gradio
    print("Gradio version:", gradio.__version__)
except Exception as e:
    print("Gradio import error:", e)

try:
    from config import MedicalRAGConfig
    config = MedicalRAGConfig()
    print("Config loaded successfully")
    print("Embedding URL:", config.embedding_base_url)
except Exception as e:
    print("Config import error:", e)
