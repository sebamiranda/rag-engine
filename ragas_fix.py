import site
import os

def patch_ragas():
    for packages_path in site.getsitepackages():
        base_path = os.path.join(packages_path, 'ragas', 'llms', 'base.py')
        if os.path.exists(base_path):
            with open(base_path, 'r') as f:
                content = f.read()
            
            old = 'from langchain_community.chat_models.vertexai import ChatVertexAI'
            new = '''try:
    from langchain_community.chat_models.vertexai import ChatVertexAI
except ImportError:
    ChatVertexAI = None'''
            
            if old in content:
                content = content.replace(old, new)
                with open(base_path, 'w') as f:
                    f.write(content)
                print(f"✅ Parcheado: {base_path}")
            else:
                print(f"ℹ️ Ya estaba parcheado o no encontrado en: {base_path}")
            return
    
    print("❌ No se encontró ragas instalado")

if __name__ == "__main__":
    patch_ragas()