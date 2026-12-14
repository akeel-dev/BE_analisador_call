import os
import sys
import tempfile
from pathlib import Path

# Banco e arquivos temporários, modo de demonstração: precisa ser definido antes de importar o app.
_TMP = tempfile.mkdtemp(prefix="call_review_teste_")
os.environ["PASTA_DADOS"] = _TMP
os.environ["BANCO_URL"] = f"sqlite:///{_TMP}/teste.db"
os.environ["TRANSCRICAO"] = "fixture"
os.environ["AVALIADOR"] = "demo"
os.environ["N8N_WEBHOOK_URL"] = ""
os.environ["API_TOKEN"] = ""
os.environ["CLAUDE_MODELO"] = "sonnet"
os.environ["CONTEXTO_ANTES_S"] = "3"
os.environ["CONTEXTO_DEPOIS_S"] = "2"
os.environ["DURACAO_CARTAO_S"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
