"""Configuração lida de variáveis de ambiente (ou de um arquivo .env na pasta api/)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]  # pasta call-review/


def _carregar_dotenv() -> None:
    arquivo = RAIZ / "api" / ".env"
    if not arquivo.exists():
        return
    for linha in arquivo.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, valor = linha.split("=", 1)
        os.environ.setdefault(chave.strip(), valor.strip().strip('"').strip("'"))


_carregar_dotenv()


def _bool(nome: str, padrao: bool) -> bool:
    valor = os.getenv(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


def _fonte_padrao() -> str:
    candidatas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for caminho in candidatas:
        if Path(caminho).exists():
            return caminho
    return ""


@dataclass
class Config:
    # Pastas
    pasta_dados: Path = field(default_factory=lambda: Path(os.getenv("PASTA_DADOS", RAIZ / "dados")))
    pasta_rubricas: Path = field(default_factory=lambda: Path(os.getenv("PASTA_RUBRICAS", RAIZ / "rubrica")))
    banco_url: str = field(default_factory=lambda: os.getenv("BANCO_URL", ""))

    # Transcrição: "fixture" (usa a transcrição enviada junto, para demonstração),
    # "mlx_whisper" (GPU do Mac com Apple Silicon), "faster_whisper" (CPU/CUDA) ou "parakeet".
    transcricao: str = field(default_factory=lambda: os.getenv("TRANSCRICAO", "fixture"))
    whisper_modelo: str = field(default_factory=lambda: os.getenv("WHISPER_MODELO", "large-v3"))
    # Whisper na GPU do Apple Silicon (TRANSCRICAO=mlx_whisper): ~5x tempo real num M4, qualidade próxima do large-v3
    whisper_mlx_modelo: str = field(
        default_factory=lambda: os.getenv("WHISPER_MLX_MODELO", "mlx-community/whisper-large-v3-turbo")
    )
    parakeet_modelo: str = field(
        default_factory=lambda: os.getenv("PARAKEET_MODELO", "nvidia/parakeet-tdt-0.6b-v3")
    )
    # Diarização com pyannote (precisa de HF_TOKEN e aceitar os termos do modelo no Hugging Face)
    diarizacao: bool = field(default_factory=lambda: _bool("DIARIZACAO", False))
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))

    # Avaliação: "claude_cli" (Claude Code instalado e logado nesta máquina), "openrouter"
    # ou "demo" (regras simples, sem LLM, só para testar o fluxo)
    avaliador: str = field(default_factory=lambda: os.getenv("AVALIADOR", "demo"))
    claude_modelo: str = field(default_factory=lambda: os.getenv("CLAUDE_MODELO", "sonnet"))
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_modelo: str = field(default_factory=lambda: os.getenv("OPENROUTER_MODELO", "anthropic/claude-sonnet-4.5"))
    openrouter_sem_retencao: bool = field(default_factory=lambda: _bool("OPENROUTER_SEM_RETENCAO", True))
    exemplos_no_prompt: int = field(default_factory=lambda: int(os.getenv("EXEMPLOS_NO_PROMPT", "5")))

    # Vídeo
    contexto_antes_s: float = field(default_factory=lambda: float(os.getenv("CONTEXTO_ANTES_S", "20")))
    contexto_depois_s: float = field(default_factory=lambda: float(os.getenv("CONTEXTO_DEPOIS_S", "10")))
    duracao_cartao_s: float = field(default_factory=lambda: float(os.getenv("DURACAO_CARTAO_S", "3")))
    fonte: str = field(default_factory=lambda: os.getenv("FONTE", _fonte_padrao()))

    # Orquestração: se definido, o upload dispara este webhook do n8n em vez de rodar o pipeline direto.
    n8n_webhook_url: str = field(default_factory=lambda: os.getenv("N8N_WEBHOOK_URL", ""))
    # Endereço da API visto pelo n8n (em Docker, normalmente http://host.docker.internal:8000)
    api_url_publica: str = field(default_factory=lambda: os.getenv("API_URL_PUBLICA", "http://localhost:8000"))
    # Endereço das páginas web, usado nos links das notificações
    web_url: str = field(default_factory=lambda: os.getenv("WEB_URL", "http://localhost:5173"))
    # Senha exigida (cabeçalho X-Api-Token) de todo pedido que não venha de localhost, como os do n8n pelo túnel.
    api_token: str = field(default_factory=lambda: os.getenv("API_TOKEN", ""))

    def __post_init__(self) -> None:
        self.pasta_dados.mkdir(parents=True, exist_ok=True)
        if not self.banco_url:
            self.banco_url = f"sqlite:///{self.pasta_dados / 'call_review.db'}"

    def pasta_call(self, call_id: int) -> Path:
        pasta = self.pasta_dados / "calls" / str(call_id)
        pasta.mkdir(parents=True, exist_ok=True)
        return pasta


config = Config()
