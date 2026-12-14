"""Leitura da rubrica em markdown.

Formato esperado: um título `## Etapa: <nome>` por etapa. A versão ativa é o arquivo
`v<N>.md` de maior número na pasta de rubricas, e ela é registrada no banco na primeira vez que é usada.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import config
from .db import Rubrica

_TITULO_ETAPA = re.compile(r"^##\s+Etapa:\s*(.+?)\s*$", re.MULTILINE)
_ARQUIVO_VERSAO = re.compile(r"^v(\d+)\.md$")


@dataclass
class RubricaAtiva:
    versao: str
    conteudo: str
    etapas: list[str]


def etapas_da_rubrica(conteudo: str) -> list[str]:
    return [m.group(1) for m in _TITULO_ETAPA.finditer(conteudo)]


def _arquivo_mais_recente(pasta: Path) -> Path:
    candidatos = []
    for arquivo in pasta.glob("v*.md"):
        m = _ARQUIVO_VERSAO.match(arquivo.name)
        if m:
            candidatos.append((int(m.group(1)), arquivo))
    if not candidatos:
        raise FileNotFoundError(f"Nenhuma rubrica v<N>.md encontrada em {pasta}")
    return max(candidatos)[1]


def carregar_rubrica(sessao: Session) -> RubricaAtiva:
    arquivo = _arquivo_mais_recente(config.pasta_rubricas)
    versao = arquivo.stem
    conteudo = arquivo.read_text(encoding="utf-8")
    etapas = etapas_da_rubrica(conteudo)
    if not etapas:
        raise ValueError(f"A rubrica {arquivo.name} não tem nenhum título '## Etapa: <nome>'")

    registro = sessao.scalar(select(Rubrica).where(Rubrica.versao == versao))
    if registro is None:
        sessao.add(Rubrica(versao=versao, conteudo=conteudo))
        sessao.commit()
    elif registro.conteudo != conteudo:
        raise ValueError(
            f"A rubrica {versao} foi alterada depois de usada. Salve as mudanças como uma versão nova "
            f"(ex.: v{int(versao[1:]) + 1}.md) para que as avaliações antigas continuem comparáveis."
        )
    return RubricaAtiva(versao=versao, conteudo=conteudo, etapas=etapas)
