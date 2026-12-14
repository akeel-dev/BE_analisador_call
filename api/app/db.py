"""Modelo de dados (as sete tabelas do documento de desenho).

SQLite por padrão para rodar em localhost; troque BANCO_URL por um Postgres para produção.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import config


def agora() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Aluno(Base):
    __tablename__ = "aluno"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    nome: Mapped[str] = mapped_column(String(200), unique=True)
    turma: Mapped[str | None] = mapped_column(String(100))
    negocio: Mapped[str | None] = mapped_column(Text)
    calls: Mapped[list["Call"]] = relationship(back_populates="aluno")


class Call(Base):
    __tablename__ = "call"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    aluno_id: Mapped[int] = mapped_column(ForeignKey("aluno.id"))
    titulo: Mapped[str | None] = mapped_column(String(300))
    arquivo_video: Mapped[str] = mapped_column(String(500))
    duracao_s: Mapped[float | None] = mapped_column(Float)
    enviada_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)
    # recebida -> transcrita -> avaliada -> pronta (resumo gerado) -> publicada ; ou erro
    status: Mapped[str] = mapped_column(String(30), default="recebida")
    erro: Mapped[str | None] = mapped_column(Text)
    # Calls do conjunto de teste nunca entram como exemplo no prompt.
    holdout: Mapped[bool] = mapped_column(Boolean, default=False)
    arquivo_resumo: Mapped[str | None] = mapped_column(String(500))
    # Revisão do mentor
    revisao_iniciada_em: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    publicada_em: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mentor: Mapped[str | None] = mapped_column(String(200))
    nota_final: Mapped[float | None] = mapped_column(Float)
    feedback_mentor: Mapped[str | None] = mapped_column(Text)
    arquivo_resumo_aluno: Mapped[str | None] = mapped_column(String(500))
    # Avaliação que o mentor revisou ao publicar (reavaliações depois disso não mudam o que o aluno vê)
    avaliacao_publicada_id: Mapped[int | None] = mapped_column(Integer)

    aluno: Mapped[Aluno] = relationship(back_populates="calls")
    transcricao: Mapped["Transcricao | None"] = relationship(back_populates="call", uselist=False)
    avaliacoes: Mapped[list["Avaliacao"]] = relationship(back_populates="call", order_by="Avaliacao.id")
    revisoes: Mapped[list["Revisao"]] = relationship(back_populates="call")

    @property
    def avaliacao_atual(self) -> "Avaliacao | None":
        return self.avaliacoes[-1] if self.avaliacoes else None


class Transcricao(Base):
    __tablename__ = "transcricao"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id"), unique=True)
    # [{"id", "inicio", "fim", "falante", "texto", "palavras": [{"p", "inicio", "fim"}]}]
    segmentos: Mapped[list] = mapped_column(JSON)
    modelo_asr: Mapped[str] = mapped_column(String(200))
    criada_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)
    call: Mapped[Call] = relationship(back_populates="transcricao")


class Rubrica(Base):
    __tablename__ = "rubrica"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    versao: Mapped[str] = mapped_column(String(50), unique=True)
    conteudo: Mapped[str] = mapped_column(Text)
    publicada_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)


class Avaliacao(Base):
    __tablename__ = "avaliacao"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id"))
    rubrica_versao: Mapped[str] = mapped_column(String(50))
    modelo_llm: Mapped[str] = mapped_column(String(200))
    casos_usados: Mapped[list] = mapped_column(JSON, default=list)  # ids de Revisao usados como exemplo
    notas_etapas: Mapped[list] = mapped_column(JSON, default=list)  # [{"etapa", "nota", "comentario"}]
    resumo: Mapped[str | None] = mapped_column(Text)
    descartados: Mapped[list] = mapped_column(JSON, default=list)  # desvios cujo trecho não foi achado
    criada_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)
    call: Mapped[Call] = relationship(back_populates="avaliacoes")
    desvios: Mapped[list["Desvio"]] = relationship(back_populates="avaliacao", order_by="Desvio.inicio_s")


class Desvio(Base):
    __tablename__ = "desvio"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    avaliacao_id: Mapped[int] = mapped_column(ForeignKey("avaliacao.id"))
    etapa: Mapped[str] = mapped_column(String(100))
    tipo: Mapped[str] = mapped_column(String(100))
    gravidade: Mapped[str] = mapped_column(String(20))
    inicio_s: Mapped[float] = mapped_column(Float)
    fim_s: Mapped[float] = mapped_column(Float)
    trecho: Mapped[str] = mapped_column(Text)
    problema: Mapped[str] = mapped_column(Text)
    esperado: Mapped[str] = mapped_column(Text)
    confianca: Mapped[float] = mapped_column(Float, default=0.5)
    avaliacao: Mapped[Avaliacao] = relationship(back_populates="desvios")
    revisao: Mapped["Revisao | None"] = relationship(back_populates="desvio", uselist=False)


VEREDITOS = ("concordo", "discordo", "outra_coisa", "faltou")


class Revisao(Base):
    """Cada linha é um caso corrigido: a base de memória que melhora a IA."""

    __tablename__ = "revisao"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    desvio_id: Mapped[int | None] = mapped_column(ForeignKey("desvio.id"), unique=True)  # nulo em "faltou"
    call_id: Mapped[int] = mapped_column(ForeignKey("call.id"))
    mentor: Mapped[str] = mapped_column(String(200))
    veredito: Mapped[str] = mapped_column(String(20))
    etapa: Mapped[str] = mapped_column(String(100))  # etapa final (corrigida, se for o caso)
    gravidade: Mapped[str] = mapped_column(String(20))
    trecho: Mapped[str] = mapped_column(Text)
    inicio_s: Mapped[float] = mapped_column(Float)
    fim_s: Mapped[float] = mapped_column(Float)
    comentario: Mapped[str | None] = mapped_column(Text)
    esperado: Mapped[str | None] = mapped_column(Text)  # usado em "faltou": o que o aluno deveria ter feito
    rubrica_versao: Mapped[str] = mapped_column(String(50))
    criada_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)
    desvio: Mapped[Desvio | None] = relationship(back_populates="revisao")
    call: Mapped[Call] = relationship(back_populates="revisoes")


engine = create_engine(
    config.banco_url,
    connect_args={"check_same_thread": False} if config.banco_url.startswith("sqlite") else {},
)

if config.banco_url.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(conexao, _):  # noqa: ANN001
        cursor = conexao.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


Sessao = sessionmaker(bind=engine, expire_on_commit=False)


def criar_tabelas() -> None:
    Base.metadata.create_all(engine)
