"""Gera uma call de exemplo (vídeo + transcrição em JSON) para testar o fluxo sem GPU e sem chave de API.

O vídeo mostra o texto de cada fala na tela, no tempo certo, para conferir os cortes a olho.
O áudio é mudo: no modo TRANSCRICAO=fixture a transcrição vem do JSON, não do áudio.

Uso:  python amostras/gerar_amostra.py
Gera: amostras/call-exemplo.mp4 e amostras/call-exemplo.transcricao.json
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import textwrap
from pathlib import Path

PASTA = Path(__file__).resolve().parent
PALAVRAS_POR_SEGUNDO = 2.6
PAUSA = 0.6

# Aluna vende um software de agendamento para clínicas de estética.
# Erros de propósito (com o que as regras de demonstração fazem com cada um):
#   - Descoberta: apresenta o produto depois de uma pergunta só            -> detectado
#   - Descoberta: nunca pergunta o impacto do problema                      -> NÃO detectado (use "marcar erro aqui")
#   - Apresentação: lista funcionalidades sem ligar às dores (monólogo)     -> NÃO detectado
#   - Objeções: oferece desconto logo na primeira objeção de preço          -> detectado
#   - Fechamento: encerra sem próximo passo                                 -> detectado
DIALOGO = [
    ("ALUNO", "Oi Carlos, tudo bem? Aqui é a Marina, da Agenda Bela. Obrigada por separar esse tempo."),
    ("CLIENTE", "Oi Marina, tudo certo. Pode falar."),
    ("ALUNO", "A ideia hoje é entender como funciona a agenda da sua clínica e ver se faz sentido a gente trabalhar junto. Leva uns quinze minutos, tudo bem?"),
    ("CLIENTE", "Tudo bem, tenho uns vinte minutos."),
    ("ALUNO", "Ótimo. Hoje vocês marcam os horários como?"),
    ("CLIENTE", "A recepcionista marca pelo WhatsApp e anota numa planilha. Às vezes dá confusão, marca duas clientes no mesmo horário."),
    ("ALUNO", "Entendi. Então, o nosso produto faz exatamente isso, ele organiza toda a agenda num lugar só e a cliente marca sozinha pelo link."),
    ("CLIENTE", "Hum, interessante."),
    ("ALUNO", "Ele tem lembrete automático por WhatsApp, tem confirmação de presença, tem relatório de faturamento por profissional, tem controle de pacotes, tem integração com o Instagram e ainda tem um painel com todos os indicadores da clínica."),
    ("CLIENTE", "E a recepcionista ia continuar precisando fazer alguma coisa?"),
    ("ALUNO", "Ela só confere a agenda do dia. O resto o sistema faz sozinho. A gente também tem suporte por chat de segunda a sábado."),
    ("CLIENTE", "Entendi. E quanto custa?"),
    ("ALUNO", "O plano da clínica com até cinco profissionais sai por quatrocentos e noventa reais por mês."),
    ("CLIENTE", "Achei caro. Hoje eu não pago nada pela planilha, né."),
    ("ALUNO", "Entendo. Mas olha, se você fechar essa semana eu consigo te dar um desconto de vinte por cento nos três primeiros meses."),
    ("CLIENTE", "Pode ser, mas preciso ver com a minha sócia antes."),
    ("ALUNO", "Claro, sem problema. Ela participa das decisões da clínica?"),
    ("CLIENTE", "Sim, a gente decide tudo junto."),
    ("ALUNO", "Perfeito. Então pensa com calma, conversa com ela e qualquer coisa me chama no WhatsApp."),
    ("CLIENTE", "Combinado, Marina. Obrigado."),
    ("ALUNO", "Eu que agradeço, Carlos. Boa semana pra você."),
]


def montar_transcricao() -> list[dict]:
    segmentos, t = [], 1.0
    for i, (falante, texto) in enumerate(DIALOGO):
        palavras = texto.split()
        passo = 1 / PALAVRAS_POR_SEGUNDO
        lista = [{"p": p, "inicio": round(t + j * passo, 2), "fim": round(t + (j + 1) * passo - 0.05, 2)}
                 for j, p in enumerate(palavras)]
        fim = round(t + len(palavras) * passo, 2)
        segmentos.append({"id": i, "inicio": round(t, 2), "fim": fim, "falante": falante, "texto": texto, "palavras": lista})
        t = fim + PAUSA
    return segmentos


def _esc(caminho: Path) -> str:
    return str(caminho).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def gerar_video(segmentos: list[dict], destino: Path) -> None:
    duracao = segmentos[-1]["fim"] + 1.5
    fonte = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    fonte_opt = f"fontfile='{_esc(fonte)}':" if fonte.exists() else ""
    with tempfile.TemporaryDirectory() as tmp:
        pasta = Path(tmp)
        titulo = pasta / "titulo.txt"
        titulo.write_text("Call de exemplo  ·  Marina (aluna) x Carlos (cliente)", encoding="utf-8")
        filtros = [
            f"drawtext={fonte_opt}textfile='{_esc(titulo)}':expansion=none:fontcolor=0xb8c4d6:fontsize=26:x=40:y=30",
            f"drawtext={fonte_opt}text='%{{pts\\:hms}}':fontcolor=white:fontsize=26:x=w-tw-40:y=30",
        ]
        for s in segmentos:
            nome = pasta / f"f{s['id']}.txt"
            nome.write_text(textwrap.fill(s["texto"], 52), encoding="utf-8")
            rotulo = pasta / f"r{s['id']}.txt"
            rotulo.write_text("Marina (aluna)" if s["falante"] == "ALUNO" else "Carlos (cliente)", encoding="utf-8")
            cor = "0xf5b942" if s["falante"] == "ALUNO" else "0x7cc4ff"
            janela = f"enable='between(t,{s['inicio']},{s['fim'] + PAUSA - 0.05})'"
            filtros.append(f"drawtext={fonte_opt}textfile='{_esc(rotulo)}':expansion=none:fontcolor={cor}:fontsize=34:x=80:y=220:{janela}")
            filtros.append(f"drawtext={fonte_opt}textfile='{_esc(nome)}':expansion=none:fontcolor=white:fontsize=36:line_spacing=14:x=80:y=290:{janela}")
        script = pasta / "filtro.txt"
        script.write_text(",".join(filtros), encoding="utf-8")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=0x151a24:s=1280x720:d={duracao}:r=24",
            "-f", "lavfi", "-t", str(duracao), "-i", "anullsrc=r=48000:cl=stereo",
            "-filter_script:v", str(script),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-shortest", "-movflags", "+faststart", str(destino),
        ], check=True)


def main() -> None:
    segmentos = montar_transcricao()
    json_destino = PASTA / "call-exemplo.transcricao.json"
    json_destino.write_text(json.dumps({"segmentos": segmentos}, ensure_ascii=False, indent=1), encoding="utf-8")
    video_destino = PASTA / "call-exemplo.mp4"
    gerar_video(segmentos, video_destino)
    print(f"Gerado: {video_destino} ({segmentos[-1]['fim']:.0f} s) e {json_destino}")


if __name__ == "__main__":
    main()
