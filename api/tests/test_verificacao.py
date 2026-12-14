from app.pipeline.texto import completar_palavras, normalizar
from app.pipeline.verificacao import localizar_trecho, trecho_no_tempo

SEGMENTOS = completar_palavras([
    {"inicio": 0.0, "fim": 4.0, "falante": "ALUNO", "texto": "Oi Carlos, tudo bem? Aqui é a Marina."},
    {"inicio": 5.0, "fim": 9.0, "falante": "CLIENTE", "texto": "Tudo certo, pode falar."},
    {"inicio": 10.0, "fim": 18.0, "falante": "ALUNO",
     "texto": "Então, o nosso produto faz exatamente isso, ele organiza toda a agenda num lugar só."},
])


def test_normalizar_tira_acento_e_pontuacao():
    assert normalizar("Então, é ISSO!") == "entao e isso"


def test_trecho_exato_usa_o_tempo_da_transcricao():
    local = localizar_trecho(SEGMENTOS, "o nosso produto faz exatamente isso")
    assert local is not None
    assert local.similaridade == 1.0
    assert local.falante == "ALUNO"
    assert 10.0 <= local.inicio < local.fim <= 18.0
    assert local.trecho.startswith("o nosso produto")


def test_trecho_com_pequena_diferenca_e_aceito():
    # o modelo trocou "faz" por "resolve" e tirou a vírgula
    local = localizar_trecho(SEGMENTOS, "Então o nosso produto resolve exatamente isso ele organiza toda a agenda")
    assert local is not None
    assert local.similaridade >= 0.8
    assert local.inicio >= 10.0


def test_trecho_inventado_e_descartado():
    assert localizar_trecho(SEGMENTOS, "o senhor tem interesse em contratar o plano anual hoje") is None


def test_trecho_curto_demais_e_descartado():
    assert localizar_trecho(SEGMENTOS, "isso") is None


def test_trecho_no_tempo_pega_o_segmento_falado():
    assert trecho_no_tempo(SEGMENTOS, 12.0)["id"] == 2
    assert trecho_no_tempo(SEGMENTOS, 9.5)["id"] == 1  # na pausa: o segmento anterior
