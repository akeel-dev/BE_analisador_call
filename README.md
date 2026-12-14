# Call Review — protótipo

A IA avalia a gravação da call do aluno contra o framework de vendas, aponta em que minuto ele fugiu do
framework e monta um vídeo curto só com esses trechos. O mentor confirma, discorda ou corrige cada ponto,
marca o que a IA deixou passar e publica nota e feedback. O aluno vê só o que o mentor publicou.
Cada correção do mentor vira exemplo para as próximas avaliações.

O desenho completo está no documento "Call Review com IA — desenho da solução".

## Rodar em localhost (5 minutos, sem GPU e sem chave de API)

Precisa de Python 3.11+, Node 20+ e ffmpeg.

```bash
# 1. API (terminal 1)
cd api
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 2. Páginas (terminal 2)
cd web
npm install
npm run dev
```

Abra http://localhost:5173 e siga o fluxo:

1. **Enviar call** — envie `amostras/call-exemplo.mp4` e, em "Modo de demonstração", o arquivo
   `amostras/call-exemplo.transcricao.json`.
2. **Mentor** — preencha seu nome no topo, abra a call. Em poucos segundos aparecem os desvios.
   Revise cada um (Concordo / Discordo / É outra coisa). Posicione o vídeo em 0:30 e use
   **Marcar erro aqui**: a call de exemplo tem um erro que as regras de demonstração não pegam
   (a aluna nunca pergunta o impacto do problema). Depois, publique nota e feedback.
3. **Aluno** — escolha "Marina Souza": nota, feedback, os pontos confirmados e o vídeo com os trechos.

Para gerar a amostra de novo: `python amostras/gerar_amostra.py`.

## Modos

Tudo é configurado em `api/.env` (modelo em `api/.env.example`).

| Etapa | Demonstração (padrão) | Real |
| --- | --- | --- |
| Transcrição | `TRANSCRICAO=fixture`: usa o JSON enviado junto | `parakeet` (Parakeet TDT 0.6B v3) ou `faster_whisper` |
| Quem fala | vem no JSON | `DIARIZACAO=true` + `HF_TOKEN` (pyannote) |
| Avaliação | `AVALIADOR=demo`: regras por palavra-chave, sem LLM | `openrouter` + `OPENROUTER_API_KEY` |
| Orquestração | a própria API roda as etapas | `N8N_WEBHOOK_URL` aponta para o n8n |

O modo de demonstração existe para testar o fluxo e as telas. As regras dele não avaliam calls reais.

### Ligando a avaliação real

```bash
# api/.env
AVALIADOR=openrouter
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODELO=anthropic/claude-sonnet-4.5   # escolha pela calibração (ver abaixo)
```

O prompt leva a rubrica, até 5 casos revisados parecidos com a call e a transcrição com minutos.
O modelo devolve cada desvio com o trecho citado; **o minuto nunca vem do modelo**: o código procura
o trecho na transcrição e pega o tempo de lá. Trecho não encontrado = desvio descartado
(a tela do mentor mostra quantos foram descartados).

`OPENROUTER_SEM_RETENCAO=true` (padrão) pede ao OpenRouter só provedores que não guardam os dados.

### Ligando a transcrição real

```bash
pip install "nemo_toolkit[asr]"       # Parakeet; ou: pip install faster-whisper
pip install pyannote.audio            # separação de falantes
# api/.env
TRANSCRICAO=parakeet                  # ou faster_whisper
DIARIZACAO=true
HF_TOKEN=hf_...                       # aceite antes os termos de pyannote/speaker-diarization-community-1
```

Antes de escolher, teste os dois em 5 calls reais: o Parakeet v3 foi treinado com português europeu.
Sem diarização, todas as falas saem como `FALANTE_0` e a IA não distingue aluno de cliente.

## A rubrica

`rubrica/v1.md` é um **modelo genérico** para os mentores substituírem pelo framework do treinamento.
Formato: um título `## Etapa: <nome>` por etapa, com objetivo, o que é obrigatório e os erros com
gravidade. Para mudar a rubrica, crie `v2.md` (a de maior número é a ativa). Alterar uma versão já
usada é bloqueado, para que as avaliações antigas continuem comparáveis.

## Como a IA melhora

Cada clique do mentor grava uma linha na tabela `revisao`:

| Veredito | Significa | Efeito na próxima avaliação |
| --- | --- | --- |
| concordo | a IA acertou | exemplo de desvio confirmado |
| discordo | alarme falso (motivo obrigatório) | exemplo de "isto não é desvio" |
| outra_coisa | etapa ou gravidade errada | exemplo de classificação correta |
| faltou | erro que a IA não viu | exemplo de "procure isto" |

Antes de avaliar, a API busca os casos mais parecidos com a call nova (TF-IDF, em `pipeline/memoria.py`)
e coloca no prompt. Com muitos casos, troque por embeddings no Postgres com pgvector.

**Conjunto de teste.** Marque 15 a 20 calls já revisadas como "Conjunto de teste" na tela do mentor.
Elas nunca viram exemplo. `POST /api/holdout/rodar` reavalia todas com a configuração atual e compara
com o gabarito dos mentores: rode sempre que mudar rubrica, modelo ou prompt (o fluxo do n8n faz isso
todo mês). O que o aluno já recebeu não muda com essas reavaliações.

**Métricas** (`GET /api/metricas`, resumidas no topo da tela do mentor):
cobertura (dos erros reais, quantos a IA viu), precisão (dos apontados, quantos eram erros),
as duas por etapa, e tempo do mentor por call.

## n8n

Com `N8N_WEBHOOK_URL` preenchido, o envio dispara o webhook em vez de rodar direto.
Importe `n8n/call-review.json` (Workflows → Import from file). Ele tem dois fluxos:

- **Nova call** (webhook `POST /webhook/call-review`): transcrever → avaliar → montar vídeo → avisar
  o mentor. Cada etapa chama `POST /api/calls/{id}/etapas/{etapa}` e só segue quando a anterior termina.
- **Todo dia 1, 8h**: reavalia o conjunto de teste e manda o relatório.

Ative o workflow depois de importar: o endereço `/webhook/call-review` só responde com ele ativo
(enquanto testa no editor, o n8n usa `/webhook-test/call-review`).
Os dois nós de aviso (Slack) vêm desativados: troque a URL ou o nó (WhatsApp, e-mail) e ative.
Com o n8n em Docker, use `API_URL_PUBLICA=http://host.docker.internal:8000` no `.env` da API.

```bash
docker run -it --rm -p 5678:5678 --add-host=host.docker.internal:host-gateway n8nio/n8n
# api/.env
N8N_WEBHOOK_URL=http://localhost:5678/webhook/call-review
API_URL_PUBLICA=http://host.docker.internal:8000
```

Se o n8n não responder, a API processa direto e registra um aviso no log.

## API

Documentação interativa: http://localhost:8000/docs

| Rota | Quem usa | O que faz |
| --- | --- | --- |
| `POST /api/calls` | aluno | envia vídeo (+ JSON de transcrição no modo demonstração) |
| `GET /api/calls`, `GET /api/calls/{id}` | mentor | lista e detalhe (transcrição, avaliação, revisões) |
| `POST /api/calls/{id}/etapas/{transcrever,avaliar,montar}` | n8n | roda uma etapa e espera terminar |
| `POST /api/calls/{id}/processar` | mentor | reavalia com a base de casos atual |
| `POST /api/desvios/{id}/revisao` | mentor | concordo / discordo / outra_coisa |
| `POST /api/calls/{id}/faltou` | mentor | erro que a IA não viu, no minuto indicado |
| `DELETE /api/revisoes/{id}` | mentor | desfaz uma revisão |
| `POST /api/calls/{id}/publicar` | mentor | nota + feedback; exige todos os desvios revisados |
| `GET /api/aluno/{nome}/calls` | aluno | só o que foi publicado, sem a leitura da IA |
| `PATCH /api/calls/{id}` | mentor | marca/desmarca conjunto de teste |
| `GET /api/metricas`, `POST /api/holdout/rodar` | mentor, n8n | qualidade da IA |

## Estrutura

```
api/app/
  main.py                 rotas
  db.py                   tabelas (aluno, call, transcricao, rubrica, avaliacao, desvio, revisao)
  rubrica.py              leitura e versionamento da rubrica
  metricas.py             cobertura, precisão, conjunto de teste
  pipeline/
    audio.py              extrai o áudio (ffmpeg)
    transcricao.py        fixture | Parakeet | faster-whisper, + pyannote
    avaliacao.py          OpenRouter | regras de demonstração
    memoria.py            busca de casos revisados parecidos
    verificacao.py        localiza o trecho citado e pega o minuto real
    video.py              cortes, cartões e montagem (ffmpeg)
    orquestrador.py       junta as etapas
api/tests/                testes (pytest): verificação e fluxo completo pela API
web/                      páginas em TypeScript (Vite): enviar, mentor, aluno
rubrica/v1.md             rubrica modelo
amostras/                 call de exemplo + gerador
n8n/call-review.json      fluxos para importar no n8n
dados/                    vídeos e banco SQLite (fora do git)
```

## Testes

```bash
cd api && pytest
```

Cobrem a verificação de trechos e o fluxo inteiro pela API no modo de demonstração: envio, avaliação,
revisão, "faltou", publicação, visão do aluno, métricas, uso dos casos no prompt e conjunto de teste.

Teste no navegador (com API e páginas rodando): `python e2e/fluxo_navegador.py` faz o fluxo das três
páginas como um usuário e salva prints em `e2e/prints/`. Precisa de `pip install playwright` e
`playwright install chromium`.

## Teste local com Claude, sinais de voz e o n8n da empresa (Mac, só CPU)

Configuração usada no primeiro teste real (`api/.env`, fora do git):

```bash
TRANSCRICAO=mlx_whisper        # Whisper large-v3-turbo na GPU do M4 (~5x tempo real); faster_whisper na CPU é ~0,6x
DIARIZACAO=false               # o Claude separa VENDEDOR (o aluno) e CLIENTE pelo contexto
AVALIADOR=claude_cli           # `claude -p` do Claude Code logado nesta máquina (sua assinatura)
CLAUDE_MODELO=sonnet
N8N_WEBHOOK_URL=https://<seu-n8n>/webhook/call-review-teste
API_URL_PUBLICA=https://<endereço do túnel>
API_TOKEN=<openssl rand -hex 24>
```

O que entra nesse modo:

- **Revisão e quem fala.** Sem diarização, todas as falas saem como `FALANTE_0`. Antes de avaliar, uma chamada ao
  Claude (`avaliacao.revisar_transcricao`) rotula cada trecho como `VENDEDOR` ou `CLIENTE` e corrige só palavras
  claramente mal ouvidas (o original fica em `texto_asr`; vícios e erros de fala do aluno não são tocados). O Whisper abre um trecho novo a cada frase,
  para a troca de falante não cair no meio de um.
- **Sinais da voz** (`pipeline/voz.py`, Praat via `praat-parselmouth`, CPU): ritmo (palavras/min), pausas longas,
  tom médio e variação do tom, volume, vícios de linguagem e entradas sem pausa depois do outro falante. Cada
  medida é comparada com a média de quem fala na própria call; só o que foge vai para o prompt, como
  `{voz: ritmo +45% da média; vícios: ne, tipo (4x)}`. O Claude usa isso na etapa "Comunicação e emoção" da
  `rubrica/v2.md` (lista provisória, para os mentores ajustarem).
- **n8n pela internet.** O n8n da empresa chama a API do Mac por um túnel temporário da Cloudflare:

  ```bash
  cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000   # copie o https://….trycloudflare.com
  ```

  Com `API_TOKEN` definido, todo pedido que não venha de localhost precisa do cabeçalho `X-Api-Token`
  (as páginas locais continuam sem senha). Como o túnel corta respostas que passam de 100 s, o fluxo
  `n8n/call-review-teste.json` dispara cada etapa com `?aguardar=false` (202 na hora) e consulta a call a cada
  15 s até o status mudar. Para gerar o fluxo com a credencial Header Auth do seu n8n:
  `python n8n/gerar_fluxo_teste.py <id da credencial>`.

Requisitos extras no macOS: `brew install ffmpeg-full` (o `ffmpeg` comum do Homebrew vem sem o filtro `drawtext`,
usado nos cartões do vídeo) e a API rodando com ele no PATH:

```bash
cd api && PATH=/opt/homebrew/opt/ffmpeg-full/bin:$PATH .venv/bin/uvicorn app.main:app --port 8000
```

## O que ainda não foi testado

Este protótipo foi construído e testado sem GPU, sem chave de API e sem n8n. Por isso, estes caminhos
estão escritos mas **não foram executados**: transcrição com Parakeet e faster-whisper, diarização com
pyannote, chamada ao OpenRouter e a importação do fluxo no n8n. São os primeiros a validar.

## Próximos passos

- Substituir `rubrica/v1.md` pelo framework dos mentores e separar as 20 calls de calibração.
- Ligar a transcrição real e comparar Parakeet × Whisper em calls reais.
- Ligar o OpenRouter, rodar as 20 calls e ajustar rubrica e prompt até ~70% de cobertura.
- Login de aluno e mentor (hoje o nome é digitado; não use com dados reais assim).
- Postgres + pgvector e armazenamento de vídeo em S3 para produção.
- Cartões do vídeo com HyperFrames.
