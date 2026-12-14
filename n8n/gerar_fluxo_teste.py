"""Gera n8n/call-review-teste.json: o fluxo "Nova call" para quando a API está atrás de um túnel.

Túneis como o da Cloudflare cortam respostas que passam de 100 s. Por isso cada etapa é disparada com
?aguardar=false (a API responde 202 na hora) e o fluxo consulta GET /api/calls/{id} a cada 15 s até o
status virar o esperado ("transcrita", "avaliada", "pronta") ou "erro".

Uso: python n8n/gerar_fluxo_teste.py <id_da_credencial_header_auth> [nome_da_credencial]
A credencial (tipo Header Auth, cabeçalho X-Api-Token) é criada no n8n antes; o valor é o API_TOKEN da API.
"""

import json
import sys
from pathlib import Path

ESPERA_S = 15
ETAPAS = [("transcrever", "transcrita", "Transcrever"), ("avaliar", "avaliada", "Avaliar"), ("montar", "pronta", "Montar vídeo")]
CALL = "$('Nova call').first().json.body"
AVISO = "Avisar mentor (Slack)"


def _liga(*destinos: str) -> list[dict]:
    return [{"node": d, "type": "main", "index": 0} for d in destinos]


def fluxo(credencial_id: str, credencial_nome: str) -> dict:
    autenticacao = {"authentication": "genericCredentialType", "genericAuthType": "httpHeaderAuth"}
    credenciais = {"httpHeaderAuth": {"id": credencial_id, "name": credencial_nome}}
    nos = [{
        "parameters": {"httpMethod": "POST", "path": "call-review-teste", "responseMode": "onReceived", "options": {}},
        "name": "Nova call", "type": "n8n-nodes-base.webhook", "typeVersion": 2, "position": [0, 0],
        "webhookId": "c0ffee00-0000-4000-8000-0000ca11e5e1",
    }]
    ligacoes = {"Nova call": {"main": [_liga(f"{ETAPAS[0][2]}: iniciar")]}}

    for i, (etapa, esperado, rotulo) in enumerate(ETAPAS):
        x = 240 + i * 1100
        iniciar, esperar, consultar = f"{rotulo}: iniciar", f"{rotulo}: esperar", f"{rotulo}: consultar"
        decidir, falhou = f"{rotulo}: terminou?", f"{rotulo}: falhou"
        seguinte = f"{ETAPAS[i + 1][2]}: iniciar" if i + 1 < len(ETAPAS) else AVISO
        url_call = f"={{{{ {CALL}.api_url }}}}/api/calls/{{{{ {CALL}.call_id }}}}"
        nos += [
            {
                "parameters": {"method": "POST", **autenticacao, "url": f"{url_call}/etapas/{etapa}?aguardar=false",
                               "options": {"timeout": 60000}},
                "name": iniciar, "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2,
                "position": [x, 0], "credentials": credenciais,
            },
            {
                "parameters": {"resume": "timeInterval", "amount": ESPERA_S, "unit": "seconds"},
                "name": esperar, "type": "n8n-nodes-base.wait", "typeVersion": 1.1, "position": [x + 220, 0],
                "webhookId": f"c0ffee00-0000-4000-8000-00000000000{i}",
            },
            {
                "parameters": {**autenticacao, "url": url_call, "options": {"timeout": 60000}},
                "name": consultar, "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2,
                "position": [x + 440, 0], "credentials": credenciais,
            },
            {
                # saída 0 = terminou, 1 = erro, 2 = ainda rodando (volta a esperar)
                "parameters": {
                    "mode": "expression", "numberOutputs": 3,
                    "output": f"={{{{ $json.status === '{esperado}' ? 0 : ($json.status === 'erro' ? 1 : 2) }}}}",
                },
                "name": decidir, "type": "n8n-nodes-base.switch", "typeVersion": 3.2, "position": [x + 660, 0],
            },
            {
                "parameters": {"errorMessage": f"={{{{ 'Etapa {etapa} falhou: ' + $json.erro }}}}"},
                "name": falhou, "type": "n8n-nodes-base.stopAndError", "typeVersion": 1, "position": [x + 880, 220],
            },
        ]
        ligacoes[iniciar] = {"main": [_liga(esperar)]}
        ligacoes[esperar] = {"main": [_liga(consultar)]}
        ligacoes[consultar] = {"main": [_liga(decidir)]}
        ligacoes[decidir] = {"main": [_liga(seguinte), _liga(falhou), _liga(esperar)]}

    nos.append({
        "parameters": {
            "method": "POST", "url": "https://hooks.slack.com/services/TROQUE/PELO/SEU-WEBHOOK",
            "sendBody": True, "specifyBody": "json",
            "jsonBody": "={{ JSON.stringify({ text: `Nova call de ${$json.aluno} pronta para revisão: "
                        "${$json.desvios} desvio(s) apontado(s).` }) }}",
            "options": {},
        },
        "name": AVISO, "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.2,
        "position": [240 + len(ETAPAS) * 1100, 0], "disabled": True,
        "notes": "Troque a URL pelo webhook do Slack (ou troque o nó por WhatsApp/e-mail) e ative.",
    })
    return {
        "name": "Call Review [TESTE]",
        "nodes": nos,
        "connections": ligacoes,
        "settings": {"executionOrder": "v1", "executionTimeout": 7200},
    }


if __name__ == "__main__":
    destino = Path(__file__).with_name("call-review-teste.json")
    nome = sys.argv[2] if len(sys.argv) > 2 else "Call Review API [TESTE]"
    destino.write_text(json.dumps(fluxo(sys.argv[1], nome), ensure_ascii=False, indent=2), encoding="utf-8")
    print(destino)
