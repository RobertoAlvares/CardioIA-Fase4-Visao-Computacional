"""Assistente Cardiológico Virtual — protótipo web (Flask).

Envie a imagem de um laudo de ECG de 12 derivações e veja a classe prevista, a probabilidade
de cada classe e o mapa Grad-CAM. A imagem não é armazenada (upload grande pode passar por arquivo temporário, apagado ao fim da requisição).

Uso:
    set CARDIOIA_MODELO=caminho/resnet18_app.pt   (gerado pelo notebook, seção 11)
    set CARDIOIA_EXEMPLOS=pasta/com/jpgs          (opcional: exemplos do conjunto de teste)
    python src/fase4/app/app.py                   -> http://127.0.0.1:5000
"""
import base64
import io
import os
import threading
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, abort, render_template_string, request
from PIL import Image, UnidentifiedImageError

from ecg import Classificador

MODELO = Path(os.environ.get("CARDIOIA_MODELO", Path.home() / ".cardioia-ecg/saida/resnet18_app.pt"))
EXEMPLOS = Path(os.environ.get("CARDIOIA_EXEMPLOS", Path.home() / ".cardioia-ecg/exemplos_teste"))
LIMIAR_CONFIANCA = 0.60
TRAVA = threading.Lock()  # Grad-CAM usa hooks no modelo compartilhado e o pyplot não é thread-safe
MAX_MB = 10

clf = Classificador(MODELO)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

ORIENTACAO = {
    "MI": "Padrão compatível com infarto agudo: em contexto real, é prioridade máxima de leitura médica.",
    "PMI": "Padrão compatível com infarto prévio (cicatriz): comparar com exames anteriores.",
    "HB": "Padrão compatível com batimento anormal: avaliar ritmo e condução.",
    "Normal": "Sem padrão das classes de alteração vistas no treino. Não exclui doença.",
}

PAGINA = """<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CardioIA · Assistente de ECG</title>
<style>
body{font-family:'Segoe UI',Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 18px;color:#1d2430;background:#f6f8fb}
h1{color:#8b1e2d;margin:0 0 4px}.sub{color:#555;margin:0 0 18px}
.card{background:#fff;border:1px solid #dde3ea;border-radius:10px;padding:18px 22px;margin:14px 0}
.aviso{background:#fff6e5;border-left:5px solid #d08a00;padding:10px 14px;border-radius:6px;font-size:14px}
.alerta{background:#fdecec;border-left:5px solid #b3261e;padding:10px 14px;border-radius:6px;font-weight:600}
.res h2{margin:0 0 6px}.barra{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:15px}
.barra span:first-child{width:240px}.trilho{flex:1;background:#eef1f5;border-radius:4px;height:16px}
.enchimento{height:16px;border-radius:4px;background:#2b6cb0}.top .enchimento{background:#8b1e2d}
img.ecg{width:100%;border:1px solid #dde3ea;border-radius:6px}
button{background:#8b1e2d;color:#fff;border:0;border-radius:6px;padding:9px 18px;font-size:15px;cursor:pointer}
.ex a{display:inline-block;margin:4px 6px 0 0;padding:4px 10px;border:1px solid #c9d2dd;border-radius:14px;color:#1d2430;text-decoration:none;font-size:14px}
.erro{background:#fdecec;padding:10px 14px;border-radius:6px}
small{color:#666}
</style></head><body>
<h1>CardioIA · Assistente de ECG</h1>
<p class="sub">Classificação de laudo de ECG de 12 derivações em 4 classes · modelo: <b>{{ nome_modelo }}</b></p>
<div class="aviso">Protótipo acadêmico de apoio à decisão. <b>Não é diagnóstico</b>: todo resultado precisa de leitura médica.
O modelo foi treinado e testado com laudos de um único hospital e de um único modelo de eletrocardiógrafo.</div>

<div class="card">
<form method="post" action="/analisar" enctype="multipart/form-data">
<b>Imagem do laudo (JPG ou PNG, até {{ max_mb }} MB)</b><br><br>
<input type="file" name="ecg" accept="image/*" required> <button type="submit">Analisar</button>
</form>
{% if exemplos %}<div class="ex"><br><small>Ou um exemplo do conjunto de teste (nunca visto no treino):</small><br>
{% for e in exemplos %}<a href="/exemplo/{{ e }}">{{ e }}</a>{% endfor %}</div>{% endif %}
<p><small>A imagem não é armazenada: é analisada e descartada ao fim da requisição. O cabeçalho do laudo (ID, sexo, data) é recortado antes da análise.</small></p>
</div>

{% if erro %}<div class="erro">{{ erro }}</div>{% endif %}

{% if r %}
<div class="card res">
<h2>{{ r.titulo }} <small>({{ r.conf }})</small></h2>
{% if r.baixa %}<p class="alerta">Confiança abaixo de {{ limiar }}: encaminhar para leitura médica prioritária.</p>{% endif %}
{% if not r.achou %}<p class="alerta">Imagem fora do layout do dataset (2213×1572 px): o recorte é aproximado e o resultado, pouco confiável.</p>{% endif %}
<p>{{ r.orientacao }}</p>
{% for b in r.barras %}<div class="barra {% if loop.first %}top{% endif %}"><span>{{ b.nome }}</span>
<div class="trilho"><div class="enchimento" style="width:{{ b.pct }}%"></div></div><span>{{ b.pct }}%</span></div>{% endfor %}
<p><small>Arquivo: {{ r.arquivo }}{% if r.verdadeiro %} · rótulo do dataset: <b>{{ r.verdadeiro }}</b>{% endif %}</small></p>
<img class="ecg" src="data:image/png;base64,{{ r.figura }}" alt="ECG pré-processado com mapa Grad-CAM">
<p><small>Imagem como o modelo a vê (recortada, grade atenuada, 384×224). As cores mostram as regiões que mais pesaram na decisão (Grad-CAM).</small></p>
</div>
{% endif %}
</body></html>"""


def lista_exemplos():
    return sorted(p.name for p in EXEMPLOS.glob("*.jpg"))[:8] if EXEMPLOS.exists() else []


def resultado(img, arquivo, verdadeiro=None):
    with TRAVA:
        return _resultado(img, arquivo, verdadeiro)


def _resultado(img, arquivo, verdadeiro=None):
    proc, mapa, prob, achou = clf.analisar(img)
    ordem, classes = clf.cfg["ordem"], clf.cfg["classes"]
    idx = np.argsort(-prob)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.imshow(proc, cmap="gray"); ax.imshow(mapa, cmap="jet", alpha=0.33); ax.axis("off")
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", dpi=90); plt.close(fig)
    top = ordem[idx[0]]
    return {
        "titulo": classes[top], "conf": f"{prob[idx[0]]:.0%} de probabilidade", "baixa": prob[idx[0]] < LIMIAR_CONFIANCA,
        "achou": achou, "orientacao": ORIENTACAO[top], "arquivo": arquivo,
        "verdadeiro": classes.get(verdadeiro) if verdadeiro else None,
        "barras": [{"nome": classes[ordem[i]], "pct": round(100 * float(prob[i]))} for i in idx],
        "figura": base64.b64encode(buf.getvalue()).decode(),
    }


def pagina(**kw):
    return render_template_string(PAGINA, nome_modelo=clf.nome, max_mb=MAX_MB, exemplos=lista_exemplos(),
                                  limiar=f"{LIMIAR_CONFIANCA:.0%}", **kw)


@app.get("/")
def inicio():
    return pagina()


@app.post("/analisar")
def analisar():
    f = request.files.get("ecg")
    if not f or not f.filename:
        return pagina(erro="Nenhum arquivo enviado."), 400
    try:
        img = Image.open(f.stream); img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return pagina(erro="O arquivo enviado não é uma imagem válida."), 400
    return pagina(r=resultado(img, f.filename))


@app.get("/exemplo/<nome>")
def exemplo(nome):
    if nome not in lista_exemplos():
        abort(404)
    return pagina(r=resultado(Image.open(EXEMPLOS / nome), nome, verdadeiro=nome.split("(")[0]))


@app.errorhandler(413)
def grande_demais(_):
    return pagina(erro=f"Arquivo maior que {MAX_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
