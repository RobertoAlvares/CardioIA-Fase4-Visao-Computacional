# %% [markdown]
# # CardioIA · Fase 4 — Assistente Cardiológico Virtual com Visão Computacional
#
# **Roberto Almeida Alvares · RM568265 · 2TIAOR · Grupo 2**
#
# Classificação de laudos de ECG de 12 derivações em 4 classes, com dois modelos:
# uma **CNN simples treinada do zero** e **Transfer Learning com ResNet18** (pré-treinada no ImageNet).
#
# | Seção | Item do enunciado |
# |---|---|
# | 1–2 | Seleção do dataset público e inventário |
# | 3 | Auditoria do dataset: duplicatas, dado pessoal no laudo, atalhos |
# | 4 | **Parte 1** — Pré-processamento: recorte, conversão de formato, redimensionamento, normalização |
# | 5 | **Parte 1** — Conjuntos de treino, validação e teste |
# | 6–7 | **Parte 2** — CNN do zero: treino e avaliação (acurácia, matriz de confusão, precisão, recall, F1) |
# | 7.1 | Experimento: quanto a divisão ingênua (com duplicatas) inflaria o resultado |
# | 8 | **Parte 2** — Transfer Learning (ResNet18): treino e avaliação |
# | 9 | Comparação dos dois modelos |
# | 10 | Onde o modelo olha (Grad-CAM) |
# | 11 | **Protótipo** — Assistente interativo: envie um ECG e veja a classificação |
# | 12 | Limitações |
#
# **Dataset:** *ECG Images dataset of Cardiac Patients* — Ali Haider Khan e Muzammil Hussain,
# Mendeley Data, v2, DOI [10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2),
# licença **CC BY 4.0**. Coletado no Ch. Pervaiz Elahi Institute of Cardiology, Multan, Paquistão.
# **Alterações feitas aqui** (exigência da CC BY): recorte da área do traçado, tons de cinza,
# atenuação da grade milimetrada e redimensionamento.
#
# **Como rodar no Google Colab:** `Ambiente de execução → Executar tudo`. A célula 1 baixa o
# dataset (~200 MB compactado, 615 MB descompactado) direto do Mendeley. GPU acelera, mas não é obrigatória: tudo foi executado localmente
# em CPU (as saídas abaixo vêm dessa execução).

# %%
# 0. Configuração
import os, sys, io, json, time, random, zipfile, hashlib, subprocess
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)

SEMENTE = 42
random.seed(SEMENTE); np.random.seed(SEMENTE); torch.manual_seed(SEMENTE)
torch.use_deterministic_algorithms(True, warn_only=True)
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

EM_COLAB = "google.colab" in sys.modules
BASE = Path("/content/cardioia_ecg") if EM_COLAB else Path(os.environ.get("CARDIOIA_ECG", Path.home() / ".cardioia-ecg"))
SAIDA = Path(os.environ.get("CARDIOIA_SAIDA", BASE / "saida"))
BASE.mkdir(parents=True, exist_ok=True); SAIDA.mkdir(parents=True, exist_ok=True)

# As 4 classes do dataset: prefixo do arquivo -> nome
CLASSES = {
    "Normal": "Normal",
    "MI": "Infarto agudo (MI)",
    "PMI": "Histórico de infarto (PMI)",
    "HB": "Batimento anormal (HB)",
}
ORDEM = list(CLASSES)
print("torch", torch.__version__, "| dispositivo:", DISPOSITIVO, "| dados em", BASE)

# %% [markdown]
# ## 1. Seleção do dataset
#
# **Por que este dataset e não o NIH Chest X-ray sugerido no enunciado:** o CardioIA é um projeto de
# cardiologia, e este mesmo dataset já foi a fonte das imagens na Fase 1 (100 laudos). Ele tem licença
# clara (CC BY 4.0), procedência institucional e tamanho viável (928 imagens, ~615 MB, contra ~45 GB do
# NIH). O download confere o SHA-256 de cada arquivo contra o publicado pelo Mendeley.

# %%
# 1. Download (só se ainda não existir) e conferência de integridade
ZIP_URL = "https://data.mendeley.com/public-api/zip/gwbz3fsgp8/download/2"
META_URL = "https://data.mendeley.com/public-api/datasets/gwbz3fsgp8"
zip_path, meta_path, bruto = BASE / "ecg.zip", BASE / "meta.json", BASE / "bruto"

if not meta_path.exists():
    subprocess.run(["curl", "-s", "-L", "-o", str(meta_path), META_URL], check=True)
if not bruto.exists():
    if not zip_path.exists():
        subprocess.run(["curl", "-s", "-L", "--retry", "3", "-o", str(zip_path), ZIP_URL], check=True)
    bruto.mkdir()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.filename.lower().endswith(".jpg"):
                (bruto / Path(info.filename).name).write_bytes(z.read(info))

meta = json.loads(meta_path.read_text(encoding="utf-8"))
esperado = {f["filename"]: f["content_details"]["sha256_hash"] for f in meta["files"]}
arquivos = sorted(bruto.glob("*.jpg"))
ok = sum(hashlib.sha256(p.read_bytes()).hexdigest() == esperado.get(p.name) for p in arquivos)
print(f"{len(arquivos)} imagens no disco · {ok} com SHA-256 igual ao publicado · {len(esperado)} listadas no Mendeley")
print("Licença:", meta["data_licence"]["short_name"], "·", meta["doi"]["id"])

# %% [markdown]
# ## 2. Inventário

# %%
from PIL import ImageDraw

def tarjar(img):
    """Cobre cabeçalho (ID, sexo, data) e rodapé (data/hora) só para EXIBIR o laudo original nas figuras."""
    im = img.convert("RGB").copy(); w, h = im.size; d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, int(.17 * h)), fill=(40, 40, 40)); d.rectangle((0, int(.955 * h), w, h), fill=(40, 40, 40))
    d.text((20, 20), "cabeçalho com dado pessoal ocultado", fill=(255, 255, 255))
    return im

def classe_do_arquivo(nome):
    return nome.split("(")[0]

inv = pd.DataFrame({"arquivo": [p.name for p in arquivos]})
inv["classe"] = inv["arquivo"].map(classe_do_arquivo)
inv["tamanho"] = [Image.open(p).size for p in arquivos]
contagem = inv["classe"].value_counts().reindex(ORDEM)
display(pd.DataFrame({"imagens": contagem, "%": (100 * contagem / len(inv)).round(1)}).rename(index=CLASSES))
print("Tamanhos de imagem encontrados:", Counter(inv["tamanho"]).most_common(5))

fig, eixos = plt.subplots(1, 4, figsize=(20, 4))
for ax, c in zip(eixos, ORDEM):
    ax.imshow(tarjar(Image.open(bruto / inv[inv.classe == c].arquivo.iloc[0]))); ax.set_title(CLASSES[c]); ax.axis("off")
plt.tight_layout(); plt.savefig(SAIDA / "01_exemplos_brutos.png", dpi=80); plt.show()

# %% [markdown]
# ## 3. Auditoria do dataset — antes de treinar
#
# Três perguntas antes de qualquer modelo:
# 1. **Há imagens duplicadas?** Se a mesma imagem cair no treino e no teste, a acurácia mede memória, não aprendizado.
# 2. **O laudo tem dado pessoal?** O cabeçalho traz ID do paciente, sexo e data/hora do exame.
# 3. **Há atalho para a resposta fora do traçado?** O rodapé imprime a frequência cardíaca; a CNN
#    poderia "ler" o rodapé em vez de olhar a onda.

# %%
# 3.1 Duplicatas exatas: mesmo arquivo (SHA-256 do JPEG) e mesmo conteúdo (SHA-256 dos pixels decodificados)
inv["sha256_arquivo"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in arquivos]
inv["sha256_pixels"] = [hashlib.sha256(np.asarray(Image.open(p).convert("L")).tobytes()).hexdigest() for p in arquivos]
dup = inv.groupby("classe").agg(imagens=("arquivo", "size"), unicas_arquivo=("sha256_arquivo", "nunique"),
                                unicas_pixels=("sha256_pixels", "nunique")).reindex(ORDEM)
dup["cópias por imagem (média)"] = (dup.imagens / dup.unicas_pixels).round(1)
dup.loc["total"] = [len(inv), inv.sha256_arquivo.nunique(), inv.sha256_pixels.nunique(), round(len(inv) / inv.sha256_pixels.nunique(), 1)]
display(dup.rename(index=CLASSES))
rotulo_misto = int((inv.groupby("sha256_pixels").classe.nunique() > 1).sum())
print(f"Imagens idênticas com rótulos diferentes: {rotulo_misto}")
exemplo_grupo = inv[inv.sha256_pixels == inv[inv.classe == "MI"].sha256_pixels.iloc[0]].arquivo.tolist()
print("Exemplo — arquivos com a MESMA imagem:", exemplo_grupo)

# %%
# 3.2 Quase-duplicatas entre as imagens únicas (hash perceptual da área do traçado)
def dhash(img, lado=16):
    g = np.asarray(img.convert("L").resize((lado + 1, lado), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()

unicas = inv.drop_duplicates("sha256_pixels").reset_index(drop=True)
H = np.stack([dhash(Image.open(bruto / a).crop((70, 280, 2140, 1500))) for a in unicas.arquivo])
dist = (H[:, None, :] != H[None, :, :]).sum(-1)
np.fill_diagonal(dist, 999)
LIMIAR_QUASE = 6  # de 256 bits
quase = [(unicas.arquivo[i], unicas.arquivo[j], int(dist[i, j])) for i, j in zip(*np.where(np.triu(dist <= LIMIAR_QUASE, 1)))]
print(f"Pares de quase-duplicatas entre imagens únicas (≤ {LIMIAR_QUASE}/256 bits): {len(quase)}")
print(f"Distância mínima entre duas imagens únicas: {dist.min()} bits (mediana {int(np.median(dist[dist < 999]))})")

# %% [markdown]
# **Leitura da auditoria.** O dataset publicado tem **928 arquivos, mas só as imagens únicas da tabela acima**:
# na classe *Infarto agudo (MI)* cada laudo aparece várias vezes, em arquivos byte a byte iguais.
# Se a divisão fosse feita por arquivo, a maior parte dos laudos de MI do teste teria cópia idêntica no treino, e a
# acurácia mediria memória. **Decisão:** deduplicar antes de dividir (uma cópia de cada imagem) e compensar o
# desbalanceamento que sobra com pesos por classe na função de perda. A seção 7.1 mede o tamanho do erro que
# a divisão ingênua produziria.

# %% [markdown]
# ## 4. Pré-processamento (Parte 1)
#
# | Etapa | O que faz | Por quê |
# |---|---|---|
# | 4.1 Recorte | corta só a área do traçado, com coordenadas fixas calibradas no layout do laudo (as 928 imagens têm 2213×1572 e o mesmo layout de impressão, seção 2) | tira **ID, sexo e data** do paciente (LGPD: minimização) e o **texto do rodapé** (frequência cardíaca), que seria atalho para a resposta |
# | 4.2 Tons de cinza | RGB → 1 canal | a cor não carrega informação clínica; o traço é preto |
# | 4.3 Atenuação da grade | limiar: o que não é traço escuro vira fundo branco (a grade milimetrada some; o pontilhado fino mais escuro permanece) | a grade milimetrada é igual em todas as classes: é ruído para a CNN |
# | 4.4 Redimensionamento | área do traçado (~2068×1199) → **384×224** (largura×altura), interpolação por área | mantém a proporção do traçado (~1,7) e cabe em CPU |
# | 4.5 Conversão de formato | JPEG → **PNG** em cache (sem perda) e depois tensor `float32` | o JPEG tem artefato de compressão; o PNG não acrescenta nenhum |
# | 4.6 Normalização | pixel/255 → [0,1], depois média e desvio do **treino** | a média vem só do treino para não vazar informação do teste |

# %%
ALTURA, LARGURA = 224, 384
LIMIAR_TRACO = 140   # tons de cinza abaixo disso são traço

LAYOUT = (2213, 1572)  # tamanho de todas as imagens do dataset

def caixa_da_grade(rgb):
    """Área do traçado: abaixo do cabeçalho (ID, sexo, data) e acima do rodapé (frequência, data/hora).
    Coordenadas proporcionais, calibradas no layout do dataset. Devolve também se o layout é o conhecido."""
    w, h = rgb.size
    return int(.03 * w), int(.18 * h), int(.97 * w), int(.95 * h), (w, h) == LAYOUT

def preprocessar(caminho_ou_img):
    img = Image.open(caminho_ou_img) if not isinstance(caminho_ou_img, Image.Image) else caminho_ou_img
    rgb = img.convert("RGB")
    x0, y0, x1, y1, achou = caixa_da_grade(rgb)
    m = 6  # margem para não pegar a própria moldura
    recorte = rgb.crop((x0 + m, y0 + m, x1 - m, y1 - m))
    cinza = np.asarray(recorte.convert("L"))
    sem_grade = np.where(cinza < LIMIAR_TRACO, cinza, 255).astype(np.uint8)
    final = Image.fromarray(sem_grade).resize((LARGURA, ALTURA), Image.BOX)
    return final, (x0, y0, x1, y1, achou)

# Demonstração das etapas em um exemplo
ex = bruto / inv.arquivo.iloc[0]
rgb = Image.open(ex).convert("RGB"); x0, y0, x1, y1, _ = caixa_da_grade(rgb)
rec = rgb.crop((x0 + 6, y0 + 6, x1 - 6, y1 - 6)); cz = rec.convert("L")
sg = Image.fromarray(np.where(np.asarray(cz) < LIMIAR_TRACO, np.asarray(cz), 255).astype(np.uint8))
fin, _ = preprocessar(ex)
fig, eixos = plt.subplots(1, 4, figsize=(22, 4))
for ax, im, t in zip(eixos, [tarjar(rgb), cz, sg, fin], ["original (cabeçalho e rodapé tarjados)", "4.1–4.2 recorte + cinza",
                                                  "4.3 grade atenuada", f"4.4 {LARGURA}×{ALTURA} (largura×altura)"]):
    ax.imshow(im, cmap="gray"); ax.set_title(t); ax.axis("off")
plt.tight_layout(); plt.savefig(SAIDA / "02_etapas_preprocessamento.png", dpi=80); plt.show()

# %%
# Aplica a todas as imagens e grava o cache PNG (conversão de formato)
cache = BASE / f"png_{ALTURA}x{LARGURA}"
cache.mkdir(exist_ok=True)
caixas = []
for a in inv.arquivo:
    destino = cache / (Path(a).stem + ".png")
    img, caixa = preprocessar(bruto / a)
    if not destino.exists():
        img.save(destino)
    caixas.append(caixa)
inv["caixa"] = caixas
inv["grade_detectada"] = [c[4] for c in caixas]
larg = np.array([c[2] - c[0] for c in caixas]); alt = np.array([c[3] - c[1] for c in caixas])
print(f"Imagens no layout padrão {LAYOUT[0]}×{LAYOUT[1]}: {inv.grade_detectada.sum()} de {len(inv)}")
print(f"Área do traçado: largura {np.median(larg):.0f} px (mín {larg.min()}, máx {larg.max()}), "
      f"altura {np.median(alt):.0f} px (mín {alt.min()}, máx {alt.max()})")
print(f"Cache PNG: {len(list(cache.glob('*.png')))} arquivos em {cache}")

fig, eixos = plt.subplots(1, 4, figsize=(22, 3.2))
for ax, c in zip(eixos, ORDEM):
    ax.imshow(Image.open(cache / (Path(inv[inv.classe == c].arquivo.iloc[0]).stem + ".png")), cmap="gray")
    ax.set_title(CLASSES[c]); ax.axis("off")
plt.tight_layout(); plt.savefig(SAIDA / "03_exemplos_preprocessados.png", dpi=80); plt.show()

# %% [markdown]
# ## 5. Conjuntos de treino, validação e teste (Parte 1)
#
# Sobre as **imagens únicas**: **70% treino · 15% validação · 15% teste**, estratificado por classe, semente 42.
# Quase-duplicatas (se houver) vão juntas para o mesmo conjunto. A validação escolhe a época (parada
# antecipada); o teste é usado **uma vez**, no fim.

# %%
base = inv.drop_duplicates("sha256_pixels").copy()
# quase-duplicatas viram um grupo só
grupo = {a: a for a in base.arquivo}
def raiz(a):
    while grupo[a] != a:
        a = grupo[a]
    return a
for a, b, _ in quase:
    grupo[raiz(a)] = raiz(b)
base["grupo"] = base.arquivo.map(raiz)
gr = base.groupby("grupo").classe.agg(lambda s: s.mode()[0]).reset_index()
g_treino, g_resto = train_test_split(gr, test_size=0.30, stratify=gr.classe, random_state=SEMENTE)
g_val, g_teste = train_test_split(g_resto, test_size=0.50, stratify=g_resto.classe, random_state=SEMENTE)
mapa = {**{g: "treino" for g in g_treino.grupo}, **{g: "validacao" for g in g_val.grupo}, **{g: "teste" for g in g_teste.grupo}}
base["conjunto"] = base.grupo.map(mapa)
inv["conjunto"] = inv.sha256_pixels.map(base.set_index("sha256_pixels").conjunto)
inv["usada"] = inv.index.isin(base.index)
tab = pd.crosstab(base.classe, base.conjunto).reindex(ORDEM)[["treino", "validacao", "teste"]]
tab.loc["total"] = tab.sum()
display(tab.rename(index=CLASSES))
inv[["arquivo", "classe", "sha256_pixels", "usada", "conjunto"]].to_csv(SAIDA / "divisao_conjuntos.csv", index=False)

# Pesos por classe (inverso da frequência no treino): o erro em MI, a classe menor, pesa mais
freq = base[base.conjunto == "treino"].classe.value_counts().reindex(ORDEM)
PESOS = torch.tensor((freq.sum() / (len(ORDEM) * freq)).values, dtype=torch.float32)
print("Pesos por classe na perda:", dict(zip(ORDEM, PESOS.numpy().round(2))))

# Normalização: média e desvio calculados SÓ no treino
treino_px = np.stack([np.asarray(Image.open(cache / (Path(a).stem + ".png")), dtype=np.float32) / 255
                      for a in base[base.conjunto == "treino"].arquivo])
MEDIA, DESVIO = float(treino_px.mean()), float(treino_px.std())
del treino_px
print(f"Normalização (treino): média {MEDIA:.4f} · desvio {DESVIO:.4f}")

# %%
IDX = {c: i for i, c in enumerate(ORDEM)}

class ECGDataset(Dataset):
    def __init__(self, df, aumentar=False, canais=1):
        self.arqs = [cache / (Path(a).stem + ".png") for a in df.arquivo]
        self.y = [IDX[c] for c in df.classe]
        self.canais = canais
        # Aumento leve só no treino: deslocamento e escala pequenos.
        # Sem espelhar nem girar: um ECG espelhado é outro traçado (inverte o eixo do tempo / a polaridade).
        self.aumento = transforms.RandomAffine(degrees=0, translate=(0.02, 0.03), scale=(0.97, 1.03), fill=1.0) if aumentar else None
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = torch.from_numpy(np.asarray(Image.open(self.arqs[i]), dtype=np.float32) / 255).unsqueeze(0)
        if self.aumento is not None:
            x = self.aumento(x)
        x = (x - MEDIA) / DESVIO
        if self.canais == 3:
            x = x.repeat(3, 1, 1)
        return x, self.y[i]

def carregadores(canais, df=None, lote=16):
    df = base if df is None else df
    g = torch.Generator().manual_seed(SEMENTE)
    return (DataLoader(ECGDataset(df[df.conjunto == "treino"], True, canais), lote, shuffle=True, generator=g),
            DataLoader(ECGDataset(df[df.conjunto == "validacao"], False, canais), lote),
            DataLoader(ECGDataset(df[df.conjunto == "teste"], False, canais), lote))

# %% [markdown]
# ## 6. CNN simples, treinada do zero (Parte 2)
#
# Quatro blocos convolução → normalização em lote → ReLU → *max pooling*, seguidos de *global average
# pooling*, *dropout* e uma camada linear. Pequena de propósito: com 343 imagens de treino, uma rede
# grande decoraria o conjunto.

# %%
class CNNSimples(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        def bloco(e, s):
            return nn.Sequential(nn.Conv2d(e, s, 3, padding=1), nn.BatchNorm2d(s), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(bloco(1, 16), bloco(16, 32), bloco(32, 64), bloco(64, 128))
        self.classificador = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))
    def forward(self, x):
        return self.classificador(self.features(x))

def avaliar(modelo, carregador):
    modelo.eval(); ys, ps, probs = [], [], []
    with torch.no_grad():
        for x, y in carregador:
            p = F.softmax(modelo(x.to(DISPOSITIVO)), 1).cpu()
            ys += list(y.numpy()); ps += list(p.argmax(1).numpy()); probs.append(p)
    return np.array(ys), np.array(ps), torch.cat(probs).numpy()

def treinar(modelo, tr, va, epocas, lr, nome, paciencia=6, params=None, pesos=None):
    modelo.to(DISPOSITIVO)
    otim = torch.optim.AdamW(params if params is not None else modelo.parameters(), lr=lr, weight_decay=1e-4)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=epocas)
    hist, melhor, sem_melhora = [], -1, 0
    for ep in range(1, epocas + 1):
        t0 = time.time(); modelo.train(); perda_tot, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(DISPOSITIVO), y.to(DISPOSITIVO)
            otim.zero_grad(); perda = F.cross_entropy(modelo(x), y, weight=pesos); perda.backward(); otim.step()
            perda_tot += perda.item() * len(y); n += len(y)
        agenda.step()
        yv, pv, _ = avaliar(modelo, va)
        f1v = precision_recall_fscore_support(yv, pv, average="macro", zero_division=0)[2]
        hist.append({"época": ep, "perda_treino": perda_tot / n, "acc_val": accuracy_score(yv, pv), "f1_val": f1v})
        print(f"[{nome}] época {ep:2d} · perda {perda_tot / n:.3f} · val acc {hist[-1]['acc_val']:.3f} · val F1 {f1v:.3f} · {time.time() - t0:.0f}s")
        if f1v > melhor:
            melhor, sem_melhora = f1v, 0
            torch.save(modelo.state_dict(), SAIDA / f"{nome}.pt")
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                print(f"[{nome}] parada antecipada: {paciencia} épocas sem melhorar o F1 de validação"); break
    modelo.load_state_dict(torch.load(SAIDA / f"{nome}.pt", map_location=DISPOSITIVO))
    return pd.DataFrame(hist)

tr1, va1, te1 = carregadores(canais=1)
cnn = CNNSimples()
print(f"Parâmetros treináveis: {sum(p.numel() for p in cnn.parameters()):,}".replace(",", "."))
t0 = time.time()
hist_cnn = treinar(cnn, tr1, va1, epocas=30, lr=2e-3, nome="cnn_do_zero", pesos=PESOS)
tempo_cnn = time.time() - t0

# %% [markdown]
# ## 7. Avaliação da CNN do zero (teste, usado uma vez)

# %%
NOMES = [CLASSES[c] for c in ORDEM]

def relatorio(nome, modelo, te, hist):
    y, p, prob = avaliar(modelo, te)
    acc = accuracy_score(y, p)
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    print(f"=== {nome} · teste ({len(y)} imagens) ===")
    print(classification_report(y, p, target_names=NOMES, digits=3, zero_division=0))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5))
    a1.plot(hist["época"], hist["perda_treino"], label="perda (treino)")
    a1b = a1.twinx(); a1b.plot(hist["época"], hist["f1_val"], "g-", label="F1 macro (validação)"); a1b.set_ylim(0, 1)
    a1.set_xlabel("época"); a1.set_title(f"{nome}: curva de treino"); a1.legend(loc="upper left"); a1b.legend(loc="upper right")
    ConfusionMatrixDisplay(confusion_matrix(y, p, labels=range(4)), display_labels=[c for c in ORDEM]).plot(ax=a2, cmap="Blues", colorbar=False)
    a2.set_title(f"{nome}: matriz de confusão (teste)")
    plt.tight_layout(); plt.savefig(SAIDA / f"metricas_{nome.replace(' ', '_')}.png", dpi=90); plt.show()
    return {"modelo": nome, "acurácia": acc, "precisão (macro)": pr, "recall (macro)": rc, "F1 (macro)": f1,
            "y": y, "p": p, "prob": prob}

res_cnn = relatorio("CNN do zero", cnn, te1, hist_cnn)
res_cnn["tempo de treino (s)"] = tempo_cnn

# %% [markdown]
# ### 7.1 E se não tivéssemos deduplicado? (experimento de vazamento)
#
# Mesma arquitetura de CNN (aqui com 15 épocas, paciência 5 e sem pesos por classe), mas com a divisão **ingênua**: 70/15/15 por **arquivo**, sobre os 928
# arquivos, sem olhar duplicatas. Os dois testes têm imagens diferentes, então a comparação direta entre eles é
# só indicativa. A medida que isola o efeito é outra: o **mesmo** modelo ingênuo nas imagens de teste que têm
# cópia no treino contra as que não têm.

# %%
ing = inv.copy()
i_treino, i_resto = train_test_split(ing, test_size=0.30, stratify=ing.classe, random_state=SEMENTE)
i_val, i_teste = train_test_split(i_resto, test_size=0.50, stratify=i_resto.classe, random_state=SEMENTE)
ing["conjunto"] = "treino"; ing.loc[i_val.index, "conjunto"] = "validacao"; ing.loc[i_teste.index, "conjunto"] = "teste"
vazou = ing[ing.conjunto == "teste"].sha256_pixels.isin(ing[ing.conjunto == "treino"].sha256_pixels)
print(f"Divisão ingênua: {vazou.sum()} de {len(vazou)} imagens de teste ({vazou.mean():.0%}) têm cópia idêntica no treino")
print(ing[ing.conjunto == "teste"].assign(vazou=vazou.values).groupby("classe").vazou.mean().reindex(ORDEM).rename(index=CLASSES).map("{:.0%}".format).to_string())
tr_i, va_i, te_i = carregadores(canais=1, df=ing)
torch.manual_seed(SEMENTE)
cnn_ing = CNNSimples()
hist_ing = treinar(cnn_ing, tr_i, va_i, epocas=15, lr=2e-3, nome="cnn_divisao_ingenua", paciencia=5)
y_i, p_i, _ = avaliar(cnn_ing, te_i)
acc_ing = accuracy_score(y_i, p_i); f1_ing = precision_recall_fscore_support(y_i, p_i, average="macro", zero_division=0)[2]
print(f"\nDivisão ingênua (com vazamento): acurácia {acc_ing:.3f} · F1 macro {f1_ing:.3f}")
print(f"Divisão deduplicada (seção 7):   acurácia {res_cnn['acurácia']:.3f} · F1 macro {res_cnn['F1 (macro)']:.3f}")

# Medida direta da memória: o MESMO modelo ingênuo, nas imagens de teste com e sem cópia no treino
acc_com = accuracy_score(y_i[vazou.values], p_i[vazou.values])
acc_sem = accuracy_score(y_i[~vazou.values], p_i[~vazou.values])
print(f"\nModelo ingênuo · acerto nas {vazou.sum()} imagens de teste COM cópia no treino: {acc_com:.1%}")
print(f"Modelo ingênuo · acerto nas {(~vazou).sum()} imagens de teste SEM cópia no treino: {acc_sem:.1%}")

# %% [markdown]
# ## 8. Transfer Learning com ResNet18 (Parte 2)
#
# A ResNet18 pré-treinada no ImageNet nunca viu um ECG, mas suas primeiras camadas detectam bordas,
# curvas e texturas, que é do que um traçado é feito. Duas etapas:
# 1. **Base congelada**: treina só a nova camada final (4 classes), 5 épocas.
# 2. **Ajuste fino**: libera o último bloco (`layer4`) com taxa de aprendizado menor.
#
# A imagem em tons de cinza é repetida nos 3 canais que a rede espera.

# %%
tr3, va3, te3 = carregadores(canais=3)
resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
resnet.fc = nn.Linear(resnet.fc.in_features, 4)

for nome_p, p in resnet.named_parameters():
    p.requires_grad = nome_p.startswith("fc.")
t0 = time.time()
hist_tl1 = treinar(resnet, tr3, va3, epocas=5, lr=3e-3, nome="resnet18_tl", paciencia=5,
                   params=[p for p in resnet.parameters() if p.requires_grad], pesos=PESOS)

for nome_p, p in resnet.named_parameters():
    p.requires_grad = nome_p.startswith(("layer4.", "fc."))
hist_tl2 = treinar(resnet, tr3, va3, epocas=15, lr=3e-4, nome="resnet18_tl_ajuste_fino", paciencia=5,
                   params=[p for p in resnet.parameters() if p.requires_grad], pesos=PESOS)
tempo_tl = time.time() - t0
hist_tl = pd.concat([hist_tl1, hist_tl2.assign(**{"época": hist_tl2["época"] + len(hist_tl1)})], ignore_index=True)
print(f"Parâmetros treináveis no ajuste fino: {sum(p.numel() for p in resnet.parameters() if p.requires_grad):,}".replace(",", "."))

res_tl = relatorio("ResNet18 transfer learning", resnet, te3, hist_tl)
res_tl["tempo de treino (s)"] = tempo_tl

# %% [markdown]
# ## 9. Comparação

# %%
comp = pd.DataFrame([{k: v for k, v in r.items() if k not in ("y", "p", "prob")} for r in (res_cnn, res_tl)]).set_index("modelo")
display(comp.style.format("{:.3f}", subset=["acurácia", "precisão (macro)", "recall (macro)", "F1 (macro)"]).format("{:.0f}", subset=["tempo de treino (s)"]))

# Recall por classe: no contexto clínico, deixar passar um infarto (falso negativo) custa mais que um alarme falso
rec_classe = pd.DataFrame({r["modelo"]: precision_recall_fscore_support(r["y"], r["p"], labels=range(4), zero_division=0)[1]
                           for r in (res_cnn, res_tl)}, index=NOMES)
display(rec_classe.style.format("{:.3f}").set_caption("Recall por classe (teste)"))

metricas = {r["modelo"]: {k: float(v) for k, v in r.items() if k not in ("y", "p", "prob", "modelo")} for r in (res_cnn, res_tl)}
metricas["recall_por_classe"] = {m: dict(zip(NOMES, map(float, rec_classe[m]))) for m in rec_classe}
metricas["divisao"] = {c: {k: int(v) for k, v in tab.loc[c].items()} for c in tab.index}
metricas["auditoria"] = {"arquivos": int(len(inv)), "imagens_unicas": int(inv.sha256_pixels.nunique()),
                         "por_classe": {c: {"arquivos": int(dup.loc[c, "imagens"]), "unicas": int(dup.loc[c, "unicas_pixels"])} for c in ORDEM},
                         "rotulo_misto": rotulo_misto, "quase_duplicatas": len(quase), "layout_padrao": int(inv.grade_detectada.sum())}
metricas["vazamento"] = {"teste_com_copia_no_treino": float(vazou.mean()), "acc_ingenua": float(acc_ing), "f1_ingenua": float(f1_ing),
                         "acc_deduplicada": float(res_cnn["acurácia"]), "f1_deduplicada": float(res_cnn["F1 (macro)"]),
                         "acc_ingenua_com_copia": float(acc_com), "acc_ingenua_sem_copia": float(acc_sem)}
(SAIDA / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")

# %% [markdown]
# ## 10. Onde o modelo olha — Grad-CAM
#
# O Grad-CAM pinta as regiões que mais pesaram na decisão. Serve para conferir se o modelo olha
# o traçado, e quais derivações, e não um artefato (borda, rótulo de derivação). O mapa sai da `layer4` (7×12), então mostra regiões, não ondas isoladas como o segmento ST.

# %%
def grad_cam(modelo, camada, x, classe=None):
    ativ, grad = {}, {}
    h1 = camada.register_forward_hook(lambda m, i, o: ativ.__setitem__("a", o))
    h2 = camada.register_full_backward_hook(lambda m, gi, go: grad.__setitem__("g", go[0]))
    modelo.eval(); x = x.clone().requires_grad_(True)
    saida = modelo(x)
    classe = int(saida.argmax(1)) if classe is None else classe
    modelo.zero_grad(); saida[0, classe].backward()
    h1.remove(); h2.remove()
    pesos = grad["g"].mean((2, 3), keepdim=True)
    mapa = F.relu((pesos * ativ["a"]).sum(1, keepdim=True))
    mapa = F.interpolate(mapa, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
    return mapa.detach().cpu().numpy(), F.softmax(saida, 1)[0].detach().cpu().numpy()

ds_te3 = ECGDataset(base[base.conjunto == "teste"], False, 3)
fig, eixos = plt.subplots(2, 2, figsize=(18, 7))
for ax, c in zip(eixos.flat, ORDEM):
    i = next(k for k, y in enumerate(ds_te3.y) if y == IDX[c])
    x, _ = ds_te3[i]
    mapa, prob = grad_cam(resnet, resnet.layer4, x.unsqueeze(0).to(DISPOSITIVO))
    ax.imshow(x[0] * DESVIO + MEDIA, cmap="gray"); ax.imshow(mapa, cmap="jet", alpha=0.35)
    ax.set_title(f"verdadeiro: {CLASSES[c]} · previsto: {CLASSES[ORDEM[prob.argmax()]]} ({prob.max():.0%})"); ax.axis("off")
plt.tight_layout(); plt.savefig(SAIDA / "gradcam_exemplos.png", dpi=80); plt.show()

# %% [markdown]
# ## 11. Protótipo — Assistente Cardiológico Virtual
#
# A função `assistente_ecg` recebe a imagem de um laudo, aplica **o mesmo pré-processamento** do treino,
# classifica com o melhor modelo e devolve as probabilidades, o mapa Grad-CAM e um aviso de uso.
# No Colab, o botão abaixo permite enviar um JPG de ECG. A versão web (Flask) está em `src/fase4/app/`.

# %%
# Escolha pelo melhor F1 de VALIDAÇÃO dos pesos que ficaram em cada modelo; o teste fica só para o relato.
f1v_tl, f1v_cnn = hist_tl2["f1_val"].max(), hist_cnn["f1_val"].max()
MELHOR = "ResNet18 transfer learning" if f1v_tl >= f1v_cnn else "CNN do zero"
print(f"F1 de validação: ResNet18 {f1v_tl:.3f} · CNN do zero {f1v_cnn:.3f} → protótipo usa {MELHOR}")
AVISO = ("Apoio à decisão em protótipo acadêmico. Não é diagnóstico: o resultado precisa ser revisto "
         "por médico, e o modelo foi avaliado só em laudos de um hospital e de um modelo de eletrocardiógrafo.")

def assistente_ecg(imagem):
    img, (_, _, _, _, achou) = preprocessar(imagem)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255)[None, None]
    x = (x - MEDIA) / DESVIO
    if MELHOR.startswith("ResNet"):
        mapa, prob = grad_cam(resnet, resnet.layer4, x.repeat(1, 3, 1, 1).to(DISPOSITIVO))
    else:
        mapa, prob = grad_cam(cnn, cnn.features[-1], x.to(DISPOSITIVO))
    ordem = np.argsort(-prob)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 4), gridspec_kw={"width_ratios": [3, 1.3]})
    a1.imshow(img, cmap="gray"); a1.imshow(mapa, cmap="jet", alpha=0.35); a1.axis("off")
    a1.set_title(f"Classificação: {CLASSES[ORDEM[ordem[0]]]} ({prob[ordem[0]]:.0%})")
    a2.barh([CLASSES[ORDEM[i]] for i in ordem[::-1]], prob[ordem[::-1]], color="#2b6cb0"); a2.set_xlim(0, 1)
    a2.set_title("probabilidade por classe")
    plt.tight_layout(); plt.show()
    if not achou:
        print("Atenção: imagem fora do layout do dataset (2213×1572); o recorte é aproximado e o resultado, pouco confiável.")
    if prob[ordem[0]] < 0.6:
        print("Confiança baixa (< 60%): encaminhar para leitura médica prioritária.")
    print(AVISO)
    return {CLASSES[ORDEM[i]]: round(float(prob[i]), 3) for i in ordem}

# Demonstração com uma imagem do conjunto de TESTE (nunca vista no treino)
exemplo_teste = bruto / base[(base.conjunto == "teste") & (base.classe == "MI")].arquivo.iloc[0]
print("Imagem:", exemplo_teste.name)
assistente_ecg(exemplo_teste)

# %%
# Salva o necessário para a interface web
torch.save({"estado": cnn.state_dict(), "media": MEDIA, "desvio": DESVIO, "ordem": ORDEM, "classes": CLASSES,
            "altura": ALTURA, "largura": LARGURA, "limiar_traco": LIMIAR_TRACO}, SAIDA / "cnn_do_zero_app.pt")
torch.save({"estado": resnet.state_dict(), "media": MEDIA, "desvio": DESVIO, "ordem": ORDEM, "classes": CLASSES,
            "altura": ALTURA, "largura": LARGURA, "limiar_traco": LIMIAR_TRACO}, SAIDA / "resnet18_app.pt")
print("Modelo escolhido para o protótipo:", MELHOR)
print("Arquivos em", SAIDA, ":", sorted(p.name for p in SAIDA.iterdir()))

# Exemplos do conjunto de TESTE para a interface web (2 por classe, nunca vistos no treino)
EXEMPLOS = BASE / "exemplos_teste"; EXEMPLOS.mkdir(exist_ok=True)
for p in EXEMPLOS.glob("*.jpg"):
    p.unlink()  # a pasta é sempre regenerada a partir da divisão atual
for c in ORDEM:
    for a in base[(base.conjunto == "teste") & (base.classe == c)].arquivo.iloc[:2]:
        (EXEMPLOS / a).write_bytes((bruto / a).read_bytes())
print("Exemplos para a interface:", sorted(p.name for p in EXEMPLOS.glob("*.jpg")))

# %%
# Envio de imagem própria (funciona no Google Colab)
if EM_COLAB:
    from google.colab import files
    enviados = files.upload()
    for nome_arq, conteudo in enviados.items():
        print(nome_arq); assistente_ecg(Image.open(io.BytesIO(conteudo)))
else:
    print("Fora do Colab: use assistente_ecg('caminho/do/ecg.jpg') ou a interface web em src/fase4/app/.")

# %% [markdown]
# ## 12. Limitações
#
# - **Um hospital, um aparelho:** todos os laudos vêm do mesmo instituto, no mesmo formato de impressão.
#   O modelo não foi testado em ECG de outro aparelho, digitalizado por foto ou com outra calibração.
# - **Sem dados demográficos utilizáveis:** idade e sexo existem no cabeçalho, mas foram removidos de propósito
#   (minimização); por isso não há como medir desempenho por sexo ou idade com este recorte.
# - **Rótulos do dataset, não deste trabalho:** as 4 classes vêm dos autores; não há laudo de cardiologista
#   revisando cada imagem nem a definição clínica de "batimento anormal".
# - **Teste pequeno e MI com poucos laudos:** depois da deduplicação, o teste tem 74 imagens e só
#   4 de infarto agudo (os 30 laudos únicos de MI viram 21/5/4). Cada erro de MI move o recall dessa classe em
#   25 pontos percentuais: os números de MI são indicativos, não conclusivos.
# - **Dataset com duplicatas:** quem usar este dataset com divisão por arquivo vai medir memória (seção 7.1).
# - **Uso:** protótipo acadêmico. Software que apoia diagnóstico é dispositivo médico (SaMD) e, no Brasil,
#   depende de regularização na Anvisa (RDC 657/2022) antes de qualquer uso clínico.
