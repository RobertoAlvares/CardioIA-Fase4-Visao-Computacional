"""Pré-processamento, modelos e Grad-CAM usados pela interface web.

É o mesmo código das seções 4, 6, 8 e 10 do notebook, isolado para a aplicação Flask
carregar os pesos salvos sem reexecutar o treino.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image


LAYOUT = (2213, 1572)


def caixa_da_grade(rgb):
    """Área do traçado (sem cabeçalho e rodapé), calibrada no layout do dataset."""
    w, h = rgb.size
    return int(.03 * w), int(.18 * h), int(.97 * w), int(.95 * h), (w, h) == LAYOUT


def preprocessar(img, altura, largura, limiar):
    rgb = img.convert("RGB")
    x0, y0, x1, y1, achou = caixa_da_grade(rgb)
    m = 6
    cinza = np.asarray(rgb.crop((x0 + m, y0 + m, x1 - m, y1 - m)).convert("L"))
    sem_grade = np.where(cinza < limiar, cinza, 255).astype(np.uint8)
    return Image.fromarray(sem_grade).resize((largura, altura), Image.BOX), achou


class CNNSimples(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()

        def bloco(e, s):
            return nn.Sequential(nn.Conv2d(e, s, 3, padding=1), nn.BatchNorm2d(s), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(bloco(1, 16), bloco(16, 32), bloco(32, 64), bloco(64, 128))
        self.classificador = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classificador(self.features(x))


def grad_cam(modelo, camada, x):
    ativ, grad = {}, {}
    h1 = camada.register_forward_hook(lambda m, i, o: ativ.__setitem__("a", o))
    h2 = camada.register_full_backward_hook(lambda m, gi, go: grad.__setitem__("g", go[0]))
    modelo.eval()
    x = x.clone().requires_grad_(True)
    saida = modelo(x)
    classe = int(saida.argmax(1))
    modelo.zero_grad()
    saida[0, classe].backward()
    h1.remove(); h2.remove()
    mapa = F.relu((grad["g"].mean((2, 3), keepdim=True) * ativ["a"]).sum(1, keepdim=True))
    mapa = F.interpolate(mapa, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    mapa = (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8)
    return mapa.detach().numpy(), F.softmax(saida, 1)[0].detach().numpy()


class Classificador:
    """Carrega um dos dois modelos salvos pelo notebook (seção 11)."""

    def __init__(self, caminho: Path):
        ck = torch.load(caminho, map_location="cpu", weights_only=False)
        self.cfg = ck
        self.resnet = "resnet" in caminho.name
        if self.resnet:
            m = torchvision.models.resnet18(weights=None)
            m.fc = nn.Linear(m.fc.in_features, 4)
            self.camada = None
        else:
            m = CNNSimples()
        m.load_state_dict(ck["estado"])
        self.modelo = m.eval()
        self.camada = m.layer4 if self.resnet else m.features[-1]
        self.nome = "ResNet18 (transfer learning)" if self.resnet else "CNN do zero"

    def analisar(self, img: Image.Image):
        c = self.cfg
        proc, achou = preprocessar(img, c["altura"], c["largura"], c["limiar_traco"])
        x = (torch.from_numpy(np.asarray(proc, dtype=np.float32) / 255)[None, None] - c["media"]) / c["desvio"]
        if self.resnet:
            x = x.repeat(1, 3, 1, 1)
        mapa, prob = grad_cam(self.modelo, self.camada, x)
        return proc, mapa, prob, achou
