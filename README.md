# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href= "https://www.fiap.com.br/"><img src="assets/logo-fiap.png" alt="FIAP - Faculdade de Informática e Admnistração Paulista" border="0" width=40% height=40%></a>
</p>

<br>

# CardioIA · Fase 4 — Assistente Cardiológico Virtual com Visão Computacional

## Grupo 2 — integrante único

## 👨‍🎓 Integrantes:
- Roberto Almeida Alvares — RM568265

## 👩‍🏫 Professores:
### Tutor(a)
- <a href="https://www.linkedin.com/in/leonardoorabona/">Leonardo Ruiz Orabona</a>
### Coordenador(a)
- <a href="https://www.linkedin.com/in/andre-godoi-chiovato-83730228/">André Godoi Chiovato</a>

## ✅ Onde está cada item do enunciado

**Atividade: Cap 1 — Visão Computacional na Clínica.** Notebook (Google Colab):
[`src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb`](src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb) ·
Relatório: [`document/fase4_relatorio.md`](document/fase4_relatorio.md)

| Item do enunciado | Onde está |
|---|---|
| **Parte 1** · Selecionar um dataset público de imagens médicas | ECG de 12 derivações, Khan & Hussain, Mendeley Data, CC BY 4.0 — notebook seção 1 · [relatório §1](document/fase4_relatorio.md#1-dataset-escolhido) |
| **Parte 1** · Redimensionamento, normalização e conversão de formatos | notebook seção 4 (recorte → cinza → grade atenuada → 384×224 → JPEG para PNG → tensor normalizado) · [relatório §3](document/fase4_relatorio.md#3-pipeline-de-pré-processamento-parte-1) |
| **Parte 1** · Criação de conjuntos de treino, validação e teste | notebook seção 5: **343 / 74 / 74**, depois de deduplicar · [`divisao_conjuntos.csv`](document/resultados/divisao_conjuntos.csv) |
| **Parte 1** · Documentar as etapas do pipeline | [relatório §2 e §3](document/fase4_relatorio.md#2-auditoria-antes-de-treinar--o-achado-que-mudou-o-pipeline) · figuras [etapas](document/resultados/02_etapas_preprocessamento.png) |
| **Parte 1** · Notebook Python (Google Colab) com o pré-processamento | [`CardioIA_Fase4_Visao_Computacional.ipynb`](src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb), seções 1 a 5 |
| **Parte 1** · Relatório curto (1 a 2 páginas) com etapas e justificativas | [`document/fase4_relatorio.md`](document/fase4_relatorio.md) |
| **Parte 2** · CNN em Python para classificar as imagens pré-processadas | notebook seções 6 a 8 |
| **Parte 2** · Treino de uma **CNN simples do zero** | notebook seção 6 (4 blocos convolucionais, 98 mil parâmetros) |
| **Parte 2** · **Transfer Learning** com modelo pré-treinado (VGG16 ou ResNet) | notebook seção 8: **ResNet18** (ImageNet), cabeça + ajuste fino do `layer4` |
| **Parte 2** · Métricas: acurácia, matriz de confusão, precisão, recall, F1-score | notebook seções 7 e 9 · [Resultados](#-resultados) |
| **Parte 2** · Prints das métricas de avaliação | [CNN do zero](document/resultados/metricas_CNN_do_zero.png) · [ResNet18](document/resultados/metricas_ResNet18_transfer_learning.png) · [`metricas.json`](document/resultados/metricas.json) |
| **Parte 2** · Protótipo de apresentação dos resultados (notebook interativo ou app simples) | notebook seção 11 (`assistente_ecg` + envio de imagem no Colab) **e** interface web Flask em [`src/fase4/app/`](src/fase4/app/) · [prints](#-protótipo) |
| Eficiência, confiabilidade e responsabilidade no uso dos dados em saúde | [Responsabilidade no uso dos dados](#-responsabilidade-no-uso-dos-dados) |

| Critério de avaliação | Onde está |
|---|---|
| Pipeline de pré-processamento implementado (3 pts) | notebook seções 1 a 5 · [relatório §2 e §3](document/fase4_relatorio.md) |
| Treinamento e avaliação de CNN do zero (2 pts) | notebook seções 6, 7 e 7.1 · [métricas](document/resultados/metricas_CNN_do_zero.png) |
| Implementação de Transfer Learning funcional (2 pts) | notebook seções 8 e 9 · [métricas](document/resultados/metricas_ResNet18_transfer_learning.png) |
| Apresentação dos resultados em protótipo simples (2 pts) | notebook seção 11 e [interface Flask](src/fase4/app/) · [prints](#-protótipo) |
| Documentação clara (1 pt) | este README e o [relatório](document/fase4_relatorio.md) |

As saídas do notebook vêm de uma execução local em CPU (Windows, Python 3.13); o mesmo código detecta o Colab e
usa `/content` como pasta de trabalho.

## 📜 Descrição

O **CardioIA** simula um ecossistema de cardiologia inteligente. Nesta fase ele ganha olhos: um assistente que
recebe a imagem de um **laudo de ECG de 12 derivações**, prepara a imagem e a classifica em quatro classes —
**Normal**, **Infarto agudo (MI)**, **Histórico de infarto (PMI)** e **Batimento anormal (HB)** —, mostrando onde
o modelo olhou para decidir.

O dataset é o mesmo de onde saíram as imagens da Fase 1: *ECG Images dataset of Cardiac Patients*, de
**Ali Haider Khan e Muzammil Hussain**, Mendeley Data v2, DOI
[10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2), licença **CC BY 4.0**. Alterações feitas
aqui: recorte, tons de cinza, atenuação da grade e redimensionamento.

### O achado que mudou o projeto: 928 arquivos, 491 imagens

Antes de treinar, o notebook compara o SHA-256 dos pixels de todas as imagens. Resultado:

| Classe | Arquivos | Imagens únicas |
|---|---|---|
| Normal | 284 | 142 |
| Infarto agudo (MI) | 239 | **30** (29 aparecem 8 vezes; uma, 7) |
| Histórico de infarto (PMI) | 172 | 86 |
| Batimento anormal (HB) | 233 | 233 |

Com a divisão usual por arquivo, **60% do teste teria cópia idêntica no treino** (100% das imagens de MI). Para
medir o efeito, a mesma CNN foi treinada com essa divisão ingênua: ela acerta **92,9%** das imagens de teste que
têm cópia no treino e **85,7%** das que não têm. Parte desses 7 pontos é memória; a outra parte é composição, porque os dois grupos não têm as mesmas classes (HB não tem cópia, então só entra no grupo sem cópia). No F1 macro, a divisão ingênua marca 0,885 contra 0,810 da deduplicada. Por isso este trabalho **deduplica
antes de dividir** e compensa o desbalanceamento que sobra com pesos por classe.

## 📊 Resultados

Teste com **74 imagens únicas, nunca vistas no treino** (usado uma vez, no fim):

| Modelo | Acurácia | Precisão (macro) | Recall (macro) | F1 (macro) | Recall de MI |
|---|---|---|---|---|---|
| CNN simples do zero | 89,2% | 0,821 | 0,808 | 0,810 | 2 de 4 |
| **ResNet18 · transfer learning** | **91,9%** | **0,891** | **0,917** | **0,900** | **4 de 4** |

| CNN do zero | ResNet18 (transfer learning) |
|---|---|
| ![](document/resultados/metricas_CNN_do_zero.png) | ![](document/resultados/metricas_ResNet18_transfer_learning.png) |

A ResNet18 foi escolhida para o protótipo pelo F1 de validação (0,856 contra 0,835 da CNN); no teste ela também
não deixou passar nenhum infarto agudo. **Ressalva:** o teste tem só 4 imagens de MI, porque o dataset só tem 30
laudos únicos dessa classe; o número de MI é indicativo.

O ganho da ResNet é real, mas modesto, e faz sentido: ela aprendeu a enxergar com fotos do ImageNet, e um laudo é
traço preto em fundo branco. As camadas que detectam bordas e curvas se aproveitam; as últimas precisam ser
reajustadas. Por isso o treino foi em duas etapas: primeiro só a camada final nova, com a base congelada (só
isso parou em F1 0,59 na validação), depois o último bloco liberado com taxa de aprendizado dez vezes menor, para
não apagar o que a rede já sabia. O raciocínio completo está no [relatório](document/fase4_relatorio.md).

**Onde o modelo olha (Grad-CAM)** — o primeiro exemplo de teste de cada classe, sem escolha a dedo; dois deles são erros:

![Grad-CAM](document/resultados/gradcam_exemplos.png)

## 🖥 Protótipo

Interface web em Flask: envio da imagem, classe prevista, probabilidade de cada classe, mapa Grad-CAM e aviso de
uso. Confiança abaixo de 60% gera alerta de leitura médica prioritária.

| Resultado (exame de teste) | Tela inicial | Erro tratado |
|---|---|---|
| ![](document/resultados/app_resultado_upload.png) | ![](document/resultados/app_inicio.png) | ![](document/resultados/app_erro.png) |

Teste automatizado da interface ([`testa_interface.py`](src/fase4/app/testa_interface.py)), com os 8 exemplos do
conjunto de teste: 6 acertos, 2 erros (HB→PMI e PMI→HB, os mesmos que aparecem no Grad-CAM) e o caso de arquivo
inválido tratado com mensagem. Saída completa em [`teste_interface.txt`](document/resultados/teste_interface.txt).

## 🛡 Responsabilidade no uso dos dados

- **Dado pessoal fora antes de tudo.** O cabeçalho do laudo tem ID do paciente, sexo e data/hora; o rodapé, a
  frequência cardíaca. O recorte remove os dois antes do treino e antes de qualquer análise no protótipo
  (minimização, LGPD art. 6º, III). As figuras deste repositório mostram o laudo original com essas áreas tarjadas.
- **O protótipo não grava a imagem enviada:** não armazena; upload grande pode passar por arquivo temporário do servidor, apagado ao fim da requisição.
- **Medir antes de confiar:** a auditoria de duplicatas e o experimento de vazamento mostram por que o número
  publicado aqui é menor do que uma divisão ingênua daria.
- **Explicabilidade:** cada resposta vem com o Grad-CAM, para o médico ver se o modelo olhou o traçado.
- **Limites declarados:** um hospital, um aparelho, um layout; rótulos dos autores; sem validação clínica. Uso
  clínico real exigiria regularização como software de dispositivo médico (RDC Anvisa nº 657/2022).
- **Eficiência:** tudo treinado em CPU (CNN em ~8 min, ResNet18 em ~13 min; 505 s e 778 s nesta execução); a imagem cai de 2213×1572 (área do traçado ~2068×1199) para
  384×224 (largura×altura) sem perder o traçado.

## 📁 Estrutura de pastas

- **`src/fase4/`** notebook do Colab (`.ipynb`) e a mesma fonte em texto (`cardioia_visao.py`).
- **`src/fase4/app/`** interface Flask (`app.py`), pré-processamento/modelos/Grad-CAM (`ecg.py`) e o teste da interface.
- **`document/`** relatório da fase e `resultados/` (métricas, matrizes, Grad-CAM, prints, divisão dos conjuntos).
- **`scripts/`** `monta_notebook.py`: gera o `.ipynb` a partir de `cardioia_visao.py` e o executa.

As imagens do dataset e os pesos dos modelos (ResNet18: 43 MB) **não estão no repositório**: o notebook baixa
o dataset do Mendeley e gera os pesos.

## 🔧 Como executar o código

**No Google Colab:** abrir o `.ipynb` e *Ambiente de execução → Executar tudo*. O notebook baixa o dataset
(~200 MB compactado), confere o SHA-256 de cada imagem, treina os dois modelos e abre o envio de imagem.

**Localmente** (Python 3.11+, testado com 3.13, CPU):

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow flask nbformat nbclient ipykernel playwright
python scripts/monta_notebook.py --executar          # dados e saídas em ~/.cardioia-ecg
set CARDIOIA_MODELO=%USERPROFILE%\.cardioia-ecg\saida\resnet18_app.pt
python src/fase4/app/app.py                           # http://127.0.0.1:5000
```

## 🗃 Histórico de lançamentos

* 1.0.0 - 11/2026
    * Fase 4: pré-processamento de ECG com auditoria de duplicatas, CNN do zero, ResNet18 com transfer
      learning, Grad-CAM e protótipo web.

## 📋 Licença

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/agodoi/template">MODELO GIT FIAP</a> por <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">Fiap</a> está licenciado sobre <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
