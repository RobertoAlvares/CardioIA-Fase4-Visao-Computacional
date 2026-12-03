# CardioIA · Fase 4 — Relatório: pré-processamento e classificação de ECG com CNN

**Roberto Almeida Alvares · RM568265 · 2TIAOR · Grupo 2** · notebook:
[`src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb`](../src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb)

## 1. Dataset escolhido

*ECG Images dataset of Cardiac Patients* — Ali Haider Khan e Muzammil Hussain, Mendeley Data v2,
DOI [10.17632/gwbz3fsgp8.2](https://doi.org/10.17632/gwbz3fsgp8.2), licença **CC BY 4.0**. Laudos impressos de ECG
de 12 derivações do Ch. Pervaiz Elahi Institute of Cardiology (Multan, Paquistão), em 4 classes: Normal,
Infarto agudo (MI), Histórico de infarto (PMI) e Batimento anormal (HB).

**Por que este e não o NIH Chest X-ray sugerido:** o CardioIA é de cardiologia; este dataset já foi a fonte de
imagens da Fase 1; tem procedência e licença claras; e cabe no projeto (928 arquivos, ~615 MB, contra ~45 GB).
**Alterações feitas** (exigência da CC BY): recorte, tons de cinza, atenuação da grade e redimensionamento.

## 2. Auditoria antes de treinar — o achado que mudou o pipeline

| Classe | Arquivos | Imagens únicas | Cópias por imagem |
|---|---|---|---|
| Normal | 284 | 142 | 2,0 |
| Infarto agudo (MI) | 239 | **30** | **8,0** |
| Histórico de infarto (PMI) | 172 | 86 | 2,0 |
| Batimento anormal (HB) | 233 | 233 | 1,0 |
| **Total** | **928** | **491** | 1,9 |

Comparando o SHA-256 dos pixels decodificados (e também o do arquivo), **só 491 dos 928 arquivos são imagens
diferentes**. Na classe MI, quase todo laudo aparece 8 vezes (29 de 30; um aparece 7) (ex.: `MI(1)`, `MI(31)`, `MI(61)`… `MI(211)` são a mesma
imagem). Nenhuma imagem idêntica tem dois rótulos, e não há quase-duplicatas entre as únicas (distância mínima de
15 bits em 256 no hash perceptual).

**Consequência:** numa divisão 70/15/15 por arquivo, **60% das imagens de teste (84 de 140) teriam cópia idêntica no
treino** — 100% das de MI. O teste mediria memória. **Decisão:** deduplicar antes de dividir e tratar o
desbalanceamento que sobra (MI vira a menor classe, com 30 imagens) com pesos por classe na função de perda.

## 3. Pipeline de pré-processamento (Parte 1)

| Etapa | O que faz | Justificativa |
|---|---|---|
| Recorte | mantém só a área do traçado; coordenadas fixas, calibradas no layout (as 928 imagens têm 2213×1572 px e o mesmo layout) | o cabeçalho tem **ID do paciente, sexo e data/hora**; o rodapé tem a **frequência cardíaca**. Tirar os dois é minimização (LGPD, art. 6º, III) e evita que a CNN aprenda a "ler" texto em vez da onda |
| Tons de cinza | RGB → 1 canal | a cor não carrega informação clínica |
| Atenuação da grade | pixel acima de 140 (em 0–255) vira branco; a grade milimetrada some, o pontilhado fino mais escuro permanece | a grade é igual em todas as classes: é ruído; o traço é preto |
| Redimensionamento | ~2068×1199 (área do traçado) → **384×224** (largura×altura), interpolação por área | preserva a proporção (~1,7) e cabe em CPU; a interpolação por área não cria serrilhado no traço fino |
| Conversão de formato | JPEG → **PNG** em cache → tensor `float32` | PNG não acrescenta artefato de compressão; o cache evita reprocessar a cada época |
| Normalização | pixel/255, depois média 0,960 e desvio 0,123 **do treino** | estatística só do treino, para não vazar informação do teste |
| Divisão | 70/15/15 sobre as 491 únicas, estratificada, semente 42 → **343 / 74 / 74** | validação escolhe a época (parada antecipada); teste usado uma vez |
| Aumento (só treino) | deslocamento de 2–3% e escala de ±3% | **sem espelhar nem girar**: ECG espelhado inverte o tempo ou a polaridade, e vira outro exame |

## 4. Modelos e resultados (Parte 2) — teste com 74 imagens nunca vistas

| Modelo | Parâmetros treinados | Acurácia | Precisão (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| CNN simples do zero (4 blocos conv) | 98 mil | 89,2% | 0,821 | 0,808 | 0,810 |
| **ResNet18, transfer learning** (ImageNet; cabeça → ajuste fino do `layer4`) | 8,4 milhões | **91,9%** | **0,891** | **0,917** | **0,900** |

Recall por classe — ResNet18: Normal 0,955 · MI 1,000 (4 de 4) · PMI 0,769 · HB 0,943; CNN do zero: Normal
1,000 · MI 0,500 (2 de 4, os dois confundidos com PMI) · PMI 0,846 · HB 0,886. A classe **PMI** (infarto antigo)
está em 4 dos 6 erros da ResNet e em 6 dos 8 da CNN, como verdadeira ou como prevista. A ResNet ganhou porque
erra menos onde custa mais: não deixou passar nenhum infarto agudo. Matrizes de confusão, curvas e Grad-CAM em
[`document/resultados/`](resultados/).

### Por que treinei assim

**A CNN do zero é pequena de propósito.** Com 343 imagens de treino, uma rede grande decora o conjunto em
poucas épocas. Quatro blocos de convolução, normalização em lote e *max pooling*, e no fim um *global average
pooling* no lugar de um `flatten` seguido de camada densa: é isso que segura a rede em 98 mil parâmetros. O resto
do controle de overfitting é dropout, *weight decay*, aumento leve de dados e parada antecipada pelo F1 de validação.

**A ResNet18 foi treinada em duas etapas.** Primeiro com a base congelada, treinando só a camada final nova
(extração de características): com poucos dados, é o caminho mais seguro. Depois liberei só o último bloco
(`layer4`) com taxa de aprendizado dez vezes menor (3e-3 → 3e-4) e agenda cosseno. Liberar a rede inteira com
taxa alta apagaria o que ela aprendeu no ImageNet sem ter dado suficiente para reaprender.

**ImageNet não é ECG.** A rede foi treinada com fotos, e um laudo é traço preto em fundo branco. As primeiras
camadas, que detectam bordas e curvas, se aproveitam; as últimas, não. Por isso o ganho da ResNet sobre a CNN
pequena existe, mas é modesto (F1 0,900 contra 0,810), e por isso o ajuste fino do `layer4` foi necessário: só a
cabeça treinada parou em F1 de validação 0,59.

**Escolha do modelo pela validação, não pelo teste.** O protótipo usa o modelo de maior F1 de validação
(ResNet18 0,856 contra 0,835 da CNN). O teste só entra no relato, uma vez.

**Experimento de vazamento (seção 7.1 do notebook):** a mesma CNN, treinada com a divisão ingênua por arquivo,
acerta **92,9%** das 84 imagens de teste que têm cópia idêntica no treino e **85,7%** das 56 que não têm. A
diferença de 7 pontos é em parte memória e em parte composição (HB não tem cópia, então só entra no grupo sem cópia); no F1 macro, a ingênua marca 0,885 contra 0,810 da deduplicada. É o que um relatório com divisão por arquivo somaria ao resultado.

## 5. Protótipo

Duas formas de uso, com o mesmo pré-processamento do treino: (1) a função `assistente_ecg` no notebook, com
botão de envio de imagem no Colab; (2) uma interface web em Flask (`src/fase4/app/`) que mostra a classe, a
probabilidade de cada classe, o mapa **Grad-CAM** (onde o modelo olhou) e um aviso de que não é diagnóstico.
A imagem enviada não é armazenada: é analisada e descartada ao fim da requisição. Confiança abaixo de 60% gera alerta de leitura prioritária.

## 6. Limitações

- **Teste pequeno:** 74 imagens, só **4 de MI**. Cada erro em MI muda o recall dessa classe em 25 pontos: o
  número de MI é indicativo, não conclusivo.
- **Um hospital, um aparelho, um layout:** sem teste em ECG de outro equipamento, foto de laudo ou outra calibração.
- **Rótulos dos autores do dataset**, sem revisão de cardiologista neste trabalho.
- **Uso clínico exige regularização:** software que apoia diagnóstico é dispositivo médico (SaMD) e, no Brasil,
  segue a RDC Anvisa nº 657/2022.
