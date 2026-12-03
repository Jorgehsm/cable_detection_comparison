# Comparativo de Modelos de Segmentação na Detecção de Cabos de Linhas de Transmissão

Benchmark comparativo entre cinco arquiteturas de aprendizado profundo (**U-Net**, **DeepLabV3+**, **SegFormer**, **YOLO26s-seg** e **Mask R-CNN**) aplicadas à segmentação de cabos de linhas de transmissão aérea, com foco em navegação autônoma de Veículos Aéreos Não Tripulados (VANTs).

---

## Visão Geral do Problema

A detecção visual de cabos de energia é crítica para evitar colisões durante voos autônomos e inspeções de infraestrutura elétrica. Do ponto de vista de visão computacional, a tarefa apresenta desafios severos:
- **Estruturas filiformes:** cabos possuem espessura de apenas alguns pixels na imagem.
- **Baixo contraste:** sobreposição visual com fundos complexos (vegetação, solo, torres metálicas e céu).
- **Desbalanceamento extremo de classes:** mais de 97% dos pixels pertencem ao fundo (*background*), exigindo funções de perda e métricas adequadas para objetos finos.
- **Restrição de tempo real:** necessidade de baixa latência de inferência para operação embarcada.

Este repositório reúne o pipeline completo de preparação e conversão de anotações, treinamento, calibração de limiares de confiança, avaliação quantitativa unificada e comparação visual.

---

## Preparação dos dados

Foi utilizada a base de dados [TTPLA](https://github.com/R3ab/ttpla_dataset/tree/master), composta por 1.234 imagens aéreas de linhas de transmissão. As imagens foram redimensionadas para $1280 \times 736\text{ pixels}$ por meio dos scripts oficiais do repositório, preservando uma proporção próxima à original, e divididas em 905 imagens para treino, 109 para validação e 220 para teste.

---

## Arquiteturas Avaliadas

O estudo contrasta dois paradigmas distintos (**segmentação semântica** vs. **segmentação de instância**) e diferentes extratores de características (**CNNs** vs. **Vision Transformers**):

| Modelo | Paradigma | Backbone / Encoder | Parâmetros |
| :--- | :--- | :--- | :---: |
| **U-Net** | Segmentação Semântica (CNN) | ResNet-34 | 24,44M |
| **DeepLabV3+** | Segmentação Semântica (CNN) | ResNet-34 | 22,44M |
| **SegFormer** | Segmentação Semântica (ViT) | MiT-B1 (*Mix Transformer*) | 13,68M |
| **YOLO26s-seg** | Segmentação de Instância (*1-stage*) | CSP/C3k2 + SPPF + C2PSA | 11,43M |
| **Mask R-CNN** | Segmentação de Instância (*2-stage*) | ResNet-50 + FPN v2 | 45,88M |

---

## Resultados no Conjunto de Teste

Para assegurar uma comparação justa entre todos os paradigmas, as máscaras de instância preditas pelo YOLO26s-seg e Mask R-CNN foram fundidas em uma máscara binária única antes do cálculo pixel a pixel. Os limiares de confiança das redes de instância foram calibrados exclusivamente no conjunto de validação (`tune_conf.py`), resultando em `conf = 0.07` para o YOLO26s-seg e `conf = 0.05` para o Mask R-CNN.

A latência foi aferida em GPU com precisão mista (`FP16`), `batch_size = 1`, após 30 iterações de *warm-up* e sincronização explícita (`torch.cuda.synchronize()`):

| Modelo | Params (M) | Latência (ms) | FPS | IoU | Dice | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net (ResNet-34)** | 24,44 | 9,43 | 106,1 | **0,6873** | **0,8147** | **0,8580** | **0,7755** |
| **SegFormer (MiT-B1)** | 13,68 | 13,62 | 73,4 | 0,6416 | 0,7817 | 0,8042 | 0,7604 |
| **DeepLabV3+ (ResNet-34)** | 22,44 | **7,57** | **132,0** | 0,6401 | 0,7806 | 0,8092 | 0,7540 |
| **YOLO26s-seg** | **11,43** | 21,63 | 46,2 | 0,4702 | 0,6396 | 0,7164 | 0,5777 |
| **Mask R-CNN (ResNet-50)** | 45,88 | 28,07 | 35,6 | 0,2718 | 0,4275 | 0,6923 | 0,3092 |

Os modelos resultantes podem ser encontrados no [Link](https://drive.google.com/drive/folders/1LqG9roCBACgzOKovxMGN4-avjJ39fPp4?usp=sharing)

### Principais Conclusões
- **U-Net** apresentou a melhor qualidade geométrica (**IoU 0,6873**, **Dice 0,8147**) e o maior **Recall (77,55%)**, preservando cabos de poucos pixels graças às suas *skip connections* densas de alta resolução.
- **DeepLabV3+** alcançou a menor latência (**7,57 ms / 132,0 FPS**), sendo a opção mais leve em tempo de execução para hardware embarcado restrito.
- **SegFormer** entregou desempenho próximo ao DeepLabV3+ (**IoU 0,6416**) com quase metade dos parâmetros (**13,68M**).
- **Modelos baseados em caixas delimitadoras (YOLO26s-seg e Mask R-CNN)** sofreram degradação acentuada de *Recall* em cabos longos e diagonais, cujas *bounding boxes* englobam grande parte do quadro e diluem a resolução espacial da máscara interna.

---

## Estrutura do Repositório

```text
├── coco_annotations/          # Anotações originais no formato COCO JSON (train, val, test)
├── coco_fixed/                # Anotações COCO corrigidas/filtradas
├── sized_data/                # Imagens padronizadas em 1280x736 pixels
├── semantic_masks/            # Máscaras binárias rasterizadas (train, val, test)
├── yolo_annotations/          # Dataset estruturado no formato YOLO (data.yaml, images/, labels/)
├── splitting_dataset_txt/     # Listas de divisão dos conjuntos (train.txt, val.txt, test.txt)
├── training_scripts/          # Scripts de treinamento e dataset loader
│   ├── semantic_dataset.py
│   ├── train_unet_deeplab.py
│   ├── train_segformer.py
│   ├── train_maskrcnn.py
│   └── train_yolo.py
├── eval_scripts/              # Scripts de calibração, avaliação quantitativa e comparação visual
│   ├── semantic_dataset.py
│   ├── tune_conf.py
│   ├── eval_unet_deeplab.py
│   ├── eval_segformer.py
│   ├── eval_yolo.py
│   ├── eval_maskr-cnn.py
│   ├── compare_visual.py
│   └── eval_results.txt
├── results/                   # Pesos treinados (.pth, .pt, .safetensors) e logs de execução
├── raster_coco.py             # Converte polígonos COCO para máscaras semânticas PNG
├── coco2yolo.py               # Converte anotações COCO para polígonos normalizados YOLO (.txt)
└── split_images.py            # Organiza imagens nos diretórios de treino, validação e teste
