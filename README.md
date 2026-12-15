# Identificador de Gênero Musical com SVM 🎶🎧

Bem vindo(a)! Esse é um projeto para classificar músicas em diferentes gêneros musicais utilizando Machine Learning, mais especificamente o algoritmo **Support Vector Machine (SVM)**, baseado no dataset **GTZAN**.

## 📋 Sobre o Projeto

Este projeto carrega músicas do dataset GTZAN, extrai características de cada faixa com a biblioteca `librosa` e treina um modelo SVM para identificar o gênero musical. Depois de treinado, o modelo pode ser usado para prever o gênero de qualquer arquivo de áudio.

## 🗂 Dataset Utilizado

O projeto utiliza o dataset **GTZAN Music Genre Dataset**, que contém 1000 arquivos de áudio de 30 segundos divididos em 10 gêneros musicais:

- Blues
- Classical
- Country
- Disco
- Hip-Hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

> **Importante:**  
Por questões de tamanho, o dataset **não está incluído neste repositório**. Ele deve ser baixado separadamente.

### Link para download do dataset:  
[GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)

Coloque a pasta de gêneros na raiz do projeto. O script encontra sozinho `genres/` ou `Data/genres_original/` (estrutura do download do Kaggle). Para outro local, use `--dataset caminho/da/pasta`.

Os gêneros são lidos a partir dos nomes das subpastas, então dá para usar o projeto com outras coleções de músicas organizadas do mesmo jeito.

## 🚀 Como Usar

1. Instale as dependências (Python 3.8 ou superior):

```bash
pip install -r requirements.txt
```

2. Treine e avalie o modelo:

```bash
python ProjetoSVM.py
```

Na primeira execução as características são extraídas de todas as faixas, em paralelo, e salvas em `caracteristicas.csv`. As execuções seguintes reaproveitam esse arquivo e vão direto para o treino. Use `--recalcular` para extrair tudo de novo. Se você mudar `--segmento`, o cache é refeito automaticamente.

3. Preveja o gênero de uma ou mais músicas:

```bash
python ProjetoSVM.py prever minha_musica.mp3 outra_musica.wav
```

```
minha_musica.mp3 (60 trechos analisados):
  rock        71.4%
  metal       18.2%
  blues        4.9%
```

### Opções

| Comando | Opção | Descrição |
|---|---|---|
| `treinar` | `--dataset` | pasta com uma subpasta por gênero (padrão: detecta) |
| `treinar` | `--segmento` | duração dos trechos em segundos; `0` usa a faixa inteira (padrão: `3`) |
| `treinar` | `--cache` | CSV das características (padrão: `caracteristicas.csv`) |
| `treinar` | `--recalcular` | ignora o cache e extrai as características de novo |
| `treinar` | `--teste` | fração das faixas usada para teste (padrão: `0.2`) |
| `treinar` | `--jobs` | processos em paralelo, `-1` usa todos os núcleos |
| ambos | `--modelo` | arquivo do modelo (padrão: `modelo_svm.joblib`) |
| `prever` | `--top` | quantos gêneros mais prováveis mostrar (padrão: `3`) |

Veja todas com `python ProjetoSVM.py treinar -h` e `python ProjetoSVM.py prever -h`.

## 📦 Dependências

- numpy
- pandas
- scikit-learn
- librosa
- joblib

## 🧠 Como Funciona

1. **Divisão em trechos:** cada música de 30 s é cortada em 10 trechos de 3 s. Assim o modelo tem 10 vezes mais exemplos para aprender, e cada trecho representa um momento da música (refrão, solo, introdução...).
2. **Extração de características:** para cada trecho são calculadas a média e o desvio padrão de:
   - 20 MFCCs (timbre);
   - 12 coeficientes de chroma (harmonia e notas);
   - contraste espectral, centroide, largura de banda, rolloff e planicidade espectral;
   - taxa de cruzamento por zero e energia (RMS);
   
   além do andamento estimado (BPM). Isso gera 91 características por trecho.
3. **Separação em treino (80%) e teste (20%) por música:** todos os trechos de uma música ficam do mesmo lado. Se trechos da mesma faixa caíssem no treino e no teste, o modelo seria avaliado com músicas que já ouviu e a acurácia sairia inflada.
4. **Busca de hiperparâmetros:** `GridSearchCV` testa combinações de `C` e `gamma` do SVM com validação cruzada `StratifiedGroupKFold`, que também mantém os trechos de cada música juntos. A normalização (`StandardScaler`) fica dentro de um `Pipeline`, então é ajustada só com os dados de treino de cada etapa.
5. **Votação por música:** o SVM classifica cada trecho, e o gênero da música é o de maior pontuação média entre os seus trechos.
6. **Avaliação** no conjunto de teste: acurácia por trecho e por música, relatório de classificação e matriz de confusão (por música).
7. **Modelo final:** treinado com todas as faixas, com os melhores hiperparâmetros e probabilidades calibradas, e salvo em `modelo_svm.joblib`. O comando `prever` corta a música informada (até 3 minutos) em trechos do mesmo tamanho e tira a média das probabilidades.

Arquivos que não puderem ser lidos (o GTZAN tem um corrompido, `jazz.00054.wav`) são ignorados com um aviso.

## 📈 Resultados Esperados

Ao rodar o treino, você verá no terminal:

- O progresso da extração de características;
- Os melhores hiperparâmetros e a acurácia na validação cruzada;
- A acurácia no conjunto de teste, por trecho e por música (a por música é a que importa);
- O relatório de classificação com precisão, recall e F1-score para cada gênero;
- A matriz de confusão, que mostra quais gêneros o modelo confunde entre si (por exemplo, rock com metal ou country).

---

🖤 **Obrigada por visitar este repositório!**

