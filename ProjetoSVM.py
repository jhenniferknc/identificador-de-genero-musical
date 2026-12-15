"""Identificador de gênero musical com SVM (dataset GTZAN).

Cada música é dividida em trechos curtos (3 s por padrão). O SVM aprende a classificar
os trechos e o gênero da música é decidido combinando as previsões de todos eles.

Uso:
    python ProjetoSVM.py                      # treina com as opções padrão
    python ProjetoSVM.py treinar --dataset Data/genres_original
    python ProjetoSVM.py prever minha_musica.wav
"""

import argparse
import os
import sys
import warnings

import joblib
import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Locais onde a pasta de gêneros costuma ficar (repositório original e versão do Kaggle).
CAMINHOS_DATASET = ["genres", os.path.join("Data", "genres_original"), "genres_original"]
EXTENSOES_AUDIO = {".wav", ".au", ".mp3", ".ogg", ".flac"}

DURACAO_TREINO = 30  # segundos de áudio lidos de cada faixa do dataset
DURACAO_PREVISAO = 180  # segundos lidos de uma música no comando "prever"
SEGMENTO_PADRAO = 3.0  # duração de cada trecho, em segundos
N_MFCC = 20
SEMENTE = 42
COLUNAS_INFO = ("arquivo", "genero", "segmento", "duracao_segmento")


# --------------------------------------------------------------------------- #
# Extração de características
# --------------------------------------------------------------------------- #
def _media_desvio(nome, matriz):
    """Resume uma matriz (n_coef x n_frames) em média e desvio padrão por coeficiente."""
    matriz = np.atleast_2d(matriz)
    caracteristicas = {}
    for i, (media, desvio) in enumerate(zip(matriz.mean(axis=1), matriz.std(axis=1))):
        sufixo = f"_{i + 1}" if matriz.shape[0] > 1 else ""
        caracteristicas[f"{nome}{sufixo}_media"] = float(media)
        caracteristicas[f"{nome}{sufixo}_desvio"] = float(desvio)
    return caracteristicas


def _caracteristicas_trecho(y, sr):
    """Vetor de características (timbre, harmonia, espectro e ritmo) de um trecho de áudio."""
    stft = np.abs(librosa.stft(y))
    caracteristicas = {}
    caracteristicas.update(_media_desvio("mfcc", librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)))
    caracteristicas.update(_media_desvio("chroma", librosa.feature.chroma_stft(S=stft, sr=sr)))
    caracteristicas.update(_media_desvio("contraste", librosa.feature.spectral_contrast(S=stft, sr=sr)))
    caracteristicas.update(_media_desvio("centroide", librosa.feature.spectral_centroid(S=stft, sr=sr)))
    caracteristicas.update(_media_desvio("largura_banda", librosa.feature.spectral_bandwidth(S=stft, sr=sr)))
    caracteristicas.update(_media_desvio("rolloff", librosa.feature.spectral_rolloff(S=stft, sr=sr)))
    caracteristicas.update(_media_desvio("planicidade", librosa.feature.spectral_flatness(S=stft)))
    caracteristicas.update(_media_desvio("zcr", librosa.feature.zero_crossing_rate(y)))
    caracteristicas.update(_media_desvio("rms", librosa.feature.rms(S=stft)))

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    caracteristicas["tempo"] = float(np.atleast_1d(tempo)[0])
    return caracteristicas


def extrair_caracteristicas(caminho_arquivo, duracao_segmento, duracao_maxima):
    """Divide o áudio em trechos e retorna uma lista com as características de cada um.

    Com duracao_segmento = 0 a faixa inteira vira um único trecho.
    """
    # O librosa emite avisos inofensivos (ex.: trechos silenciosos) que poluiriam a saída.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, sr = librosa.load(caminho_arquivo, duration=duracao_maxima)
        if y.size == 0:
            raise ValueError("arquivo de áudio vazio")

        amostras = int(duracao_segmento * sr)
        n_trechos = y.size // amostras if amostras > 0 else 0
        if n_trechos == 0:  # sem divisão, ou áudio mais curto que um trecho
            trechos = [y]
        else:
            trechos = [y[i * amostras:(i + 1) * amostras] for i in range(n_trechos)]
        return [_caracteristicas_trecho(trecho, sr) for trecho in trechos]


def _extrair_seguro(caminho_arquivo, duracao_segmento):
    try:
        return caminho_arquivo, extrair_caracteristicas(caminho_arquivo, duracao_segmento, DURACAO_TREINO), None
    except Exception as erro:  # arquivos corrompidos (ex.: jazz.00054.wav no GTZAN)
        return caminho_arquivo, None, str(erro) or type(erro).__name__


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def localizar_dataset(caminho):
    if caminho:
        if not os.path.isdir(caminho):
            sys.exit(f"Pasta do dataset não encontrada: {caminho}")
        return caminho
    for candidato in CAMINHOS_DATASET:
        if os.path.isdir(candidato):
            return candidato
    sys.exit(
        "Dataset não encontrado. Baixe o GTZAN e coloque a pasta de gêneros em "
        f"{' ou '.join(CAMINHOS_DATASET)}, ou informe o caminho com --dataset."
    )


def listar_arquivos(pasta_dataset):
    """Retorna pares (caminho, gênero), usando cada subpasta como um gênero."""
    arquivos = []
    for genero in sorted(os.listdir(pasta_dataset)):
        pasta_genero = os.path.join(pasta_dataset, genero)
        if not os.path.isdir(pasta_genero):
            continue
        for nome in sorted(os.listdir(pasta_genero)):
            if os.path.splitext(nome)[1].lower() in EXTENSOES_AUDIO:
                arquivos.append((os.path.join(pasta_genero, nome), genero))
    if not arquivos:
        sys.exit(f"Nenhum arquivo de áudio encontrado em {pasta_dataset}")
    return arquivos


def _cache_valido(df, duracao_segmento):
    return (
        "duracao_segmento" in df.columns
        and not df.empty
        and np.isclose(df["duracao_segmento"].iloc[0], duracao_segmento)
    )


def carregar_caracteristicas(pasta_dataset, arquivo_cache, duracao_segmento, recalcular, n_jobs):
    """Extrai as características de todo o dataset, reaproveitando o cache em CSV se servir."""
    if arquivo_cache and os.path.exists(arquivo_cache) and not recalcular:
        df = pd.read_csv(arquivo_cache)
        if _cache_valido(df, duracao_segmento):
            print(f"Carregando características do cache: {arquivo_cache}")
            return df
        print(f"O cache {arquivo_cache} foi gerado com outra configuração; extraindo de novo.")

    arquivos = listar_arquivos(pasta_dataset)
    generos = dict(arquivos)
    total = len(arquivos)
    descricao = f"trechos de {duracao_segmento:g} s" if duracao_segmento > 0 else "faixas inteiras"
    print(f"Extraindo características de {total} arquivos em {pasta_dataset} ({descricao})...")

    linhas = []
    resultados = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_extrair_seguro)(caminho, duracao_segmento) for caminho, _ in arquivos
    )
    for i, (caminho, trechos, erro) in enumerate(resultados, start=1):
        if erro is not None:
            print(f"\n  Ignorando {caminho}: {erro}")
        else:
            for n, caracteristicas in enumerate(trechos):
                linhas.append({
                    "arquivo": caminho,
                    "genero": generos[caminho],
                    "segmento": n,
                    "duracao_segmento": duracao_segmento,
                    **caracteristicas,
                })
        print(f"\r  {i}/{total} arquivos processados", end="", flush=True)
    print()

    if not linhas:
        sys.exit("Nenhuma característica pôde ser extraída.")

    df = pd.DataFrame(linhas)
    if arquivo_cache:
        df.to_csv(arquivo_cache, index=False)
        print(f"Características salvas em {arquivo_cache}")
    return df


# --------------------------------------------------------------------------- #
# Previsão por música (combinando os trechos)
# --------------------------------------------------------------------------- #
def _pontuacoes(modelo, X):
    """Pontuação de cada classe por trecho: probabilidades, se houver, ou a função de decisão."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)
    pontos = modelo.decision_function(X)
    return np.column_stack([-pontos, pontos]) if pontos.ndim == 1 else pontos


def prever_faixas(modelo, X, faixas):
    """Gênero de cada faixa, pela média das pontuações dos seus trechos."""
    pontos = pd.DataFrame(_pontuacoes(modelo, X), columns=modelo.classes_)
    medias = pontos.groupby(np.asarray(faixas), sort=False).mean()
    return medias.idxmax(axis=1)


def _folds_por_faixa(y, faixas, n_folds):
    """Folds estratificados por gênero em que os trechos de uma faixa ficam juntos."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEMENTE)
    return list(cv.split(np.zeros(len(y)), y, groups=faixas))


# --------------------------------------------------------------------------- #
# Comandos
# --------------------------------------------------------------------------- #
def treinar(args):
    pasta_dataset = localizar_dataset(args.dataset)
    df = carregar_caracteristicas(pasta_dataset, args.cache, args.segmento, args.recalcular, args.jobs)

    colunas = [c for c in df.columns if c not in COLUNAS_INFO]
    generos = sorted(df["genero"].unique())
    genero_da_faixa = df.groupby("arquivo")["genero"].first()
    print(
        f"{len(genero_da_faixa)} faixas, {len(df)} trechos, "
        f"{len(colunas)} características, {len(generos)} gêneros."
    )

    # A divisão é feita por faixa: todos os trechos de uma música ficam no mesmo lado,
    # senão o modelo seria testado com pedaços de músicas que já viu no treino.
    faixas_treino, faixas_teste = train_test_split(
        genero_da_faixa.index, test_size=args.teste, random_state=SEMENTE, stratify=genero_da_faixa
    )
    treino = df[df["arquivo"].isin(faixas_treino)]
    teste = df[df["arquivo"].isin(faixas_teste)]
    X_treino, y_treino = treino[colunas].to_numpy(), treino["genero"].to_numpy()
    X_teste, y_teste = teste[colunas].to_numpy(), teste["genero"].to_numpy()

    # O scaler fica dentro do pipeline para ser ajustado só nos dados de treino de cada fold.
    pipeline = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf"))])
    grade = {
        "svm__C": [1, 3, 10, 30, 100],
        "svm__gamma": ["scale", 0.003, 0.01, 0.03],
    }
    n_folds = max(2, min(5, int(genero_da_faixa[faixas_treino].value_counts().min())))
    busca = GridSearchCV(
        pipeline,
        grade,
        cv=_folds_por_faixa(y_treino, treino["arquivo"].to_numpy(), n_folds),
        scoring="accuracy",
        n_jobs=args.jobs,
    )

    print("Buscando os melhores hiperparâmetros do SVM (validação cruzada)...")
    busca.fit(X_treino, y_treino)
    melhores = {k.replace("svm__", ""): v for k, v in busca.best_params_.items()}
    print(f"Melhores hiperparâmetros: {melhores}")
    print(f"Acurácia por trecho na validação cruzada: {busca.best_score_:.3f}")

    acuracia_trechos = accuracy_score(y_teste, busca.predict(X_teste))
    previsto = prever_faixas(busca.best_estimator_, X_teste, teste["arquivo"])
    real = genero_da_faixa[previsto.index]
    print(f"\nAcurácia no teste, por trecho: {acuracia_trechos:.3f}")
    print(f"Acurácia no teste, por música: {accuracy_score(real, previsto):.3f}\n")

    print("Relatório de classificação (por música):")
    print(classification_report(real, previsto, zero_division=0))
    matriz = pd.DataFrame(
        confusion_matrix(real, previsto, labels=generos), index=generos, columns=generos
    )
    print("Matriz de confusão por música (linhas = gênero real, colunas = previsto):")
    print(matriz.to_string())

    # Modelo final: mesmos hiperparâmetros, treinado com todas as faixas. A calibração
    # transforma as pontuações do SVM em probabilidades, usadas pelo comando "prever".
    X, y = df[colunas].to_numpy(), df["genero"].to_numpy()
    n_folds_final = max(2, min(5, int(genero_da_faixa.value_counts().min())))
    modelo_final = CalibratedClassifierCV(
        clone(busca.best_estimator_),
        cv=_folds_por_faixa(y, df["arquivo"].to_numpy(), n_folds_final),
        ensemble=False,
    )
    modelo_final.fit(X, y)
    joblib.dump(
        {"modelo": modelo_final, "colunas": colunas, "duracao_segmento": args.segmento},
        args.modelo,
    )
    print(f"\nModelo final (treinado com todo o dataset) salvo em {args.modelo}")


def prever(args):
    if not os.path.exists(args.modelo):
        sys.exit(f"Modelo não encontrado: {args.modelo}. Rode 'python ProjetoSVM.py treinar' antes.")
    pacote = joblib.load(args.modelo)
    modelo, colunas = pacote["modelo"], pacote["colunas"]
    duracao_segmento = pacote.get("duracao_segmento", 0)

    for caminho in args.arquivos:
        try:
            trechos = extrair_caracteristicas(caminho, duracao_segmento, DURACAO_PREVISAO)
        except Exception as erro:
            print(f"{caminho}: erro ao ler o áudio ({str(erro) or type(erro).__name__})")
            continue
        X = np.array([[t[c] for c in colunas] for t in trechos])
        probabilidades = modelo.predict_proba(X).mean(axis=0)
        ordem = np.argsort(probabilidades)[::-1][: args.top]
        print(f"{caminho} ({len(trechos)} trecho{'s' if len(trechos) > 1 else ''} analisado"
              f"{'s' if len(trechos) > 1 else ''}):")
        for i in ordem:
            print(f"  {modelo.classes_[i]:<10} {probabilidades[i]:6.1%}")


def criar_parser():
    parser = argparse.ArgumentParser(description="Identificador de gênero musical com SVM.")
    sub = parser.add_subparsers(dest="comando")

    p_treinar = sub.add_parser("treinar", help="extrai características, treina e avalia o modelo")
    p_treinar.add_argument("--dataset", help="pasta com uma subpasta por gênero (padrão: detecta)")
    p_treinar.add_argument("--segmento", type=float, default=SEGMENTO_PADRAO,
                           help="duração dos trechos em segundos; 0 usa a faixa inteira "
                                "(padrão: %(default)s)")
    p_treinar.add_argument("--cache", default="caracteristicas.csv",
                           help="CSV para guardar as características (padrão: %(default)s)")
    p_treinar.add_argument("--recalcular", action="store_true",
                           help="ignora o cache e extrai as características de novo")
    p_treinar.add_argument("--teste", type=float, default=0.2,
                           help="fração das faixas usada para teste (padrão: %(default)s)")
    p_treinar.add_argument("--modelo", default="modelo_svm.joblib",
                           help="onde salvar o modelo (padrão: %(default)s)")
    p_treinar.add_argument("--jobs", type=int, default=-1,
                           help="processos em paralelo; -1 usa todos os núcleos (padrão: %(default)s)")
    p_treinar.set_defaults(func=treinar)

    p_prever = sub.add_parser("prever", help="prevê o gênero de um ou mais arquivos de áudio")
    p_prever.add_argument("arquivos", nargs="+", help="arquivos de áudio")
    p_prever.add_argument("--modelo", default="modelo_svm.joblib",
                          help="modelo salvo pelo comando treinar (padrão: %(default)s)")
    p_prever.add_argument("--top", type=int, default=3,
                          help="quantos gêneros mais prováveis mostrar (padrão: %(default)s)")
    p_prever.set_defaults(func=prever)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["treinar", *argv]  # mantém "python ProjetoSVM.py" funcionando como antes
    args = criar_parser().parse_args(argv)
    if args.comando == "treinar" and args.segmento < 0:
        sys.exit("--segmento não pode ser negativo.")
    args.func(args)


if __name__ == "__main__":
    main()
