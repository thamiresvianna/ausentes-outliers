# Importação das bibliotecas utilizadas no protocolo experimental (ausentes e outliers)
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from .corruption import injetar_ausentes, injetar_outliers
from .treatments import (ESTRATEGIAS_AUSENTES, ESTRATEGIAS_OUTLIERS, tratar_ausentes, tratar_outliers, winsorizar)

# Carregamento dos datasets
DATASETS = {
    "Breast Cancer (classificação)": ("clf", load_breast_cancer),
    "Diabetes (regressão)": ("reg", load_diabetes),
}

def carregar(nome):
    tarefa, loader = DATASETS[nome]
    dados = loader()
    return tarefa, dados.data.astype(float), dados.target.astype(float)

# Função para a criação de modelos
def criar_modelos(tarefa, semente):
    if tarefa == "clf":
        return {
            "Regressão Logística": LogisticRegression(max_iter=2000),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=semente, n_jobs=-1),
        }
    
    return {
        "Regressão Linear": LinearRegression(),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=semente, n_jobs=-1),
    }

# Função para a divisão de treino/teste
def dividir(tarefa, X, y, semente):
    estratificar = y if tarefa == "clf" else None
    return train_test_split(X, y, test_size=0.3, random_state=semente, stratify=estratificar)

# Função para treinar e avaliar os modelos
def treinar_avaliar(tarefa, modelo, X_tr, y_tr, X_te, y_te, robusto=False, y_completo=None):
    reserva = len(y_tr) < 10 or (tarefa == "clf" and len(np.unique(y_tr)) < 2)
    
    if reserva:
        modelo = (DummyClassifier(strategy="most_frequent") if tarefa == "clf" else DummyRegressor(strategy="mean"))

        if y_completo is not None:
            y_tr = y_completo

        X_tr = np.zeros((len(y_tr), X_te.shape[1]))

    escalador = RobustScaler() if robusto else StandardScaler()
    pipe = make_pipeline(escalador, modelo)
    pipe.fit(X_tr, y_tr)
    previsao = pipe.predict(X_te)

    if tarefa == "clf":
        return {
            "F1": f1_score(y_te, previsao),
            "Acurácia": accuracy_score(y_te, previsao),
            "reserva": reserva
        }

    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_te, previsao))),
        "R2": r2_score(y_te, previsao),
        "reserva": reserva
    }

# Função de primeiro experimento de valores ausentes
def rodar_ausentes(repeticoes=20, taxas=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4), mecanismos=("MCAR", "MAR", "MNAR"), verbose=True):
    linhas = []

    for nome in DATASETS:
        tarefa, X, y = carregar(nome)

        for repeticao in range(repeticoes):
            X_tr, X_te, y_tr, y_te = dividir(tarefa, X, y, repeticao)

            for mecanismo in mecanismos:
                for taxa in taxas:
                    if taxa == 0 and mecanismo != mecanismos[0]:
                        continue

                    rng = np.random.default_rng(10_000 * repeticao + int(taxa * 100))
                    Xc = injetar_ausentes(X_tr, taxa, mecanismo, rng)

                    for estrategia in ESTRATEGIAS_AUSENTES:
                        Xt, yt = tratar_ausentes(estrategia, Xc, y_tr, semente=repeticao)

                        for nome_modelo, modelo in criar_modelos(tarefa, repeticao).items():
                            r = treinar_avaliar(tarefa, modelo, Xt, yt, X_te, y_te, y_completo=y_tr)
                            linhas.append({
                                "dataset": nome, "tarefa": tarefa, "repeticao": repeticao,
                                "mecanismo": mecanismo if taxa > 0 else "Sem ausentes",
                                "taxa": taxa, "estrategia": estrategia,
                                "modelo": nome_modelo, "linhas_treino": len(yt), "linhas_treino_orig": len(y_tr), **r
                            })

            if verbose:
                print(f"[ausentes] {nome} repetição {repeticao + 1}/{repeticoes}", flush=True)

    return pd.DataFrame(linhas)

# Função do segundo experimento de outliers
def rodar_outliers(repeticoes=20, taxas=(0.0, 0.05, 0.10, 0.20), verbose=True):
    linhas = []

    for nome in DATASETS:
        tarefa, X, y = carregar(nome)

        for repeticao in range(repeticoes):
            X_tr, X_te, y_tr, y_te = dividir(tarefa, X, y, repeticao)

            for taxa in taxas:
                rng = np.random.default_rng(20_000 * repeticao + int(taxa * 100))
                Xc, _ = injetar_outliers(X_tr, taxa, rng)

                for estrategia in ESTRATEGIAS_OUTLIERS:
                    Xt, yt, robusto = tratar_outliers(estrategia, Xc, y_tr, semente=repeticao)

                    for nome_modelo, modelo in criar_modelos(tarefa, repeticao).items():
                        r = treinar_avaliar(tarefa, modelo, Xt, yt, X_te, y_te, robusto=robusto, y_completo=y_tr)
                        linhas.append({
                            "dataset": nome, "tarefa": tarefa, "repeticao": repeticao,
                            "taxa": taxa, "estrategia": estrategia,
                            "modelo": nome_modelo, "linhas_treino": len(yt), "linhas_treino_orig": len(y_tr), **r
                        })

            if verbose:
                print(f"[outliers] {nome} repetição {repeticao + 1}/{repeticoes}", flush=True)

    return pd.DataFrame(linhas)

# Função auxiliar para imputar valores ausentes nos pipelines combinados
def _imputar(tipo, X, semente):
    imputadores = {
        "Média": SimpleImputer(strategy="mean"),
        "Mediana": SimpleImputer(strategy="median"),
        "KNN": KNNImputer(n_neighbors=5),
        "MICE": IterativeImputer(max_iter=10, random_state=semente)
    }
    return imputadores[tipo].fit_transform(X)

# Definição dos pipelines que combinam estratégias de tratamento de dados ausentes e outliers
PIPELINES_COMBINADOS = {
    "Média (sem tratar outliers)": lambda X, s: (_imputar("Média", X, s), False),
    "Mediana (sem tratar outliers)": lambda X, s: (_imputar("Mediana", X, s), False),
    "KNN -> Winsorização": lambda X, s: (winsorizar(_imputar("KNN", X, s)), False),
    "Winsorização -> KNN": lambda X, s: (_imputar("KNN", winsorizar(X), s), False),
    "MICE -> Winsorização": lambda X, s: (winsorizar(_imputar("MICE", X, s)), False),
    "Winsorização -> MICE": lambda X, s: (_imputar("MICE", winsorizar(X), s), False),
    "Mediana + RobustScaler": lambda X, s: (_imputar("Mediana", X, s), True),
}

# Função do terceiro experimento: ausentes e outliers juntos
def rodar_combinado(repeticoes=20, taxa_ausentes=0.2, taxa_outliers=0.1, verbose=True):
    linhas = []

    for nome in DATASETS:
        tarefa, X, y = carregar(nome)

        for repeticao in range(repeticoes):
            X_tr, X_te, y_tr, y_te = dividir(tarefa, X, y, repeticao)

            rng = np.random.default_rng(30_000 + repeticao)
            X_outliers, _ = injetar_outliers(X_tr, taxa_outliers, rng)
            Xc = injetar_ausentes(X_outliers, taxa_ausentes, "MCAR", rng)

            cenarios = [("Limpo (referência)", X_tr, False)]
            for nome_pipeline, funcao in PIPELINES_COMBINADOS.items():
                Xt, robusto = funcao(Xc, repeticao)
                cenarios.append((nome_pipeline, Xt, robusto))

            for nome_pipeline, Xt, robusto in cenarios:
                for nome_modelo, modelo in criar_modelos(tarefa, repeticao).items():
                    r = treinar_avaliar(tarefa, modelo, Xt, y_tr, X_te, y_te, robusto=robusto)
                    linhas.append({
                            "dataset": nome, "tarefa": tarefa, "repeticao": repeticao,
                            "pipeline": nome_pipeline, "modelo": nome_modelo, **r
                        })

            if verbose:
                print(f"[combinado] {nome} repetição {repeticao + 1}/{repeticoes}", flush=True)

    return pd.DataFrame(linhas)
