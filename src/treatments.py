# Importação das bibliotecas utilizadas no tratamento de dados ausentes e outliers
from __future__ import annotations
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import IsolationForest

# Estratégias disponíveis para o tratamento de valores ausentes
ESTRATEGIAS_AUSENTES = ["Exclusão", "Média", "Mediana", "KNN", "Iterativa (MICE)"]

# Função para o tratamento de valores ausentes
def tratar_ausentes(estrategia, X, y, semente=0):
    if estrategia == "Exclusão":
        completas = ~np.isnan(X).any(axis=1)
        return X[completas], y[completas]

    if estrategia == "Média":
        imputador = SimpleImputer(strategy="mean")
    elif estrategia == "Mediana":
        imputador = SimpleImputer(strategy="median")
    elif estrategia == "KNN":
        imputador = KNNImputer(n_neighbors=5)
    elif estrategia == "Iterativa (MICE)":
        imputador = IterativeImputer(max_iter=10, random_state=semente)
    else:
        raise ValueError(f"Estratégia desconhecida: {estrategia}")

    return imputador.fit_transform(X), y

# Estratégias disponíveis para o tratamento de outliers
ESTRATEGIAS_OUTLIERS = ["Nenhum", "Z-score (remoção)", "IQR (remoção)", "Winsorização", "Isolation Forest", "RobustScaler"]

# Função para o cálculo dos limites inferior e superior dos atributos pelo IQR
def limites_iqr(X, k=1.5):
    if k <= 0:
        raise ValueError("O valor de k deve ser maior que zero.")
    
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

# Função para limitar os valores aos limites calculados pelo IQR
def winsorizar(X, k=1.5):
    inferior, superior = limites_iqr(X, k)
    return np.clip(X, inferior, superior)

# Função para o tratamento de outliers
def tratar_outliers(estrategia, X, y, semente=0):
    if estrategia == "Nenhum":
        return X, y, False
    
    if estrategia == "RobustScaler":
        return X, y, True
    
    if estrategia == "Winsorização":
        return winsorizar(X), y, False
    
    if estrategia == "Z-score (remoção)":
        z = np.abs((X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12))
        manter = (z <= 3).all(axis=1)
    elif estrategia == "IQR (remoção)":
        inferior, superior = limites_iqr(X)
        manter = ((X >= inferior) & (X <= superior)).all(axis=1)
    elif estrategia == "Isolation Forest":
        floresta = IsolationForest(n_estimators=200, contamination="auto", random_state=semente)
        manter = floresta.fit_predict(X) == 1
    else:
        raise ValueError(f"Estratégia desconhecida: {estrategia}")

    return X[manter], y[manter], False