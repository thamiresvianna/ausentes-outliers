# Importação das bibliotecas utilizadas na análise dos dados
from __future__ import annotations
import numpy as np

# Função auxiliar dos pesos
def _pesos_por_posto(valores):
    posto = valores.argsort().argsort()
    return (posto + 1) / len(valores)

# Função para injetar valores ausentes nos datasets
def injetar_ausentes(X, taxa, mecanismo, rng):
    X = X.astype(float).copy()
    num_linhas, num_colunas = X.shape

    if taxa <= 0:
        return X
    
    # Criação de máscaras de MCAR, MAR, MNAR
    if mecanismo == "MCAR":
        mascara = rng.random((num_linhas, num_colunas)) < taxa
        
    elif mecanismo == "MAR":
        mascara = np.zeros((num_linhas, num_colunas), dtype=bool)
        pesos = _pesos_por_posto(X[:, 0])
        probabilidade = np.clip(2 * taxa * pesos, 0, 1)

        for j in range(1, num_colunas):
            mascara[:, j] = rng.random(num_linhas) < probabilidade

    elif mecanismo == "MNAR":
        mascara = np.zeros((num_linhas, num_colunas), dtype=bool)
         
        for j in range(num_colunas):
            pesos = _pesos_por_posto(X[:, j])
            probabilidade = np.clip(2 * taxa * pesos, 0, 1)
            mascara[:, j] = rng.random(num_linhas) < probabilidade

    else:
        raise ValueError(f"Mecanismo desconhecido: {mecanismo}")

    # Realizar a garantia de que nenhuma linha fique completamente vazia
    vazias = mascara.all(axis=1)

    if vazias.any():
        colunas_salvas = rng.integers(0, num_colunas, size=vazias.sum())
        mascara[np.where(vazias)[0], colunas_salvas] = False

    X[mascara] = np.nan
    return X

# Função para injetar outliers nos datasets
def injetar_outliers(X, taxa, rng, frac_colunas=0.3, baixo=5.0, alto=10.0):
    X = X.astype(float).copy()
    num_linhas, num_colunas = X.shape
    eh_outlier = np.zeros(num_linhas, dtype=bool)

    if taxa <= 0:
        return X, eh_outlier

    media = np.nanmean(X, axis=0)
    desvio = np.nanstd(X, axis=0)

    linhas = rng.choice(num_linhas, size=max(1, int(round(taxa * num_linhas))), replace=False)
    k = max(1, int(round(frac_colunas * num_colunas)))

    for i in linhas:
        colunas = rng.choice(num_colunas, size=k, replace=False)
        sinal = rng.choice([-1.0, 1.0], size=k)
        magnitude = rng.uniform(baixo, alto, size=k)
        X[i, colunas] = media[colunas] + sinal * magnitude * desvio[colunas]

    eh_outlier[linhas] = True
    return X, eh_outlier
