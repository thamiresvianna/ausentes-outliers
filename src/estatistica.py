# Importação das bibliotecas utilizadas para os resumos e testes estatísticos
from __future__ import annotations
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

# Define a métrica utilizada em cada tipo de tarefa
METRICA = {"clf": "F1", "reg": "RMSE"}

# Função para resumir a média e o desvio por cenário
def resumir(df, chaves, metrica):
    return (df.groupby(chaves)[metrica].agg(media="mean", dp="std", n="count").reset_index())

# Função para a realização do teste de Friedman
def friedman_tabela(df, chaves, metrica, coluna="estrategia"):
    linhas = []

    for grupo, sub in df.groupby(chaves):
        grupo = grupo if isinstance(grupo, tuple) else (grupo,)
        tabela = sub.pivot_table(index="repeticao", columns=coluna, values=metrica)

        if tabela.shape[1] < 3:
            continue

        try:
            estatistica, p = friedmanchisquare(*[tabela[c] for c in tabela.columns])
        except ValueError:
            estatistica, p = float("nan"), float("nan")

        linhas.append({**dict(zip(chaves, grupo)), "estatistica": estatistica, "p_valor": p})
    return pd.DataFrame(linhas)

# Função para a realização do teste de Wilcoxon contra uma referência
def wilcoxon_contra(df, chaves, metrica, referencia, coluna="estrategia"):
    linhas = []

    for grupo, sub in df.groupby(chaves):
        grupo = grupo if isinstance(grupo, tuple) else (grupo,)
        tabela = sub.pivot_table(index="repeticao", columns=coluna, values=metrica)

        if referencia not in tabela.columns:
            continue

        for estrategia in tabela.columns:
            if estrategia == referencia:
                continue
            dif = (tabela[estrategia] - tabela[referencia]).dropna()
            p = 1.0 if (dif.abs() < 1e-9).all() else wilcoxon(dif).pvalue
            linhas.append({**dict(zip(chaves, grupo)), coluna: estrategia, "referencia": referencia, "dif_media": dif.mean(), "p_valor": p})
    
    return pd.DataFrame(linhas)