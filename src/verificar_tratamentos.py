# Importação das bibliotecas utilizadas na verificação de cada tratamento
import numpy as np
from sklearn.datasets import load_breast_cancer
from .corruption import injetar_ausentes, injetar_outliers
from .treatments import (ESTRATEGIAS_AUSENTES, ESTRATEGIAS_OUTLIERS, tratar_ausentes, tratar_outliers, winsorizar, limites_iqr)

# Carregamento do dataset Breast Cancer
dados = load_breast_cancer()
X, y = dados.data, dados.target
rng = np.random.default_rng(42)

# Testa as estratégias de tratamento de valores ausentes
print("=== Valores ausentes: 5% de células vazias (MCAR) ===")
Xc = injetar_ausentes(X, 0.05, "MCAR", rng)

print(f"Linhas originais: {len(X)}")
for estrategia in ESTRATEGIAS_AUSENTES:
    Xt, yt = tratar_ausentes(estrategia, Xc, y)
    print(f"  {estrategia:18s} linhas: {len(Xt):3d}  |  NaN restantes: {int(np.isnan(Xt).sum())}"
          f"  |  X e y do mesmo tamanho: {len(Xt) == len(yt)}")

# Compara as estratégias de tratamento de outliers nos dados originais
print(f"\n=== Outliers: nos dados LIMPOS (0% injetado) ===")
for estrategia in ESTRATEGIAS_OUTLIERS:
    Xt, yt, robusto = tratar_outliers(estrategia, X, y)
    removidas = (1 - len(Xt) / len(X)) * 100
    print(f"  {estrategia:18s} linhas removidas: {removidas:5.1f}%  |  RobustScaler: {robusto}")

# Verifica se a winsorização limita os valores extremos
print(f"\n=== Winsorização: o recorte funciona? ===")
Xo, _ = injetar_outliers(X, 0.1, rng)
Xw = winsorizar(Xo)
inferior, superior = limites_iqr(Xo)
print(f"  Maior valor da coluna 0 antes: {Xo[:, 0].max():.1f}  |  depois: {Xw[:, 0].max():.1f}")
print(f"  Limite superior da coluna 0: {superior[0]:.1f}")
print(f"  Linhas preservadas: {len(Xw)} de {len(Xo)}")
