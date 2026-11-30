# Importação das bibliotecas utilizadas na verificação de ausentes e outliers
import numpy as np
from sklearn.datasets import load_breast_cancer
from .corruption import injetar_ausentes, injetar_outliers

# Carregamento do dataset Breast Cancer e criação de uma cópia
X = load_breast_cancer().data
X_antes = X.copy()
rng = np.random.default_rng(42)

print("=== Valores ausentes (taxa pedida de 20%) ===")
alto = X[:, 0] > np.median(X[:, 0])

# Comparação da geração dos valores ausentes pelos mecanismos MCAR, MAR e MNAR
for mec in ["MCAR", "MAR", "MNAR"]:
    Xc = injetar_ausentes(X, 0.2, mec, rng)
    falta = np.isnan(Xc)

    print(f"\n{mec}")
    print(f"  taxa observada: {falta.mean():.3f}")
    print(f"  falta (coluna 1+) em linhas de coluna 0 ALTA: {falta[alto][:, 1:].mean():.3f}")
    print(f"  falta (coluna 1+) em linhas de coluna 0 BAIXA: {falta[~alto][:, 1:].mean():.3f}")
    print(f"  média da coluna 0: real {X[:, 0].mean():.3f} | observada {np.nanmean(Xc[:, 0]):.3f}")

# Teste da injeção de outliers com taxa de 10%
print("\n=== Outliers (taxa pedida de 10%) ===")

Xo, eh = injetar_outliers(X, 0.1, rng)
print(f"Linhas marcadas como outlier: {eh.sum()} de {len(X)}")
print(f"Células alteradas: {(Xo != X).sum()}")

# Verificação se o dataset original permaneceu intacto após os testes
print("\n=== Original intacto? ===")
print(np.array_equal(X, X_antes))
    