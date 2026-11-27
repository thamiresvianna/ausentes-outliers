# Importação das bibliotecas utilizadas na análise dos dados
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes

# Função de explorar e apresentar as características dos dados como tabela
def explorar(nome, loader, tarefa):
    dados = loader(as_frame=True)
    X, y = dados.data, dados.target

    print("\n" + "=" * 60)
    print(nome)
    print("=" * 60)

    # Verificação da quantidade de registros, colunas e valores ausentes
    print("\n--- Estrutura dos dados ---")
    print(f"Formato: {X.shape[0]} linhas x {X.shape[1]} colunas")
    print(f"Total de valores ausentes: {int(X.isnull().sum().sum())}")

    # Análise da variável alvo
    print("\n--- Variável alvo ---")

    if tarefa == "classificacao":
        print("Classes:", y.value_counts().to_dict())

        proporcao_benignos = y.mean()
        f1 = 2 * proporcao_benignos/(1 + proporcao_benignos)

        print(f"Fração de benignos: {proporcao_benignos:.3f}")
        print(f"F1 do chute 'sempre benigno': {f1:.3f}")
    else:
        print("Alvo (resumo):", y.describe().round(1).to_dict())

    # Verificação da escala das colunas
    desvios = X.std()

    print("\n--- Escala dos atributos ---")
    print(f"Menor valor: {X.min().min():.4g}  |  Maior valor: {X.max().max():.4g}")
    print(f"Desvio-padrão por coluna: de {desvios.min():.4g} a {desvios.max():.4g}")

    # Cálculo da assimetria
    assimetria = X.skew().sort_values(ascending=False)

    print("\n--- Assimetria ---")
    print(f"Colunas com |assimetria| > 1: {(assimetria.abs() > 1).sum()} de {X.shape[1]}")
    print(f"Mais assimétrica: {assimetria.index[0]} ({assimetria.iloc[0]:.2f})")

    # Identificação de valores fora do intervalo IQR
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    fora_intervalo = (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)

    print("\n--- Outliers pelo IQR ---")
    print(f"Linhas com algum valor fora do IQR: {fora_intervalo.any(axis=1).mean() * 100:.1f}%")

    # Análise da correlação entre os atributos
    correlacao = X.corr().abs()
    triangulo = np.triu(np.ones(correlacao.shape), k=1).astype(bool)
    pares = correlacao.where(triangulo).stack().sort_values(ascending=False)

    print("\n--- Correlação ---")
    print(f"Par mais correlacionado: {pares.index[0][0]} x {pares.index[0][1]} = {pares.iloc[0]:.3f}")
    print(f"Pares com correlação > 0,8: {(pares > 0.8).sum()}")

# Executar a exploração dos dois datasets
if __name__ == "__main__":
    explorar("Breast Cancer (classificação)", load_breast_cancer, "classificacao")
    explorar("Diabetes (regressão)", load_diabetes, "regressao")
