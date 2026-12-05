# Importação das bibliotecas utilizadas para a verificação da instabilidade do MICE com a Regressão Linear no conjunto Diabetes
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LinearRegression, Ridge
from .corruption import injetar_ausentes
from .experiments import carregar, dividir, treinar_avaliar
from .treatments import tratar_ausentes

# Definição do caminho da pasta de resultados
RESULTADOS = Path(__file__).resolve().parent.parent / "results"

# Função para a configuração e execução dos testes de imputação e regressão 
def main():
    tarefa, X, y = carregar("Diabetes (regressão)")
    linhas = []

    for mecanismo in ["MCAR", "MNAR"]:
        for repeticao in range(20):
            X_tr, X_te, y_tr, y_te = dividir(tarefa, X, y, repeticao)

            rng = np.random.default_rng(10_000 * repeticao + 40)
            Xc = injetar_ausentes(X_tr, 0.4, mecanismo, rng)

            X_det, _ = tratar_ausentes("Iterativa (MICE)", Xc, y_tr, semente=repeticao)
            X_post = IterativeImputer(max_iter=10, random_state=repeticao, sample_posterior=True).fit_transform(Xc)

            variantes = [
                ("MICE + Regressão Linear (original)", X_det, LinearRegression()),
                ("MICE + Ridge", X_det, Ridge(alpha=1.0)),
                ("MICE posterior + Regressão Linear", X_post, LinearRegression()),
            ]

            for nome, X_imp, modelo in variantes:
                r = treinar_avaliar(tarefa, modelo, X_imp, y_tr, X_te, y_te)
                linhas.append({
                    "mecanismo": mecanismo, "repeticao": repeticao, "variante": nome,
                    "cond_imputado": np.linalg.cond(X_imp), "cond_original": np.linalg.cond(X_tr), **r
                })

    df = pd.DataFrame(linhas)
    df.to_csv(RESULTADOS / "mice_colinearidade_check.csv", index=False)

    resumo = df.groupby(["mecanismo", "variante"]).agg(
        RMSE_media=("RMSE", "mean"), RMSE_mediana=("RMSE", "median"),
        cond_imputado=("cond_imputado", "median"),
        cond_original=("cond_original", "median")
    ).round(1)
    print(resumo.to_string())

# Executar a função principal somente quando o arquivo é iniciado diretamente
if __name__ == "__main__":
    main()