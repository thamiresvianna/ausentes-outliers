# Importação das bibliotecas utilizadas para os gráficos
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .estatistica import METRICA

# Definição dos estilos
PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARCADORES = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXTO, TEXTO2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight"
})

# Função para a construção das figuras da exclusão de linhas
def grafico_exclusao(ausentes, caminho):
    dados_exclusao = ausentes[ausentes.estrategia == "Exclusão"]

    dados_exclusao = dados_exclusao.drop_duplicates(["dataset", "repeticao", "mecanismo", "taxa"])
    dados_exclusao = dados_exclusao.assign(pct=dados_exclusao.linhas_treino / dados_exclusao.linhas_treino_orig * 100)

    figura, eixo = plt.subplots(figsize=(6.2, 3.2))
    k = 0

    for dataset in dados_exclusao.dataset.unique():
        for mec in ["MCAR", "MAR", "MNAR"]:
            parte = dados_exclusao[(dados_exclusao.dataset == dataset) & (dados_exclusao.mecanismo.isin([mec, "Sem ausentes"]))]
            media = parte.groupby("taxa").pct.mean()
            eixo.plot(media.index * 100, media.values, marker=MARCADORES[k], color=PALETA[k], lw=2, ms=5, label=f"{dataset.split(' (')[0]} - {mec}")
            k += 1

    eixo.set_xlabel("% de células ausentes no treino")
    eixo.set_ylabel("% de linhas que sobram")
    eixo.set_title("Exclusão de linhas: quanto do treino sobrevive")
    eixo.set_ylim(-3, 103)
    eixo.legend(fontsize=8)

    figura.tight_layout()
    figura.savefig(caminho)
    plt.close(figura)

# Função para a construção das figuras das imputações
def grafico_ausentes(ausentes, dataset, caminho):
    dados_dataset = ausentes[ausentes.dataset == dataset]
    tarefa = dados_dataset.tarefa.iloc[0]
    metrica = METRICA[tarefa]
    dica = "maior é melhor" if tarefa == "clf" else "menor é melhor"

    base = dados_dataset[dados_dataset.taxa == 0]
    mecanismos = ["MCAR", "MAR", "MNAR"]
    modelos = list(dados_dataset.modelo.unique())
    estrategias = list(dados_dataset.estrategia.unique())

    figura, eixos = plt.subplots(len(modelos), 3, figsize=(10, 2.6 * len(modelos)), sharex=True)

    for i, modelo in enumerate(modelos):
        referencia = base[base.modelo == modelo][metrica].mean()

        if tarefa == "clf":
            inferior, superior = referencia - 0.06, min(1.0, referencia + 0.02)
        else:
            inferior, superior = referencia * 0.92, referencia * 1.15

        for j, mec in enumerate(mecanismos):
            eixo = eixos[i, j]

            for k, est in enumerate(estrategias):
                parte = pd.concat([
                    base[(base.modelo == modelo) & (base.estrategia == est)],
                    dados_dataset[(dados_dataset.mecanismo == mec) & (dados_dataset.modelo == modelo) & (dados_dataset.estrategia == est)]
                ])
                media = parte.groupby("taxa")[metrica].mean()
                x, y = media.index.values * 100, media.values

                eixo.plot(x, y, marker=MARCADORES[k], color=PALETA[k], lw=2, ms=5, label=est)

                acima, abaixo = y > superior, y < inferior
                eixo.plot(x[acima], np.full(acima.sum(), superior), "^", color=PALETA[k], ms=7, clip_on=False, zorder=5)
                eixo.plot(x[abaixo], np.full(abaixo.sum(), inferior), "v", color=PALETA[k], ms=7, clip_on=False, zorder=5)

            eixo.set_ylim(inferior, superior)

            if i == 0:
                eixo.set_title(mec, fontweight="bold")
            if j == 0:
                eixo.set_ylabel(f"{modelo}\n{metrica}")
            if i == len(modelos) - 1:
                eixo.set_xlabel("% de células ausentes no treino")

    figura.suptitle(f"{dataset}: {metrica} no teste por estratégia de imputação ({dica}; média de {dados_dataset.repeticao.nunique()} repetições)\n"
                    "▲/▼ na borda = valor fora da escala do gráfico", y=1.01)
    elementos_legenda, textos_legenda = eixos[0, 0].get_legend_handles_labels()
    figura.legend(elementos_legenda, textos_legenda, loc="lower center", ncol=len(estrategias), bbox_to_anchor=(0.5, -0.02))
    figura.tight_layout()
    figura.savefig(caminho)
    plt.close(figura)