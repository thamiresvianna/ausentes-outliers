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
    figura.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.12, hspace=0.25, wspace=0.25)
    figura.savefig(caminho)
    plt.close(figura)

# Função para a construção de mapa de calor com a variação do desempenho das estratégias de imputação
def grafico_mapa_calor(ausentes, caminho):
    ordem = ["Média", "Mediana", "KNN", "Iterativa (MICE)"]
    figura, eixos = plt.subplots(1, 2, figsize=(10, 3.0))

    for eixo, dataset in zip(eixos, ausentes.dataset.unique()):
        dados = ausentes[ausentes.dataset == dataset]
        tarefa = dados.tarefa.iloc[0]
        metrica = METRICA[tarefa]

        referencia = dados[dados.taxa == 0].groupby("modelo")[metrica].mean().mean()
        tabela = (dados[dados.taxa == 0.2].groupby(["estrategia", "mecanismo"])[metrica].mean().unstack())

        variacao = (tabela - referencia) / referencia * 100
        if tarefa == "reg":
            variacao = -variacao
        variacao = variacao.reindex(ordem)[["MCAR", "MAR", "MNAR"]]

        limite = np.nanmax(np.abs(variacao.values))
        imagem = eixo.imshow(variacao.values, cmap="RdBu", vmin=-limite, vmax=limite, aspect="auto")

        eixo.set_xticks(range(3), variacao.columns)
        eixo.set_yticks(range(len(variacao)), variacao.index)
        eixo.grid(False)

        for (linha, coluna), valor in np.ndenumerate(variacao.values):
            cor = "white" if abs(valor) > 0.55 * limite else TEXTO
            eixo.text(coluna, linha, f"{valor:+.1f}%", ha="center", va="center", fontsize=8, color=cor)

        eixo.set_title(f"{dataset}\nvariação de {metrica} vs. treino limpo (20% ausentes)", fontsize=9)
        figura.colorbar(imagem, ax=eixo, fraction=0.04, label="% (positivo = melhor)")

    figura.tight_layout()
    figura.savefig(caminho)
    plt.close(figura)

# Função para a construção das figuras para comparar o desempenho dos modelos após o tratamento de outliers
def grafico_outliers(outliers, dataset, caminho):
    dados_dataset = outliers[outliers.dataset == dataset]
    tarefa = dados_dataset.tarefa.iloc[0]
    metrica = METRICA[tarefa]
    dica = "maior é melhor" if tarefa == "clf" else "menor é melhor"

    modelos = list(dados_dataset.modelo.unique())
    estrategias = list(dados_dataset.estrategia.unique())

    figura, eixos = plt.subplots(1, len(modelos), figsize=(10, 3.2))

    for i, modelo in enumerate(modelos):
        eixo = eixos[i]

        for k, est in enumerate(estrategias):
            media = (dados_dataset[(dados_dataset.modelo == modelo) & (dados_dataset.estrategia == est)]).groupby("taxa")[metrica].mean()
            estilo = "--" if est == "RobustScaler" else "-"
            eixo.plot(media.index * 100, media.values, marker=MARCADORES[k], color=PALETA[k], lw=2, ms=5, ls=estilo, label=est)

        eixo.set_title(modelo, fontweight="bold")
        eixo.set_xlabel("% de linhas com outliers no treino")

        if i == 0:
            eixo.set_ylabel(metrica)

    figura.suptitle(f"{dataset}: {metrica} no teste por tratamento de outliers ({dica})", y=1.02)
    elementos_legenda, textos_legenda = eixos[0].get_legend_handles_labels()
    figura.legend(elementos_legenda, textos_legenda, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    figura.tight_layout()
    figura.subplots_adjust(bottom=0.32)
    figura.savefig(caminho)
    plt.close(figura)

# Função para a construção das figuras das linhas removidas por cada método
def grafico_linhas_removidas(outliers, caminho):
    metodos = ["Z-score (remoção)", "IQR (remoção)", "Isolation Forest"]
    dados = outliers[outliers.estrategia.isin(metodos)]
    dados = dados.drop_duplicates(["dataset", "repeticao", "taxa", "estrategia"])
    dados = dados.assign(removidas=(1 - dados.linhas_treino / dados.linhas_treino_orig) * 100)

    figura, eixos = plt.subplots(1, 2, figsize=(9, 3), sharey=True)

    for eixo, dataset in zip(eixos, dados.dataset.unique()):
        eixo.set_axisbelow(True)
        parte = dados[dados.dataset == dataset]
        taxas = sorted(parte.taxa.unique())
        largura = 0.8 / len(metodos)

        for k, metodo in enumerate(metodos):
            media = (parte[parte.estrategia == metodo].groupby("taxa").removidas.mean().reindex(taxas))
            x = np.arange(len(taxas)) + (k - 1) * largura
            eixo.bar(x, media.values, width=largura - 0.02, color=PALETA[k + 1], label=metodo)

        eixo.plot(np.arange(len(taxas)), [taxa * 100 for taxa in taxas], "k--", lw=1.2, label="Outliers realmente injetados")
        eixo.set_xticks(np.arange(len(taxas)), [f"{taxa * 100:.0f}%" for taxa in taxas])
        eixo.set_xlabel("% de linhas com outliers injetados")
        eixo.set_title(dataset.split(" (")[0], fontweight="bold")

    eixos[0].set_ylabel("% de linhas removidas do treino")
    elementos_legenda, textos_legenda = eixos[0].get_legend_handles_labels()
    figura.legend(elementos_legenda, textos_legenda, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    figura.suptitle("Quantas linhas cada método de remoção descarta", y=1.02)
    figura.tight_layout()
    figura.subplots_adjust(bottom=0.28)
    figura.savefig(caminho)
    plt.close(figura)


# Função para a construção da figura do cenário combinado (ausentes + outliers)
def grafico_combinado(combinado, caminho):
    figura, eixos = plt.subplots(1, 2, figsize=(10, 4.2))

    for i, dataset in enumerate(combinado.dataset.unique()):
        eixo = eixos[i]
        dados_dataset = combinado[combinado.dataset == dataset]
        tarefa = dados_dataset.tarefa.iloc[0]
        metrica = METRICA[tarefa]
        dica = "maior é melhor" if tarefa == "clf" else "menor é melhor"

        pipelines = list(dados_dataset.pipeline.unique())
        modelos = list(dados_dataset.modelo.unique())
        deslocamento = 0.22

        for k, modelo in enumerate(modelos):
            grupos = dados_dataset[dados_dataset.modelo == modelo].groupby("pipeline")[metrica]
            media = grupos.mean().reindex(pipelines)
            intervalo = (1.96 * grupos.std() / np.sqrt(grupos.count())).reindex(pipelines)
            y = np.arange(len(pipelines)) + (k - 1) * deslocamento
            eixo.errorbar(media.values, y, xerr=intervalo.values, fmt=MARCADORES[k], color=PALETA[k], ms=6, lw=1.5, capsize=0, label=modelo)

        eixo.axhspan(-0.5, 0.5, color=GRADE, alpha=0.5, zorder=0)
        eixo.set_yticks(np.arange(len(pipelines)), pipelines if i == 0 else [""] * len(pipelines))
        eixo.set_ylim(len(pipelines) - 0.5, -0.5)
        eixo.grid(axis="y", visible=False)
        eixo.set_xlabel(f"{metrica} no teste ({dica})")
        eixo.set_title(dataset, fontweight="bold")

    elementos_legenda, textos_legenda = eixos[0].get_legend_handles_labels()
    textos_legenda[0] = "Regressão Logística / Linear"
    figura.legend(elementos_legenda, textos_legenda, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    figura.suptitle("Cenário combinado: 20% de ausentes (MCAR) + 10% de linhas com outliers\n"
                    f"(ponto = média de {combinado.repeticao.nunique()} repetições; "
                    "barra = intervalo de confiança de 95%)", y=1.02)
    figura.tight_layout()
    figura.subplots_adjust(bottom=0.2)
    figura.savefig(caminho)
    plt.close(figura)
