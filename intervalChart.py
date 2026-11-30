import numpy as np
import matplotlib.pyplot as plt


def plot_prediction_interval(intervals, y_real, X=None, ax=None, media = None):
    """
    Plota os intervalos de predição do GLM e os valores reais.

    Parameters
    ----------
    intervals : tuple of array-like
        Tupla (inf, sup) retornada por model.predict(X).
    y_real : array-like
        Valores reais da variável resposta.
    X : array-like or None, default=None
        Valores da única variável explicativa. Se None, usa o índice
        das observações no eixo x.
    ax : matplotlib.axes.Axes or None, default=None
        Eixo onde o gráfico será desenhado. Se None, cria uma figura.

    Returns
    -------
    matplotlib.axes.Axes
        Eixo contendo o gráfico.
    """
    inf, sup = (np.asarray(v).reshape(-1) for v in intervals)
    y_real = np.asarray(y_real).reshape(-1)

    if not (len(inf) == len(sup) == len(y_real)):
        raise ValueError("inf, sup e y_real devem ter o mesmo tamanho.")

    if X is None:
        x = np.arange(len(y_real))
        xlabel = "Observação"
    else:
        X = np.asarray(X)
        if X.ndim == 2:
            if X.shape[1] != 1:
                raise ValueError("X deve ter apenas uma variável explicativa.")
            x = X[:, 0]
        elif X.ndim == 1:
            x = X
        else:
            raise ValueError("X deve ser um vetor ou uma matriz com uma coluna.")

        if len(x) != len(y_real):
            raise ValueError("X e y_real devem ter o mesmo tamanho.")

        xlabel = "X"

    order = np.argsort(x)
    x, inf, sup, y_real = x[order], inf[order], sup[order], y_real[order]

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    ax.fill_between(
        x, inf, sup,
        alpha=0.15,
        color="blue",
        label="Intervalo de predição"
    )
    ax.plot(x, inf, color="teal", linewidth=1)
    ax.plot(x, sup, color="teal", linewidth=1)
    ax.plot(x, y_real, color="gray", linewidth=1, alpha=0.7)
    ax.scatter(x, y_real, color="black", s=12, label="Valores reais", zorder=3)
    if media is not None:
        ax.scatter(x, media, color="red", s=12, label=r"Média $g^{-1}(\eta$) prevista", zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("y")
    ax.set_title("Intervalos de predição e valores reais")
    ax.legend()
    ax.grid(alpha=0.2)

    return ax