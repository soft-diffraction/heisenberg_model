"""Gráficos de dispersão (eixo x em escala log) de sigma_total e sigma_elástico.

Lê data/processed/*.csv (gerados por processa_pdg.py) e salva PNGs em figs/.

Pedidos do professor (reunião de 19/10/2026):
  - pp: destacar com símbolos diferentes os dados do TOTEM e do ATLAS (LHC), tudo no mesmo gráfico;
  - pp: dados de raios cósmicos "apagados" (mais transparentes), pois têm erro grande e dependem de modelo;
  - sigma_el: escala vertical maior (até 50 mb) e sem os pontos de baixo sqrt(s) com erro grande.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Layout de artigo (reunião de 12/11/2026): fonte no estilo do LaTeX (Computer Modern), rótulos e números dos eixos
# grandes, sem título no gráfico (quem descreve a figura é a legenda do artigo). Vale para todos os scripts que
# importam este módulo.
plt.rcParams.update({
    "font.family": ["cmr10", "DejaVu Serif"],   # cmr10 = Computer Modern; DejaVu só cobre letras acentuadas
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 11,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})
ROTULO_SIGMA_TOT = r"$\sigma_{\mathrm{tot}}$ (mb)"
ROTULO_SIGMA_EL = r"$\sigma_{\mathrm{el}}$ (mb)"
ROTULO_RAIZ_S = r"$\sqrt{s}$ (GeV)"

RAIZ = Path(__file__).resolve().parent.parent
PASTA_DADOS = RAIZ / "data" / "processed"
PASTA_FIGS = RAIZ / "figs"

ROTULOS_Y = {"total": ROTULO_SIGMA_TOT, "elastic": ROTULO_SIGMA_EL}

# Experimentos de raios cósmicos no sigma_total do pp (identificados pelo nome na referência do PDG).
# AIELLI = ARGO-YBJ, HONDA = Akeno, BALTRUSAITIS = Fly's Eye, ABREU = Auger, ABBASI = Telescope Array.
RAIOS_COSMICOS = ("AIELLI", "HONDA", "BALTRUSAITIS", "ABREU", "ABBASI")

ALPHA_NORMAL = 0.85
ALPHA_APAGADO = 0.3

# (cor, marcador, tamanho, rótulo) de cada grupo
# rótulos curtos (reunião de 12/11): dado de energia muito alta é pp, então ATLAS, TOTEM e raios cósmicos vão sem "pp"
EST_PP = dict(color="#1f77b4", marker="o", ms=3.5, label="pp")
EST_TOTEM = dict(color="#2ca02c", marker="^", ms=6, label="TOTEM")
EST_ATLAS = dict(color="#ff7f0e", marker="D", ms=5, label="ATLAS")
EST_COSMICO = dict(color="#1f77b4", marker="o", ms=3.5, label=r"Raios c$\acute{o}$smicos")
EST_PBARP = dict(color="#d62728", marker="s", ms=3.5, label=r"$\mathrm{\bar{p}p}$")


def grupo_pp(ref):
    """Classifica uma linha do pp pelo nome do experimento (primeira palavra da referência)."""
    nome = ref.split()[0]
    if nome == "TOTEM":
        return "totem"
    if nome == "ATLAS":
        return "atlas"
    if nome in RAIOS_COSMICOS:
        return "cosmico"
    return "outros"


def desenha(ax, d, est, alpha=ALPHA_NORMAL):
    if d.empty:
        return
    ax.errorbar(d["sqrt_s"], d["sigma"], yerr=[d["erro_menos"], d["erro_mais"]], fmt=est["marker"],
                color=est["color"], label=est["label"], ms=est["ms"], lw=0.8,
                capsize=0, alpha=alpha)


def grafico(tipo):
    fig, ax = plt.subplots(figsize=(8, 5.6))

    pp = pd.read_csv(PASTA_DADOS / f"pp_{tipo}.csv")
    pbarp = pd.read_csv(PASTA_DADOS / f"pbarp_{tipo}.csv")
    # descarte de baixo sqrt(s) com erro grande (só existe marcado no sigma_elástico)
    pp = pp[~pp["descartar_ruido"]]
    pbarp = pbarp[~pbarp["descartar_ruido"]]

    pp = pp.assign(grupo=pp["referencia"].map(grupo_pp))
    desenha(ax, pbarp, EST_PBARP)
    desenha(ax, pp[pp["grupo"] == "outros"], EST_PP)
    desenha(ax, pp[pp["grupo"] == "cosmico"], EST_COSMICO, alpha=ALPHA_APAGADO)
    desenha(ax, pp[pp["grupo"] == "atlas"], EST_ATLAS, alpha=1.0)
    desenha(ax, pp[pp["grupo"] == "totem"], EST_TOTEM, alpha=1.0)

    ax.set_xscale("log")
    if tipo == "elastic":
        ax.set_ylim(0, 50)   # escala maior, para comparar visualmente com o sigma_total
    ax.set_xlabel(ROTULO_RAIZ_S)
    ax.set_ylabel(ROTULOS_Y[tipo])
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left" if tipo == "total" else "lower right")
    fig.tight_layout()
    PASTA_FIGS.mkdir(exist_ok=True)
    saida = PASTA_FIGS / f"sigma_{tipo}.png"
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)
    return fig


if __name__ == "__main__":
    for tipo in ("total", "elastic"):
        grafico(tipo)
