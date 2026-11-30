"""Figura da Seção 3 (teoria de Regge): (a) gráfico de Chew-Frautschi; (b) decomposição de sigma_tot
em Pomeron e Reggeon no ajuste de Donnachie e Landshoff (1992).

Uso:  python figuras_artigo/fig_regge.py   ->  figs/artigo/fig_regge.pdf (requer LaTeX)
Massas: Review of Particle Physics (PDG), valores médios. Ajuste DL: PLB 296, 227 (1992),
sigma(pp) = 21,70 s^0,0808 + 56,08 s^-0,4525 mb e sigma(pbar p) = 21,70 s^0,0808 + 98,39 s^-0,4525 mb.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
AZUL, LARANJA, VERDE, ROXO = "#2a78d6", "#eb6834", "#1baf7a", "#8b5cc4"
CINZA = "#555555"
mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}\usepackage[T1]{fontenc}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 7.8, "legend.frameon": False,
    "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# (nome LaTeX, massa em GeV, spin J)
MESONS = [(r"\rho", 0.7753, 1), (r"\omega", 0.7827, 1), (r"a_2", 1.3182, 2), (r"f_2", 1.2754, 2),
          (r"\rho_3", 1.6888, 3), (r"\omega_3", 1.667, 3), (r"a_4", 1.967, 4), (r"f_4", 2.018, 4)]


def painel_cf(a):
    m2 = np.array([m ** 2 for _, m, _ in MESONS])
    J = np.array([j for _, _, j in MESONS])
    al1, al0 = np.polyfit(m2, J, 1)
    t = np.linspace(-1.0, 4.6, 50)
    a.axvspan(-1.0, 0.0, color="#eeeeee", zorder=0)
    a.text(-0.5, 4.9, r"espalhamento, $t<0$", ha="center", va="top", rotation=90, fontsize=7.8, color=CINZA)
    a.text(2.3, 5.15, r"part\'iculas: $t=m^2$", ha="center", va="top", fontsize=7.8, color=CINZA)
    a.plot(t, al0 + al1 * t, "-", color=AZUL, lw=1.2, zorder=2)
    a.plot(t, 1.08 + 0.25 * t, "--", color=VERDE, lw=1.3, zorder=2)
    a.plot(m2, J, "o", ms=4.0, color=AZUL, mec="white", mew=0.6, zorder=4)
    for j in sorted(set(J)):
        nomes = [n for n, _, jj in MESONS if jj == j]
        xm = min(m ** 2 for _, m, jj in MESONS if jj == j)
        if j == 1:   # à esquerda, o rótulo cairia sobre o intercepto do Pomeron
            xM = max(m ** 2 for _, m, jj in MESONS if jj == j)
            a.text(xM + 0.12, j - 0.17, "$" + ",\\,".join(nomes) + "$", ha="left", va="center", fontsize=7.8)
        else:
            a.text(xm - 0.13, j, "$" + ",\\,".join(nomes) + "$", ha="right", va="center", fontsize=7.8)
    a.plot([0, 0], [al0, 1.08], "o", ms=4.2, mfc="white", zorder=5,
           mec=CINZA, mew=0.9)
    a.annotate(rf"$\alpha_{{\mathbb{{R}}}}(0)\approx{al0:.2f}$".replace(".", "{,}"), xy=(0, al0), xytext=(0.35, -0.35),
               fontsize=8, color=AZUL, arrowprops=dict(arrowstyle="-", color=AZUL, lw=0.6))
    a.annotate(r"$\alpha_{\mathbb{P}}(0)\approx1{,}08$", xy=(0, 1.08), xytext=(-0.95, 1.75), fontsize=8,
               color=VERDE, arrowprops=dict(arrowstyle="-", color=VERDE, lw=0.6))
    a.text(3.4, 1.08 + 0.25 * 3.4 - 0.45, r"Pomeron", color=VERDE, fontsize=8, ha="center")
    a.text(0.15, 3.75, r"Reggeon ($\rho$, $\omega$, $f_2$, $a_2$)", color=AZUL, fontsize=8, ha="left")
    a.axvline(0, color="#bbbbbb", lw=0.5, zorder=1)
    a.set_xlim(-1.0, 4.6)
    a.set_ylim(-0.6, 5.3)
    a.set_xlabel(r"$t=m^2$ (GeV$^2$)")
    a.set_ylabel(r"spin $J=\alpha(t)$")
    a.set_title(r"(a) gr\'afico de Chew--Frautschi", loc="left", pad=3, fontsize=9)
    return al0, al1


def painel_dl(a):
    rs = np.logspace(np.log10(4.0), np.log10(3e4), 400)
    s = rs ** 2
    pom = 21.70 * s ** 0.0808
    reg_pp, reg_pbp = 56.08 * s ** -0.4525, 98.39 * s ** -0.4525
    d = pd.read_csv(RAIZ / "data" / "base_sqrts_ge_5GeV" / "base_completa.csv")
    d["nome"] = d.referencia.str.split().str[0]
    cosm = d.nome.isin(("AIELLI", "HONDA", "BALTRUSAITIS", "ABREU", "ABBASI"))
    for reac, cor, mk, rot in (("pp", AZUL, "o", r"$pp$"), ("pbarp", LARANJA, "s", r"$\bar pp$")):
        x = d[(d.reacao == reac) & (d.observavel == "sigma_tot") & ~cosm & (d.sqrt_s_GeV < 3e4)]
        a.errorbar(x.sqrt_s_GeV, x.valor, yerr=[x.erro_menos, x.erro_mais], fmt=mk, ms=2.3, color=cor,
                   mec=cor, elinewidth=0.5, capsize=0, alpha=0.55, zorder=3, label=rot)
    a.plot(rs, pom + reg_pp, "-", color=AZUL, lw=1.3, zorder=4)
    a.plot(rs, pom + reg_pbp, "-", color=LARANJA, lw=1.3, zorder=4)
    a.plot(rs, pom, "--", color=VERDE, lw=1.3, zorder=4, label=r"Pomeron, $\propto s^{0{,}08}$")
    a.plot(rs, reg_pp, ":", color=AZUL, lw=1.4, zorder=4, label=r"Reggeon ($pp$), $\propto s^{-0{,}45}$")
    a.set_xscale("log")
    a.set_xlim(4.0, 3e4)
    a.set_ylim(0, 125)
    a.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.grid(True, which="major", lw=0.3, color="#dddddd", zorder=0)
    a.set_xlabel(r"$\sqrt{s}$ (GeV)")
    a.set_ylabel(r"$\sigma_{\mathrm{tot}}$ (mb)")
    a.set_title(r"(b) Pomeron e Reggeon", loc="left", pad=3, fontsize=9)
    a.legend(loc="upper left", handlelength=2.2, borderaxespad=0.5)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.28))
    al0, al1 = painel_cf(axs[0])
    painel_dl(axs[1])
    (RAIZ / "figs" / "artigo").mkdir(parents=True, exist_ok=True)
    fig.savefig(RAIZ / "figs" / "artigo" / "fig_regge.pdf")
    print(f"trajetória dos mésons: alpha(t) = {al0:.3f} + {al1:.3f} t")


if __name__ == "__main__":
    main()
