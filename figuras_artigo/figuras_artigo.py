"""Figuras e tabelas do artigo "O Modelo de Heisenberg e a Universalidade do Crescimento das
Seções de Choque Hadrônicas" (RBEF).

Usa a base de dados (sqrt(s) >= 5 GeV, 1105 pontos) e os parâmetros do ajuste global completo do
Gabriel (resultados/ic-difracao-main), na convenção do PDG 2016. Os parâmetros publicados pelo PDG 2016
("Plots of cross sections and related quantities") são usados apenas nas tabelas de previsões; nas
figuras 2 a 5, as curvas do PDG se sobrepõem às do ajuste e foram omitidas (revisão de 30/11/2026).

Uso (depois de `python reproduzir.py`, que gera os parâmetros do ajuste final):
    python figuras_artigo/figuras_artigo.py
Saídas: figs/artigo/*.pdf e data/processed/{chi2_grupos,previsoes_artigo,vmd}.csv
Requer LaTeX instalado (o matplotlib usa text.usetex=True), inclusive o pacote cm-super.
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent                      # raiz do repositório heisenberg_model
sys.path.insert(0, str(RAIZ / "scripts"))
import modelo_heisenberg as mh  # noqa: E402  (código do Gabriel: fórmulas, massas, sinais)

FIGS = RAIZ / "figs" / "artigo"
DADOS = RAIZ / "data" / "processed"
BASE_CSV = RAIZ / "data" / "base_sqrts_ge_5GeV" / "base_completa.csv"
FIGS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------------
# Estilo: texto em LaTeX (Computer Modern, como o revtex), marcas finas, grade discreta.
# Paleta categórica validada (CVD): azul, laranja, verde, roxo, sempre nessa ordem.
# ----------------------------------------------------------------------------------------------
AZUL, LARANJA, VERDE, ROXO = "#2a78d6", "#eb6834", "#1baf7a", "#8b5cc4"
CINZA = "#555555"
mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath,amssymb}\usepackage[T1]{fontenc}",
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "legend.frameon": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "lines.linewidth": 1.3,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
LARGURA = 7.0   # polegadas, figura de largura total (revtex onecolumn)

# ----------------------------------------------------------------------------------------------
# Parâmetros
# ----------------------------------------------------------------------------------------------
PAR = mh.le_parametros("completo", DADOS / "ajuste_completo_parametros.csv")
PDG16 = {
    "M": 2.1206, "eta1": 0.4473, "eta2": 0.5486, "lambda": 1.624, "delta": 3.063e-3,
    "pp": {"P": 34.41, "R1": 13.07, "R2": 7.394}, "pn": {"P": 34.71, "R1": 12.52, "R2": 6.66},
    "sigma": {"P": 34.7, "R1": -46.0, "R2": -48.0}, "pi": {"P": 18.75, "R1": 9.56, "R2": 1.767},
    "k": {"P": 16.360, "R1": 4.29, "R2": 3.408}, "kn": {"P": 16.31, "R1": 3.70, "R2": 1.826},
    "gp": {"R1": 0.0139}, "gg": {"R1": -4e-6}, "gd": {"R1": 0.0370},
    "pd": {"P": 64.45, "R1": 29.66, "R2": 14.94}, "pid": {"P": 36.65, "R1": 18.75, "R2": 0.341},
    "kd": {"P": 32.06, "R1": 7.70, "R2": 5.616},
}

BASE = pd.read_csv(BASE_CSV)
COSMICOS = ("AIELLI", "HONDA", "BALTRUSAITIS", "ABREU", "ABBASI")
BASE["nome"] = BASE["referencia"].str.split().str[0]
BASE["cosmico"] = BASE["nome"].isin(COSMICOS)
BASE["extra"] = BASE["origem"].str.startswith("adicionada")
# medidas do LHC (ATLAS e TOTEM), destacadas em preto nas figuras
BASE["lhc"] = BASE["nome"].isin(("ATLAS", "TOTEM", "TOTEM-COLLAB", "ANTCHEV")) & (BASE["sqrt_s_GeV"] > 1000)
PRETO = "#111111"


def sig(rs, canal, par=PAR):
    return mh.sigma_geral(rs, canal, par)


def rho(rs, canal, par=PAR):
    return mh.rho_geral(rs, canal, par)


def dados(reacao, obs="sigma_tot"):
    return BASE[(BASE.reacao == reacao) & (BASE.observavel == obs)]


def pontos(ax, d, cor, marcador, rotulo=None, cheio=True, escala=1.0, ms=3.2, alpha=1.0, z=3):
    """Pontos com barras de erro assimétricas, sem tracinhos nas pontas."""
    if len(d) == 0:
        return
    ax.errorbar(d.sqrt_s_GeV, d.valor * escala, yerr=[d.erro_menos * escala, d.erro_mais * escala],
                fmt=marcador, ms=ms, mew=0.7, color=cor, mfc=cor if cheio else "white", mec=cor,
                elinewidth=0.6, capsize=0, label=rotulo, alpha=alpha, zorder=z)


def curvas(ax, rs, canal, cor, f=sig, escala=1.0, rotulo=None):
    ax.plot(rs, f(rs, canal) * escala, "-", color=cor, lw=1.3, zorder=4, label=rotulo)


class FormatoVirgula(mpl.ticker.ScalarFormatter):
    """Marcas numéricas com vírgula decimal (padrão da RBEF)."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", "{,}")


def salvar(fig, nome):
    """Troca o ponto pela vírgula decimal nos eixos lineares e grava a figura."""
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if type(eixo.get_major_formatter()) is mpl.ticker.ScalarFormatter:
                eixo.set_major_formatter(FormatoVirgula())
    fig.savefig(FIGS / nome)


def rotulo_painel(ax, txt, **_):
    ax.set_title(txt, loc="left", pad=3, fontsize=9)


def legenda_painel(ax, loc="upper right", ncol=None):
    """Legenda dentro do quadro, num canto sem dados nem curvas (escolhido painel a painel)."""
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc=loc, ncol=ncol or len(l), handletextpad=0.15, columnspacing=0.6,
              borderaxespad=0.5, borderpad=0.2, fontsize=7.4)


def eixo_log_s(ax, xmin, xmax, marcas=None):
    """Eixo log em sqrt(s), com marcas escolhidas e rótulos em notação simples (sem rótulos menores)."""
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    if marcas is None:
        cand = [5, 10, 20, 50, 100, 200, 500]
        marcas = [m for m in cand if xmin <= m <= xmax] if xmax <= 600 else None
    if marcas is not None:
        ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(marcas))
        ax.xaxis.set_major_formatter(mpl.ticker.FixedFormatter([("%g" % m) for m in marcas]))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.grid(True, which="major", lw=0.3, color="#dddddd", zorder=0)


# ----------------------------------------------------------------------------------------------
# Figura 1: o mecanismo de Heisenberg (energia disponível x parâmetro de impacto)
# ----------------------------------------------------------------------------------------------
def fig_mecanismo():
    HBARC = 0.1973  # GeV fm
    alpha, k0, R, Mh = 0.3, 2.6, 0.9, 1.5   # ilustrativo: alpha, k0 (GeV), R = R1 + R2 (fm), massa da nuvem (GeV)
    b = np.linspace(0, 3.2, 800)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LARGURA, 2.6), gridspec_kw=dict(wspace=0.28))
    energias = [(50, AZUL, r"$\sqrt{s}=50$ GeV"), (2e3, LARANJA, r"$\sqrt{s}=2$ TeV"),
                (1e5, VERDE, r"$\sqrt{s}=100$ TeV")]
    for rs, cor, lab in energias:
        gam = np.where(b <= R, alpha, alpha * np.exp(-Mh * (b - R) / HBARC))
        a1.plot(b, gam * rs, color=cor, label=lab, zorder=3)
        bmax = R + HBARC / Mh * np.log(alpha * rs / k0)
        a1.plot([bmax, bmax], [1e-2, k0], ":", color=cor, lw=0.9)
        a1.plot(bmax, k0, "o", ms=4.5, color=cor, mec="white", mew=0.8, zorder=5)
        perfil = (b <= bmax).astype(float)
        a2.plot(b, perfil, color=cor, label=(r"%s: $b_{\max}=%.2f$ fm" % (lab, bmax)).replace(".", "{,}"), zorder=3)
    a1.axhline(k0, color=CINZA, lw=0.9, ls="--", zorder=2)
    a1.text(3.15, k0 * 1.4, r"limiar $k_0$", ha="right", va="bottom", fontsize=8.5, color=CINZA)
    a1.axvspan(0, R, color="#efefef", zorder=0)
    a1.text(R / 2, 0.25, r"n\'ucleo" "\n" r"$b\le R_1+R_2$", ha="center", va="center", fontsize=7.5, color=CINZA)
    a1.set_yscale("log")
    a1.set_ylim(1e-2, 1e6)
    a1.set_xlim(0, 3.2)
    a1.set_xlabel(r"$b$ (fm)")
    a1.set_ylabel(r"$\gamma(b)\,\sqrt{s}$ (GeV)")
    a1.legend(loc="upper right")
    rotulo_painel(a1, r"(a) energia dispon\'ivel para a produ\c{c}\~ao")
    a2.set_xlim(0, 3.2)
    a2.set_ylim(-0.04, 1.55)
    a2.set_yticks([0, 0.5, 1])
    a2.set_xlabel(r"$b$ (fm)")
    a2.set_ylabel(r"$G_{\mathrm{inel}}(b)$")
    a2.legend(loc="upper right")
    rotulo_painel(a2, r"(b) perfil de absor\c{c}\~ao (disco negro)")
    salvar(fig, "fig1_mecanismo.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 2: sigma_tot com alvos de núcleon (pp, pn, pi p, K p, K n, Sigma p)
# ----------------------------------------------------------------------------------------------
def fig_sigma_nucleon():
    fig, axs = plt.subplots(2, 3, figsize=(LARGURA, 4.9), gridspec_kw=dict(wspace=0.30, hspace=0.42))
    a = axs[0, 0]
    rs = np.logspace(np.log10(5), np.log10(2.2e5), 400)
    pp = dados("pp")
    pontos(a, pp[~pp.cosmico & ~pp.lhc], AZUL, "o", r"$pp$", ms=2.5)
    pontos(a, dados("pbarp"), LARANJA, "s", r"$\bar pp$", ms=2.5)
    pontos(a, pp[pp.cosmico], AZUL, "o", r"raios c\'osmicos", cheio=False, ms=3.0)
    pontos(a, pp[pp.lhc], PRETO, "D", r"ATLAS e TOTEM", ms=3.0, z=5)
    curvas(a, rs, "pp", AZUL)
    curvas(a, rs, "pbarp", LARANJA)
    eixo_log_s(a, 4.5, 2.5e5, marcas=[10, 1e2, 1e3, 1e4, 1e5])
    a.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    a.set_ylim(30, 265)
    a.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.6)
    rotulo_painel(a, r"(a) $\bar p(p)p$")
    paineis = [(axs[0, 1], ("pn", "pbarn"), "np", r"(b) $\bar p(p)n$", (35, 58.5), (r"$pn$", r"$\bar pn$", r"$np$"), "upper right"),
               (axs[0, 2], ("pipp", "pimp"), None, r"(c) $\pi^{\mp}p$", (21.5, 31), (r"$\pi^+p$", r"$\pi^-p$"), "upper center"),
               (axs[1, 0], ("kpp", "kmp"), None, r"(d) $K^{\mp}p$", (16.5, 25), (r"$K^+p$", r"$K^-p$"), "upper center"),
               (axs[1, 1], ("kpn", "kmn"), None, r"(e) $K^{\mp}n$", (16.5, 25), (r"$K^+n$", r"$K^-n$"), "upper center"),
               (axs[1, 2], ("sigmamp", None), None, r"(f) $\Sigma^{-}p$", (31, 43), (r"$\Sigma^-p$",), "upper center")]
    for a, (c1, c2), c3, titulo, ylim, rot, loc in paineis:
        rs = np.logspace(np.log10(5), np.log10(60), 300)
        pontos(a, dados(c1), AZUL, "o", rot[0], ms=2.7)
        curvas(a, rs, c1, AZUL)
        if c2:
            pontos(a, dados(c2), LARANJA, "s", rot[1], ms=2.7)
            curvas(a, rs, c2, LARANJA)
        if c3:
            pontos(a, dados(c3), VERDE, "^", rot[2], ms=3.0)
        eixo_log_s(a, 4.5, 60)
        a.set_ylim(*ylim)
        rotulo_painel(a, titulo)
        if c3:   # três entradas: uma por linha, no canto superior direito, vazio nesse painel
            a.legend(loc="upper right", ncol=1, handletextpad=0.2, borderaxespad=0.6)
        else:    # o canto de cada painel está em 'loc', escolhido para não cobrir dados nem curvas
            legenda_painel(a, loc=loc)
    for a in axs[1]:
        a.set_xlabel(r"$\sqrt{s}$ (GeV)")
    for a in axs[:, 0]:
        a.set_ylabel(r"$\sigma_{\mathrm{tot}}$ (mb)")
    salvar(fig, "fig2_sigma_nucleon.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 3: parâmetro rho
# ----------------------------------------------------------------------------------------------
def fig_rho():
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 2.55), gridspec_kw=dict(wspace=0.30))
    a = axs[0]
    rs = np.logspace(np.log10(5), np.log10(3e4), 400)
    rpp = dados("pp", "rho")
    pontos(a, rpp[~rpp.lhc], AZUL, "o", r"$pp$", ms=2.5)
    pontos(a, dados("pbarp", "rho"), LARANJA, "s", r"$\bar pp$", ms=2.5)
    pontos(a, rpp[rpp.lhc], PRETO, "D", r"ATLAS e TOTEM", ms=3.0, z=5)
    curvas(a, rs, "pp", AZUL, f=rho)
    curvas(a, rs, "pbarp", LARANJA, f=rho)
    eixo_log_s(a, 4.5, 3e4, marcas=[10, 1e2, 1e3, 1e4])
    a.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    a.set_ylim(-0.27, 0.36)
    a.axhline(0, color="#bbbbbb", lw=0.5, zorder=1)
    a.legend(loc="upper left", ncol=1, handletextpad=0.2, borderaxespad=0.6)
    rotulo_painel(a, r"(a) $\bar p(p)p$")
    for a, (c1, c2), titulo, rot in [(axs[1], ("pipp", "pimp"), r"(b) $\pi^{\mp}p$", (r"$\pi^+p$", r"$\pi^-p$")),
                                      (axs[2], ("kpp", "kmp"), r"(c) $K^{\mp}p$", (r"$K^+p$", r"$K^-p$"))]:
        rs = np.logspace(np.log10(5), np.log10(40), 300)
        pontos(a, dados(c1, "rho"), AZUL, "o", rot[0], ms=2.7)
        pontos(a, dados(c2, "rho"), LARANJA, "s", rot[1], ms=2.7)
        curvas(a, rs, c1, AZUL, f=rho)
        curvas(a, rs, c2, LARANJA, f=rho)
        eixo_log_s(a, 4.5, 40)
        a.axhline(0, color="#bbbbbb", lw=0.5, zorder=1)
        a.set_ylim(-0.45, 0.36)
        rotulo_painel(a, titulo)
        legenda_painel(a, loc="lower right")
    for a in axs:
        a.set_xlabel(r"$\sqrt{s}$ (GeV)")
    axs[0].set_ylabel(r"$\rho$")
    salvar(fig, "fig3_rho.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 4: alvos de dêuteron
# ----------------------------------------------------------------------------------------------
def fig_deuteron():
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 2.55), gridspec_kw=dict(wspace=0.30))
    conf = [(axs[0], ("pdeut", "pbardeut"), r"(a) $\bar p(p)d$", (r"$pd$", r"$\bar pd$"), (70, 124)),
            (axs[1], ("pipdeut", "pimdeut"), r"(b) $\pi^{\mp}d$", (r"$\pi^+d$", r"$\pi^-d$"), (41, 62)),
            (axs[2], ("kpdeut", "kmdeut"), r"(c) $K^{\mp}d$", (r"$K^+d$", r"$K^-d$"), (32, 49.5))]
    rs = np.logspace(np.log10(5), np.log10(45), 300)
    for a, (c1, c2), titulo, rot, ylim in conf:
        pontos(a, dados(c1), AZUL, "o", rot[0], ms=2.7)
        pontos(a, dados(c2), LARANJA, "s", rot[1], ms=2.7)
        curvas(a, rs, c1, AZUL)
        curvas(a, rs, c2, LARANJA)
        eixo_log_s(a, 4.5, 45)
        a.set_ylim(*ylim)
        rotulo_painel(a, titulo)
        legenda_painel(a)
        a.set_xlabel(r"$\sqrt{s}$ (GeV)")
    axs[0].set_ylabel(r"$\sigma_{\mathrm{tot}}$ (mb)")
    salvar(fig, "fig4_deuteron.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 5: fótons
# ----------------------------------------------------------------------------------------------
def fig_fotons():
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 2.55), gridspec_kw=dict(wspace=0.34))
    conf = [(axs[0], "gammap", r"(a) $\gamma p$", 1e3, r"$\sigma_{\mathrm{tot}}$ ($\mu$b)", 400, (95, 205),
             [5, 10, 20, 50, 100, 200]),
            (axs[1], "gammadeut", r"(b) $\gamma d$", 1e3, r"$\sigma_{\mathrm{tot}}$ ($\mu$b)", 9, (200, 245),
             [5, 6, 7, 8, 9]),
            (axs[2], "gammagamma", r"(c) $\gamma\gamma$", 1e6, r"$\sigma_{\mathrm{tot}}$ (nb)", 400, (150, 950),
             [5, 10, 20, 50, 100, 200])]
    for a, c, titulo, esc, ylab, xmax, ylim, marcas in conf:
        rs = np.logspace(np.log10(4.8), np.log10(xmax), 300)
        pontos(a, dados(c), AZUL, "o", None, ms=2.9, escala=esc)
        curvas(a, rs, c, AZUL, escala=esc)
        eixo_log_s(a, 4.8, xmax, marcas=marcas)
        a.set_ylim(*ylim)
        a.set_ylabel(ylab)
        a.set_xlabel(r"$\sqrt{s}$ (GeV)")
        rotulo_painel(a, titulo)
    salvar(fig, "fig5_fotons.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 6: universalidade — colapso dos processos sobre H ln^2(s/s_M)
# ----------------------------------------------------------------------------------------------
FAMILIAS = {
    r"b\'arion--n\'ucleon": (AZUL, "o", ["pp", "pbarp", "pn", "pbarn", "np", "sigmamp"]),
    r"m\'eson--n\'ucleon": (LARANJA, "s", ["pipp", "pimp", "kpp", "kmp", "kpn", "kmn"]),
    r"alvo de d\^euteron ($\div\lambda$)": (VERDE, "^", ["pdeut", "pbardeut", "pipdeut", "pimdeut", "kpdeut", "kmdeut"]),
    r"$\gamma p$ ($\div\delta$) e $\gamma d$ ($\div\delta\lambda$)": (ROXO, "D", ["gammap", "gammadeut"]),
}


def residuo(d, canal, par=PAR):
    """Parte 'universal' de sigma: Sigma = [sigma - (termos não universais)]/kappa, que deve valer H ln^2(s/s_M).
    Devolve (L = ln(s/s_M), Sigma, erro_menos, erro_mais)."""
    g, sinal, m_a, m_b, tipo = mh.CANAIS_COMPLETO[canal]
    s = d.sqrt_s_GeV.values ** 2
    x = s / (m_a + m_b + par["M"]) ** 2
    p = par[g]
    regge = p["R1"] * x ** (-par["eta1"]) + sinal * p.get("R2", 0.0) * x ** (-par["eta2"])
    lam, dl = par["lambda"], par["delta"]
    if tipo == "had":
        kap, cte = 1.0, p["P"]
    elif tipo == "deut":
        kap, cte = lam, p["P"]
    elif tipo == "gp":
        kap, cte = dl, dl * par["pp"]["P"]
    elif tipo == "gd":
        kap, cte = dl * lam, dl * par["pd"]["P"]
    else:
        kap, cte = dl ** 2, dl ** 2 * par["pp"]["P"]
    S = (d.valor.values - regge - cte) / kap
    return np.log(x), S, d.erro_menos.values / kap, d.erro_mais.values / kap


def fig_universalidade():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(LARGURA, 2.95), gridspec_kw=dict(wspace=0.25, width_ratios=[1.05, 1]))
    H = np.pi * mh.HC2 / PAR["M"] ** 2
    ordem = {AZUL: 6, LARANJA: 5, VERDE: 4, ROXO: 3}
    for a, zoom in [(a1, False), (a2, True)]:
        for nome, (cor, mk, canais) in FAMILIAS.items():
            primeiro = True
            for c in canais:
                d = dados(c)
                if c == "pp":
                    d = d[~d.cosmico]
                L, S, em, ep = residuo(d, c)
                a.errorbar(L, S, yerr=[em, ep], fmt=mk, ms=2.5, mew=0.6, color=cor, mfc=cor, mec=cor,
                           elinewidth=0.5, capsize=0, alpha=0.55 if cor == ROXO else 0.85,
                           label=nome if primeiro else None, zorder=ordem[cor])
                primeiro = False
        if not zoom:
            d = dados("pp")
            d = d[d.cosmico]
            L, S, em, ep = residuo(d, "pp")
            a.errorbar(L, S, yerr=[em, ep], fmt="o", ms=3, mew=0.7, color=AZUL, mfc="white", mec=AZUL,
                       elinewidth=0.5, capsize=0, alpha=0.85, label=r"raios c\'osmicos ($pp$)", zorder=6)
        Lg = np.linspace(0, 22, 400)
        a.plot(Lg, H * Lg ** 2, "-", color="black", lw=1.1, zorder=8,
               label=r"$H\ln^2(s/s_M^{ab})$" if not zoom else None)
    a1.set_xlim(0, 21)
    a1.set_ylim(-12, 165)
    a2.set_xlim(0, 5.2)
    a2.set_ylim(-3.5, 10)
    for a in (a1, a2):
        a.set_xlabel(r"$\ln(s/s_M^{ab})$")
        a.grid(True, lw=0.3, color="#dddddd", zorder=0)
        a.axhline(0, color="#bbbbbb", lw=0.5, zorder=1)
    a1.set_ylabel(r"$\Sigma^{ab}(s)$ (mb)")
    a1.legend(loc="upper left", handletextpad=0.3, markerscale=1.3, borderaxespad=0.3)
    rotulo_painel(a1, (r"(a) todos os processos ($H=%.4f$ mb)" % H).replace(".", "{,}"))
    rotulo_painel(a2, r"(b) amplia\c{c}\~ao da regi\~ao $\sqrt{s}\lesssim 60$ GeV")
    salvar(fig, "fig6_universalidade.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Figura 7: razões assintóticas
# ----------------------------------------------------------------------------------------------
def media(rs, c1, c2, par=PAR):
    return 0.5 * (sig(rs, c1, par) + sig(rs, c2, par))


def fig_razoes():
    fig, a = plt.subplots(figsize=(LARGURA * 0.6, 2.75))
    rs = np.logspace(np.log10(5), 8, 500)
    spp = media(rs, "pp", "pbarp")
    a.plot(rs, media(rs, "pipp", "pimp") / spp, color=AZUL,
           label=r"$\langle\sigma^{\pi p}\rangle/\langle\sigma^{pp}\rangle$")
    a.plot(rs, media(rs, "kpp", "kmp") / spp, color=LARANJA,
           label=r"$\langle\sigma^{Kp}\rangle/\langle\sigma^{pp}\rangle$")
    a.plot(rs, media(rs, "pdeut", "pbardeut") / spp / PAR["lambda"], color=VERDE,
           label=r"$\langle\sigma^{pd}\rangle/(\lambda\langle\sigma^{pp}\rangle)$")
    a.plot(rs, sig(rs, "gammap") / spp / PAR["delta"], color=ROXO,
           label=r"$\sigma^{\gamma p}/(\delta\langle\sigma^{pp}\rangle)$")
    a.axhline(1, color=CINZA, lw=0.7, ls=":")
    for x, t in [(13e3, "LHC 13 TeV"), (57e3, "Auger 57 TeV")]:
        a.axvline(x, color="#c8c8c8", lw=0.6, zorder=0)
        a.text(x * 0.82, 0.32, t, fontsize=7, color=CINZA, rotation=90, va="bottom", ha="right")
    eixo_log_s(a, 5, 1e8, marcas=[10, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    a.xaxis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    a.set_ylim(0.3, 1.18)
    a.set_xlabel(r"$\sqrt{s}$ (GeV)")
    a.set_ylabel(r"raz\~ao entre se\c{c}\~oes de choque")
    a.legend(loc="lower right", handletextpad=0.4, borderaxespad=0.3)
    salvar(fig, "fig7_razoes.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Tabelas auxiliares (números que vão para o texto)
# ----------------------------------------------------------------------------------------------
def tabelas():
    # chi^2 por grupo, conferência do ajuste
    d = BASE.copy()
    d["m"] = [float((mh.sigma_geral if o == "sigma_tot" else mh.rho_geral)(r, c, PAR))
              for r, c, o in zip(d.sqrt_s_GeV, d.reacao, d.observavel)]
    d["chi2"] = ((d.valor - d.m) / d.erro) ** 2
    g = d.groupby("grupo").agg(n=("chi2", "size"), chi2=("chi2", "sum"))
    g["chi2_npt"] = g.chi2 / g.n
    g.to_csv(DADOS / "chi2_grupos.csv")
    print("chi2 total = %.1f, N = %d, chi2/dof = %.4f" % (d.chi2.sum(), len(d), d.chi2.sum() / (len(d) - 35)))
    # previsões
    linhas = []
    for rs in (1.96e3, 7e3, 8e3, 13e3, 14e3, 27e3, 57e3, 1e5):
        linhas.append(dict(sqrt_s=rs,
                           sig_pp=float(sig(rs, "pp")), rho_pp=float(rho(rs, "pp")),
                           sig_pbarp=float(sig(rs, "pbarp")), rho_pbarp=float(rho(rs, "pbarp")),
                           sig_pp_pdg=float(sig(rs, "pp", PDG16)), rho_pp_pdg=float(rho(rs, "pp", PDG16)),
                           sig_pip=float(media(rs, "pipp", "pimp")), sig_kp=float(media(rs, "kpp", "kmp")),
                           sig_gp_ub=float(sig(rs, "gammap")) * 1e3))
    pv = pd.DataFrame(linhas)
    pv.to_csv(DADOS / "previsoes_artigo.csv", index=False, float_format="%.4f")
    print(pv.round(3).to_string())
    # escalas físicas
    M = PAR["M"]
    H = np.pi * mh.HC2 / M ** 2
    print("H = %.4f mb ; M/sqrt2 = %.3f GeV ; sqrt(s_M^pp) = %.3f GeV" % (H, M / np.sqrt(2), 2 * mh.M_P + M))
    print("H/(2pi) -> raio: dR/dln s = hbar c/(2 sqrt2 M) = %.4f fm" % (0.19733 / (2 * np.sqrt(2) * M)))


def vmd():
    """Estimativa de delta pela dominância de mésons vetoriais (VMD), sem parâmetro livre."""
    alfa = 1 / 137.036
    V = {"rho": (0.77526, 7.04), "omega": (0.78266, 0.60), "phi": (1.019461, 1.27)}   # massa (GeV), Gamma_ee (keV)
    out = {}
    for k, (m, G) in V.items():
        f2 = alfa ** 2 * m / (3 * G * 1e-6)    # f_V^2/(4 pi)
        out[k] = dict(f2_4pi=f2, P=alfa / f2)
    Phad = sum(v["P"] for v in out.values())
    linhas = []
    for rs in (10, 20, 50, 100, 200, 1e3, 1e4):
        srho = media(rs, "pipp", "pimp")
        sphi = sig(rs, "kpp") + sig(rs, "kmp") - sig(rs, "pimp")
        sgp = (out["rho"]["P"] + out["omega"]["P"]) * srho + out["phi"]["P"] * sphi
        spp = media(rs, "pp", "pbarp")
        linhas.append(dict(sqrt_s=rs, vmd_ub=float(sgp) * 1e3, ajuste_ub=float(sig(rs, "gammap")) * 1e3,
                           delta_eff=float(sgp / spp)))
    t = pd.DataFrame(linhas)
    t.to_csv(DADOS / "vmd.csv", index=False, float_format="%.5f")
    print({k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in out.items()}, "P_had = %.5f" % Phad)
    print(t.round(4).to_string())


if __name__ == "__main__":
    fig_mecanismo()
    fig_sigma_nucleon()
    fig_rho()
    fig_deuteron()
    fig_fotons()
    fig_universalidade()
    fig_razoes()
    tabelas()
