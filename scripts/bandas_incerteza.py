"""Bandas de incerteza em torno das curvas centrais do ajuste completo (sigma_tot e rho), pedido do orientador de
25/11/2026.

Método (padrão do trabalho, pedido do orientador em 26/11/2026): propagação de erros com a matriz de covariância
completa do ajuste,

    Delta f(s)^2 = sum_ij (df/dp_i) C_ij (df/dp_j) = g^T C g,

com g = derivadas da curva (sigma_tot ou rho, em cada sqrt(s)) em relação aos 35 parâmetros, calculadas por
diferenças finitas centrais, e C = matriz de covariância do ajuste: a diagonal dá as variâncias dos parâmetros e os
elementos fora dela, as covariâncias (correlações entre M, eta1, eta2, P, R1, R2...). A banda de 1 sigma é
f(s) ± Delta f(s); para outro nível de confiança, a meia largura é multiplicada pelo fator correspondente da gaussiana
(1,645 para 90 %, 1,960 para 95 %).

Conferências (feitas em 26/11/2026, ver README): (i) perfil de chi^2: forçando sigma_tot(pp, 13 TeV) ou rho(pp,
13 TeV) a ficar 1 banda acima ou abaixo da curva central e reajustando todos os parâmetros, o chi^2 sobe 0,99 a 1,02
(o esperado para 1 sigma é 1); (ii) Monte Carlo (opção CONFERIR_MONTE_CARLO): sortear conjuntos de parâmetros com a
mesma covariância dá a mesma banda dentro de ~2 %.

Entrada: data/processed/ajuste_completo_parametros.csv e ajuste_completo_covariancia.csv (rodar ajuste_completo.py
         antes) e os dados (mesma função `carrega` do ajuste)
Saídas : data/processed/bandas_incerteza.csv (curva central e banda de todos os canais, de 5 GeV a 100 TeV)
         data/processed/previsoes_pp.csv e tabelas/previsoes_pp.tex (sigma_tot e rho de pp e p̄p com incerteza)
         figs/bandas_pp.png (pp e p̄p até 100 TeV, com dados e, embaixo, a diferença entre dados e curva, onde a
         banda fica visível), figs/bandas_sigma.png e figs/bandas_rho.png (figuras do ajuste completo com a banda)
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ajuste_completo import GRUPOS_FOTON, ROTULO_CANAL, _estilo, _painel, _par_pdg, carrega, vetor_para_par
from ajuste_total import SEPARADOR_DECIMAL, fmt
from ajuste_universal import CORTE
from graficos import ROTULO_RAIZ_S
from modelo_heisenberg import CANAIS_COMPLETO, GRUPOS_COMPLETO, rho_geral, sigma_geral

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data" / "processed"
PASTA_FIGS = RAIZ / "figs"
PASTA_TAB = RAIZ / "tabelas"

NIVEL_CONFIANCA = 0.683        # 0.683 (1 sigma, padrão), 0.90 ou 0.95
FATOR = {0.683: 1.0, 0.90: 1.645, 0.95: 1.960}[NIVEL_CONFIANCA]
ROTULO_BANDA = {0.683: r"banda $1\sigma$", 0.90: "banda 90 %", 0.95: "banda 95 %"}[NIVEL_CONFIANCA]
CONFERIR_MONTE_CARLO = False   # True: compara com a banda de Monte Carlo (só como conferência)
N_MC, SEMENTE = 5000, 2026
ENERGIAS_PREVISAO = [1960, 13000, 14000, 27000, 50000, 100000]   # GeV (Tevatron, LHC, HE-LHC, FCC)
GRADE = np.logspace(np.log10(CORTE), 5, 400)                       # 5 GeV a 100 TeV


def le_ajuste():
    """Parâmetros centrais e covariância do ajuste completo, na ordem de ajuste_completo.nomes_parametros."""
    cov = pd.read_csv(PASTA / "ajuste_completo_covariancia.csv", index_col=0)
    par = pd.read_csv(PASTA / "ajuste_completo_parametros.csv")
    valor = {(r.parametro if r.grupo == "universal" else f"{r.grupo}_{r.parametro}"): r.valor for r in par.itertuples()}
    rot = list(cov.index)
    nomes = [tuple(k.split("_", 1)) if "_" in k else k for k in rot]
    return nomes, np.array([valor[k] for k in rot]), cov.values


class Bandas:
    """Curva central e incerteza (propagação com a matriz de covariância) de sigma_tot ou rho de um canal."""

    def __init__(self, nomes, p, cov):
        self.nomes, self.p, self.cov = nomes, p, cov
        self.par = vetor_para_par(p, nomes)
        self.passo = 1e-3 * np.sqrt(np.diag(cov))      # passo das derivadas: 0,1 % do erro de cada parâmetro

    def gradiente(self, canal, obs, rs):
        """Derivadas df/dp_i (35 x len(rs)) por diferenças finitas centrais."""
        f = rho_geral if obs == "rho" else sigma_geral
        g = np.empty((len(self.p), len(rs)))
        for i, h in enumerate(self.passo):
            vm, vp = self.p.copy(), self.p.copy()
            vm[i] -= h
            vp[i] += h
            g[i] = (f(rs, canal, vetor_para_par(vp, self.nomes)) - f(rs, canal, vetor_para_par(vm, self.nomes))) / (2 * h)
        return g

    def calcula(self, canal, obs, rs):
        """(curva central, meia largura da banda no nível NIVEL_CONFIANCA)."""
        f = rho_geral if obs == "rho" else sigma_geral
        g = self.gradiente(canal, obs, rs)
        erro = np.sqrt(np.einsum("ik,ij,jk->k", g, self.cov, g))   # sqrt(g^T C g) em cada sqrt(s)
        return f(rs, canal, self.par), FATOR * erro

    def monte_carlo(self, canal, obs, rs):
        """Meia largura da faixa de 68,3 % de N_MC curvas sorteadas (só para conferência)."""
        f = rho_geral if obs == "rho" else sigma_geral
        amostra = np.random.default_rng(SEMENTE).multivariate_normal(self.p, self.cov, size=N_MC)
        curvas = np.array([f(rs, canal, vetor_para_par(v, self.nomes)) for v in amostra])
        inf, sup = np.percentile(curvas, [15.865, 84.135], axis=0)
        return 0.5 * (sup - inf)


def tabela_csv(b):
    linhas = []
    for c in CANAIS_COMPLETO:
        for obs in ("sigma", "rho"):
            if obs == "rho" and CANAIS_COMPLETO[c][4] != "had":
                continue
            cen, err = b.calcula(c, obs, GRADE)
            linhas.append(pd.DataFrame(dict(canal=c, observavel={"sigma": "sigma_tot", "rho": "rho"}[obs],
                                            sqrt_s_GeV=GRADE, central=cen, erro=err,
                                            inferior=cen - err, superior=cen + err)))
    d = pd.concat(linhas, ignore_index=True)
    d.to_csv(PASTA / "bandas_incerteza.csv", index=False, float_format="%.6g")
    print("salvo:", PASTA / "bandas_incerteza.csv")


def previsoes(b):
    """sigma_tot e rho de pp e p̄p nas energias de ENERGIAS_PREVISAO, com a curva central do PDG 2016."""
    rs = np.array(ENERGIAS_PREVISAO, dtype=float)
    pdg = _par_pdg()
    linhas = []
    for c in ("pp", "pbarp"):
        for obs, f in (("sigma_tot", sigma_geral), ("rho", rho_geral)):
            cen, err = b.calcula(c, "sigma" if obs == "sigma_tot" else "rho", rs)
            for i, x in enumerate(rs):
                linhas.append(dict(canal=c, observavel=obs, sqrt_s_GeV=x, central=cen[i], erro=err[i],
                                   pdg2016=float(f(x, c, pdg))))
    d = pd.DataFrame(linhas)
    d.to_csv(PASTA / "previsoes_pp.csv", index=False, float_format="%.6g")
    print("salvo:", PASTA / "previsoes_pp.csv")
    return d


def tabela_latex(d):
    s = SEPARADOR_DECIMAL

    def cel(r):
        a, e = fmt(r.central, r.erro, s)
        return f"${a}\\pm{e}$"

    def num(x, casas):
        return f"{x:.{casas}f}".replace(".", s)

    nivel = {0.683: r"$1\sigma$ (68{,}3\,\%)", 0.90: r"90\,\%", 0.95: r"95\,\%"}[NIVEL_CONFIANCA]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Previs\~oes do ajuste global completo para pp e $\bar{\mathrm{p}}$p, com incertezas de "
         + nivel + r" obtidas por propaga\c{c}\~ao de erros com a matriz de covari\^ancia completa dos 35 "
         r"par\^ametros (inclusive as correla\c{c}\~oes). Entre par\^enteses, a curva central do PDG 2016. "
         r"Medidas em 13~TeV: $\sigma_{\mathrm{tot}}=104{,}7\pm1{,}1$~mb e $\rho=0{,}098\pm0{,}011$ (ATLAS); "
         r"$\sigma_{\mathrm{tot}}=110{,}6\pm3{,}4$~mb e $\rho=0{,}09$ ou $0{,}10\pm0{,}01$ (TOTEM).}",
         r"\label{tab:previsoes_pp}", r"\begin{tabular}{rcccc}", r"\toprule",
         r"$\sqrt{s}$ (TeV) & $\sigma_{\mathrm{tot}}^{\mathrm{pp}}$ (mb) & $\rho^{\mathrm{pp}}$ & "
         r"$\sigma_{\mathrm{tot}}^{\bar{\mathrm{p}}\mathrm{p}}$ (mb) & $\rho^{\bar{\mathrm{p}}\mathrm{p}}$ \\",
         r"\midrule"]
    for x in ENERGIAS_PREVISAO:
        q = {(r.canal, r.observavel): r for r in d[d["sqrt_s_GeV"] == x].itertuples()}
        cols = [f"{cel(q[(c, obs)])} ({num(q[(c, obs)].pdg2016, casas)})"
                for c in ("pp", "pbarp") for obs, casas in (("sigma_tot", 1), ("rho", 3))]
        tev = f"{x / 1000:g}".replace(".", s)
        L.append(f"{tev} & " + " & ".join(cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    PASTA_TAB.mkdir(exist_ok=True)
    (PASTA_TAB / "previsoes_pp.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("salvo:", PASTA_TAB / "previsoes_pp.tex")


def _banda_no_painel(ax, b, d, g, obs, esc=1.0):
    """Sombreia a banda de cada canal do grupo, na mesma faixa de energia do painel."""
    sel = d[(d["grupo"] == g) & (d["obs"] == obs)]
    rs = np.logspace(np.log10(CORTE), np.log10(sel["sqrt_s"].max() * 1.6), 200)
    for c in dict.fromkeys(sel["canal"]):
        cen, err = b.calcula(c, obs, rs)
        ax.fill_between(rs, (cen - err) * esc, (cen + err) * esc, color=_estilo(c)["color"], alpha=0.3, lw=0)
    ax.fill_between([], [], [], color="0.5", alpha=0.3, lw=0, label=ROTULO_BANDA)
    ax.legend(loc="upper left", fontsize=8, ncol=2)


def figuras(b, d):
    par, pdg = b.par, _par_pdg()
    fig, axs = plt.subplots(3, 4, figsize=(16, 11))
    for ax, g in zip(axs.flat, GRUPOS_COMPLETO):
        esc, un = (1e3, r"$\mu$b") if g in GRUPOS_FOTON else (1.0, "mb")
        _painel(ax, d, g, "sigma", par, pdg, esc)
        _banda_no_painel(ax, b, d, g, "sigma", esc)
        ax.set_ylabel(rf"$\sigma_{{\mathrm{{tot}}}}$ ({un})")
        if g == "pp":
            ax.set_ylim(0, ax.get_ylim()[1])
            ax.legend(loc="lower right", fontsize=7, ncol=2)
    for ax in axs[-1]:
        ax.set_xlabel(ROTULO_RAIZ_S)
    fig.tight_layout()
    fig.savefig(PASTA_FIGS / "bandas_sigma.png", dpi=150)
    print("salvo:", PASTA_FIGS / "bandas_sigma.png")

    grupos = [g for g in GRUPOS_COMPLETO if ((d["grupo"] == g) & (d["obs"] == "rho")).any()]
    fig, axs = plt.subplots(1, len(grupos), figsize=(4.6 * len(grupos), 4.6), squeeze=False)
    for ax, g in zip(axs[0], grupos):
        _painel(ax, d, g, "rho", par, pdg)
        _banda_no_painel(ax, b, d, g, "rho")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel(ROTULO_RAIZ_S)
    axs[0][0].set_ylabel(r"$\rho$")
    fig.tight_layout()
    fig.savefig(PASTA_FIGS / "bandas_rho.png", dpi=150)
    print("salvo:", PASTA_FIGS / "bandas_rho.png")


def figura_pp(b, d):
    """pp e p̄p de 5 GeV a 100 TeV. Em cima: sigma_tot e rho com a banda, os dados e o PDG 2016. Embaixo: dados
    menos curva central (em % para sigma_tot, absoluto para rho), onde a banda fica visível."""
    pdg = _par_pdg()
    rs = np.logspace(np.log10(CORTE), 5, 300)
    fig, todos = plt.subplots(2, 2, figsize=(13, 8), sharex="col", gridspec_kw=dict(height_ratios=[3, 1.6]))
    for ax, ax2, obs in zip(todos[0], todos[1], ("sigma", "rho")):
        f = rho_geral if obs == "rho" else sigma_geral
        for c in ("pp", "pbarp"):
            est = _estilo(c)
            x = d[(d["canal"] == c) & (d["obs"] == obs)]
            cx = f(x["sqrt_s"].values, c, b.par)
            esc = 100 / cx if obs == "sigma" else 1.0           # embaixo: % da curva (sigma) ou absoluto (rho)
            for parte, kw in ((x[(x["origem"] == "PDG 2022") & ~x["cosmico"]], dict(fmt=est["marker"], ms=3,
                                                                                  label=ROTULO_CANAL[c])),
                              (x[x["cosmico"]], dict(fmt=est["marker"], mfc="white", ms=4, label="raios cósmicos")),
                              (x[x["origem"] != "PDG 2022"], dict(fmt="*", ms=8, label="ATLAS, TOTEM 13 TeV"))):
                if not len(parte):
                    continue
                cor = "k" if kw["fmt"] == "*" else est["color"]
                i = x.index.get_indexer(parte.index)
                ax.errorbar(parte["sqrt_s"], parte["y"], yerr=[parte["erro_menos"], parte["erro_mais"]],
                            color=cor, lw=0.7, capsize=0, alpha=0.85, **kw)
                e = esc[i] if obs == "sigma" else 1.0
                ax2.errorbar(parte["sqrt_s"], (parte["y"] - cx[i]) * e,
                             yerr=[parte["erro_menos"] * e, parte["erro_mais"] * e],
                             color=cor, lw=0.7, capsize=0, alpha=0.85,
                             **{k: v for k, v in kw.items() if k != "label"})
            cen, err = b.calcula(c, obs, rs)
            ax.fill_between(rs, cen - err, cen + err, color=est["color"], alpha=0.3, lw=0)
            ax.plot(rs, cen, color=est["color"], lw=1.5)
            ax.plot(rs, f(rs, c, pdg), color=est["color"], lw=1.0, ls="--", alpha=0.7)
            e2 = 100 / cen if obs == "sigma" else 1.0
            ax2.fill_between(rs, -err * e2, err * e2, color=est["color"], alpha=0.3, lw=0)
            ax2.plot(rs, (f(rs, c, pdg) - cen) * e2, color=est["color"], lw=1.0, ls="--", alpha=0.7)
        ax.plot([], [], color="0.3", lw=1.5, label="este trabalho")
        ax.fill_between([], [], [], color="0.5", alpha=0.3, lw=0, label=ROTULO_BANDA)
        ax.plot([], [], color="0.3", lw=1.0, ls="--", label="PDG 2016")
        ax2.axhline(0, color="0.3", lw=1.0)
        for a in (ax, ax2):
            a.set_xscale("log")
            a.set_xlim(CORTE * 0.93, 1e5)
            a.grid(alpha=0.3, which="both")
        ax2.set_xlabel(ROTULO_RAIZ_S)
    todos[0][0].set_ylabel(r"$\sigma_{\mathrm{tot}}$ (mb)")
    todos[0][0].set_ylim(30, 180)
    todos[0][0].legend(loc="upper left", fontsize=8)
    todos[0][1].set_ylabel(r"$\rho$")
    todos[0][1].set_ylim(-0.25, 0.25)
    todos[0][1].axhline(0, color="0.5", lw=0.6)
    todos[0][1].legend(loc="lower right", fontsize=8)
    todos[1][0].set_ylabel("dados $-$ ajuste (%)")
    todos[1][0].set_ylim(-6, 6)
    todos[1][1].set_ylabel(r"dados $-$ ajuste")
    todos[1][1].set_ylim(-0.08, 0.08)
    fig.tight_layout()
    fig.savefig(PASTA_FIGS / "bandas_pp.png", dpi=150)
    print("salvo:", PASTA_FIGS / "bandas_pp.png")


def imprime(prev):
    print(f"\nPrevisões (curva central ± banda de {NIVEL_CONFIANCA:.1%}) | PDG 2016:")
    for r in prev.itertuples():
        print(f"   {r.canal:6s} {r.observavel:9s} {r.sqrt_s_GeV / 1000:6.2f} TeV  {r.central:9.4f} ± {r.erro:.4f}"
              f"  | {r.pdg2016:.4f}")


def confere_monte_carlo(b):
    rs = np.array(ENERGIAS_PREVISAO, dtype=float)
    print(f"\nConferência com Monte Carlo ({N_MC} sorteios), pp:")
    for obs in ("sigma", "rho"):
        _, err = b.calcula("pp", obs, rs)
        mc = b.monte_carlo("pp", obs, rs)
        for x, a, m in zip(rs, err / FATOR, mc):
            print(f"   {obs:5s} {x / 1000:6.2f} TeV  covariância {a:.5f}  Monte Carlo {m:.5f}  ({m / a - 1:+.1%})")


def main():
    t0 = time.time()
    nomes, p, cov = le_ajuste()
    b = Bandas(nomes, p, cov)
    d = carrega()
    tabela_csv(b)
    prev = previsoes(b)
    imprime(prev)
    tabela_latex(prev)
    figuras(b, d)
    figura_pp(b, d)
    if CONFERIR_MONTE_CARLO:
        confere_monte_carlo(b)
    print(f"tempo: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
