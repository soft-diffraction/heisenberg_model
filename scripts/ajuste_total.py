"""Ajuste de sigma_total(s) com a fórmula do artigo de Dosch, Gauron e Nicolescu (PRD 67, 077501, eq. 10):

    sigma(s) = B * ln^2(s/s0) + Z          (B, Z em mb; s0 em GeV^2)

É o modelo de Heisenberg modificado. Relação com a aula: sigma_tot = (2*pi/m^2) ln^2(alpha*sqrt(s)/k0) = (pi/(2 m^2)) ln^2(s/s0),
com s0 = k0^2/alpha^2; Z é o termo constante (geométrico), Z = pi (R1+R2)^2 no artigo.
Aqui o parâmetro rho (parte real/imaginária da amplitude) vale 0 e não há termos de baixa energia (reggeons).

Três conjuntos de dados (reuniões de 22/10 e 29/10/2026):
  - "pp"      : só pp;
  - "pbarp"   : só p̄p (com "pp", é o teste do teorema de Pomeranchuk: ver scripts/pomeranchuk.py);
  - "pp+pbarp": pp e p̄p juntos no mesmo ajuste (uma única curva para os dois canais).
Cortes: sqrt(s) >= 5, 10 e 20 GeV.

Método: mínimos quadrados ponderados (curve_fit). Minimiza
    chi2 = soma[ (sigma_dado - sigma_modelo(s)) / erro ]^2
com erro = média dos dois lados (erro_mais, erro_menos), só para o peso do chi2.

Checagem de s0 (explicação do professor): sqrt(s0) é a escala de energia a partir da qual o modelo vale, então
esperamos s0 <= (corte)^2. Se s0 > corte^2, o ln(s/s0) fica negativo para parte dos dados e o ajuste só funciona
"artificialmente". A coluna s0 <= corte^2 mostra isso.

Saídas:
  data/processed/ajuste_total_resultados.csv
  tabelas/ajuste_total.tex                (tabela em LaTeX, para o artigo)
  figs/ajuste_total.png                   (só pp)
  figs/ajuste_total_pp_pbarp.png          (pp e p̄p juntos, cores diferentes)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from graficos import (ALPHA_APAGADO, EST_ATLAS, EST_COSMICO, EST_PBARP, EST_PP, EST_TOTEM, ROTULO_RAIZ_S,
                      ROTULO_SIGMA_TOT,
                      desenha, grupo_pp)

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data" / "processed"
PASTA_FIGS = RAIZ / "figs"
PASTA_TAB = RAIZ / "tabelas"

CORTES = [5, 10, 20]                        # sqrt(s)_min em GeV
CONJUNTOS = {"pp": ["pp"], "pbarp": ["pbarp"], "pp+pbarp": ["pp", "pbarp"]}   # pp e p̄p separados e juntos
NOMES_TEX = {"pp": r"pp", "pbarp": r"$\bar{p}p$", "pp+pbarp": r"pp e $\bar{p}p$ juntos"}
SEPARADOR_DECIMAL = "{,}"                   # na tabela LaTeX; use "." se o artigo for em inglês

P0 = [0.3, 50.0, 38.0]                      # chute inicial (B, s0, Z)
LIM_INF = [0, 1e-6, 0]
LIM_SUP = [10, 1e5, 200]

ESTILO_CORTE = {5: dict(color="0.45", ls=":", lw=1.6), 10: dict(color="k", ls="-", lw=1.5),
                20: dict(color="0.25", ls="--", lw=1.4)}


def modelo(s, B, s0, Z):
    return B * np.log(s / s0) ** 2 + Z


def carrega(canais):
    partes = []
    for c in canais:
        d = pd.read_csv(PASTA / f"{c}_total.csv")
        d["canal"] = c
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)
    d["err"] = 0.5 * (d["erro_mais"] + d["erro_menos"])
    return d


def ajusta(d, corte):
    x = d[d["sqrt_s"] >= corte]
    s, y, err = x["sqrt_s"].values ** 2, x["sigma"].values, x["err"].values
    p, cov = curve_fit(modelo, s, y, p0=P0, sigma=err, absolute_sigma=True,
                       bounds=(LIM_INF, LIM_SUP), maxfev=50000)
    chi2 = float(np.sum(((y - modelo(s, *p)) / err) ** 2))
    dof = len(x) - len(p)
    return p, np.sqrt(np.diag(cov)), chi2, dof, len(x)


def fmt(v, e, sep="."):
    """Valor com erro de 2 algarismos significativos: fmt(0.3225, 0.0053) -> '0.322 ± 0.005'."""
    casas = max(0, 1 - int(np.floor(np.log10(e)))) if e > 0 else 3
    return f"{v:.{casas}f}".replace(".", sep), f"{e:.{casas}f}".replace(".", sep)


def tabela_latex(df):
    s = SEPARADOR_DECIMAL
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Ajuste de $\sigma_{\mathrm{tot}}(s)=B\ln^2(s/s_0)+Z$ (modelo de Heisenberg, sem termos de Regge) aos dados do PDG (2022) "
         r"de pp, de $\bar{p}p$ e dos dois canais juntos, para diferentes cortes em $\sqrt{s}$. No ajuste conjunto, pp e $\bar{p}p$ "
         r"compartilham a mesma curva. O $\chi^2/\mathrm{dof}$ usa erros estat\'istico e sistem\'atico somados em quadratura.}",
         r"\label{tab:ajuste_total}", r"\begin{tabular}{llrcccc}", r"\toprule",
         r"Dados & $\sqrt{s}_{\min}$ (GeV) & $N$ & $B$ (mb) & $s_0$ (GeV$^2$) & $Z$ (mb) & $\chi^2/\mathrm{dof}$ \\", r"\midrule"]
    for i, (dados, g) in enumerate(df.groupby("dados", sort=False)):
        if i:
            L.append(r"\midrule")
        for _, r in g.iterrows():
            B, eB = fmt(r["B"], r["B_erro"], s)
            S, eS = fmt(r["s0"], r["s0_erro"], s)
            Z, eZ = fmt(r["Z"], r["Z_erro"], s)
            chi = f"{r['chi2_dof']:.2f}".replace(".", s)
            L.append(rf"{NOMES_TEX[dados]} & {int(r['sqrt_s_min'])} & {int(r['N'])} & ${B}\pm{eB}$ & ${S}\pm{eS}$ & ${Z}\pm{eZ}$ & {chi} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def figura(dados, ajustes, saida, rotulo_curva):
    """Gráfico principal (faixa toda) com o zoom de baixa energia como quadro interno.

    Layout de artigo (reunião de 12/11/2026): sem título nem título de legenda. Cada curva começa no seu corte (por
    isso não há linhas verticais); que as curvas são o mesmo ajuste com cortes diferentes vai na legenda do artigo."""
    fig, ax = plt.subplots(figsize=(9, 6.2))
    pp = dados[dados["canal"] == "pp"].copy()
    pp["grupo"] = pp["referencia"].map(grupo_pp)
    pb = dados[dados["canal"] == "pbarp"]
    rs = np.logspace(np.log10(5), 5, 500)
    zoom = ax.inset_axes([0.085, 0.50, 0.43, 0.46])
    for a in (ax, zoom):
        for corte, p in ajustes.items():
            r = rs[rs >= corte]
            a.plot(r, modelo(r**2, *p), label=rf"{rotulo_curva}, $\sqrt{{s}}\geq{corte}$ GeV", **ESTILO_CORTE[corte])
        desenha(a, pp[pp["grupo"] == "outros"], EST_PP)
        if len(pb):
            desenha(a, pb, EST_PBARP)
        desenha(a, pp[pp["grupo"] == "atlas"], EST_ATLAS, alpha=1.0)
        desenha(a, pp[pp["grupo"] == "totem"], EST_TOTEM, alpha=1.0)
        desenha(a, pp[pp["grupo"] == "cosmico"], EST_COSMICO, alpha=ALPHA_APAGADO)
        a.set_xscale("log")
        a.grid(alpha=0.3, which="both")

    zoom.set_xlim(4.5, 100)
    zoom.set_ylim(35, 55)
    zoom.set_yticks([35, 40, 45, 50, 55])
    zoom.set_xlabel(ROTULO_RAIZ_S, fontsize=12, labelpad=0)
    zoom.set_ylabel(ROTULO_SIGMA_TOT, fontsize=12, labelpad=1)
    zoom.tick_params(labelsize=10)
    zoom.set_facecolor("white")

    ax.set_ylim(0, 180)
    ax.set_xlabel(ROTULO_RAIZ_S)
    ax.set_ylabel(ROTULO_SIGMA_TOT)
    ax.legend(loc="lower right", ncol=2, fontsize=10)
    fig.tight_layout()
    PASTA_FIGS.mkdir(exist_ok=True)
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)


def main():
    linhas, curvas = [], {}
    print(f"{'dados':9s} {'sqrt_s>=':>8s} {'N':>4s}  {'B (mb)':>16s} {'s0 (GeV^2)':>14s} {'Z (mb)':>15s} {'chi2':>8s} {'dof':>4s} {'chi2/dof':>8s}  s0<=corte^2")
    for nome, canais in CONJUNTOS.items():
        d = carrega(canais)
        curvas[nome] = (d, {})
        for corte in CORTES:
            p, e, chi2, dof, n = ajusta(d, corte)
            curvas[nome][1][corte] = p
            ok = bool(p[1] <= corte**2)
            print(f"{nome:9s} {corte:8d} {n:4d}  {p[0]:7.3f}±{e[0]:<7.3f} {p[1]:7.1f}±{e[1]:<6.1f} {p[2]:7.2f}±{e[2]:<6.2f} {chi2:8.1f} {dof:4d} {chi2/dof:8.2f}  {'sim' if ok else 'NÃO'}")
            linhas.append({"dados": nome, "sqrt_s_min": corte, "N": n, "B": p[0], "B_erro": e[0], "s0": p[1],
                           "s0_erro": e[1], "Z": p[2], "Z_erro": e[2], "chi2": chi2, "dof": dof,
                           "chi2_dof": chi2 / dof, "s0_menor_que_corte2": ok})
    df = pd.DataFrame(linhas)
    df.to_csv(PASTA / "ajuste_total_resultados.csv", index=False, float_format="%.5g")

    PASTA_TAB.mkdir(exist_ok=True)
    (PASTA_TAB / "ajuste_total.tex").write_text(tabela_latex(df), encoding="utf-8")
    print("salvo:", PASTA_TAB / "ajuste_total.tex")

    # legendas para o artigo: ajuste_total.png = só pp; ajuste_total_pp_pbarp.png = um único ajuste a pp e p̄p juntos
    # (cada curva vale para os dois canais; as curvas diferem só no corte)
    figura(*curvas["pp"][:1], curvas["pp"][1], PASTA_FIGS / "ajuste_total.png", rotulo_curva="Ajuste pp")
    figura(*curvas["pp+pbarp"][:1], curvas["pp+pbarp"][1], PASTA_FIGS / "ajuste_total_pp_pbarp.png",
           rotulo_curva="Ajuste conjunto")

if __name__ == "__main__":
    main()
