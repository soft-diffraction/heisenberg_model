"""Ajuste global da universalidade: pp, p̄p, pi±p, K±p e Sigma-p, na convenção do PDG 2016.

    sigma^{a∓b}(s) = H ln^2(s/s_M^ab) + P^ab + R1^ab (s/s_M^ab)^(-eta1) ± R2^ab (s/s_M^ab)^(-eta2)

    H = pi (hbar c)^2 / M^2,   s_M^ab = (m_a + m_b + M)^2.

    rho^{a∓b}(s) = [ pi H ln(s/s_M^ab) - R1^ab (s/s_M^ab)^(-eta1) tan(eta1 pi/2) ± R2^ab (s/s_M^ab)^(-eta2) cot(eta2 pi/2) ]
                   / sigma^{a∓b}(s)        (relação de dispersão do PDG 2016, enviada pelo professor em 13/11/2026)

sigma_tot e rho (Re/Im da amplitude elástica para frente) são ajustados JUNTOS, com os mesmos parâmetros.

Orientação do professor (reuniões de 12/11 e respostas de 13/11/2026):
  - convenção do PDG 2016: M (e portanto H), eta1 e eta2 UNIVERSAIS (os mesmos para todos os processos);
    P, R1 e R2 próprios de cada processo (pp/p̄p, pi p, K p, Sigma- p); s0 = s_M amarrado a M;
  - processos: pp, p̄p, pi+p, pi-p, K+p, K-p e Sigma-p (incluído porque o COMPETE e o PDG 2016 usam);
    sem dêuteron (efeito de sombra) e sem nêutron;
  - só dados de acelerador: sem raios cósmicos e sem valores extraídos por modelo a partir de outros processos
    (pi+p de PETROV 2010, RYUTIN 2017 e KHOZE 2017, obtidos de nêutrons dianteiros em HERA/LHC);
  - corte sqrt(s) >= 5 GeV;
  - a comparação principal: só pp + p̄p contra o conjunto completo, e com o PDG 2016 (sem o COMPETE na tabela);
  - incluir os dados de rho (Sigma-p não tem); incertezas de 1 sigma (68,3 %).
Sinal de R2: + para p̄p, pi-p e K-p; - para pp, pi+p, K+p e Sigma-p (mesma convenção do PDG 2016, que dá R1 e R2
negativos para Sigma-p).

Saídas:
  data/processed/ajuste_universal_parametros.csv
  tabelas/ajuste_universal.tex
  figs/ajuste_universal.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from ajuste_total import SEPARADOR_DECIMAL, fmt
from graficos import EST_PBARP, EST_PP, RAIOS_COSMICOS, ROTULO_RAIZ_S, ROTULO_SIGMA_TOT
from modelo_heisenberg import CANAIS, GRUPOS, HC2, M_P, MASSA_GRUPO, rho, sigma   # fórmulas do modelo

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data" / "processed"
PASTA_FIGS = RAIZ / "figs"
PASTA_TAB = RAIZ / "tabelas"

CORTE = 5.0                  # GeV
NOME_GRUPO = {"pp": r"$\bar{\mathrm{p}}(\mathrm{p})\mathrm{p}$", "pi": r"$\pi^{\mp}\mathrm{p}$",
              "k": r"$K^{\mp}\mathrm{p}$", "sigma": r"$\Sigma^{-}\mathrm{p}$"}
# extrações dependentes de modelo (nêutron dianteiro em HERA/LHC), fora do ajuste
EXCLUIR_REFS = ("PETROV", "RYUTIN", "KHOZE")

# PDG 2016 (revisão "Plots of cross sections", tabela do HPR1R2, sqrt(s) >= 5 GeV)
PDG = {"M": (2.1206, 0.0094), "H": (0.2720, 0.0024), "eta1": (0.4473, 0.0077), "eta2": (0.5486, 0.0049),
       "pp": dict(P=(34.41, 0.13), R1=(13.07, 0.17), R2=(7.394, 0.081)),
       "pi": dict(P=(18.75, 0.11), R1=(9.56, 0.15), R2=(1.767, 0.030)),
       "k": dict(P=(16.36, 0.09), R1=(4.29, 0.13), R2=(3.408, 0.044)),
       "sigma": dict(P=(34.7, 1.3), R1=(-46.0, 18.0), R2=(-48.0, 18.0))}

# chi2/dof GLOBAL do PDG 2016 (pedido do professor em 19/11/2026). A tabela do PDG traz, para cada grupo, o número de
# pontos npt e chi2/npt (contribuição do grupo ao chi2 global dividida por npt, não por graus de liberdade). Então
# chi2_grupo = (chi2/npt) * npt; somando os 12 grupos e dividindo por Npt - 35 (35 parâmetros) sai o chi2/dof global,
# que coincide com o FQ = chi2/(Npt - 35) = 0,96 informado no canto da própria tabela.
PDG_GRUPOS = {"p̄(p)/p": (258, 1.14), "p̄(p)/n": (67, 0.48), "Σ⁻/p": (9, 0.37), "π∓/p": (183, 1.02),
              "K∓/p": (121, 0.82), "K∓/n": (64, 0.58), "γ/p": (41, 0.62), "γ/γ": (37, 0.75), "γ/d": (13, 0.9),
              "p̄(p)/d": (85, 1.52), "π∓/d": (92, 0.72), "K∓/d": (78, 0.79)}
PDG_NPAR = 35
PDG_N = sum(n for n, _ in PDG_GRUPOS.values())                       # 1048
PDG_CHI2 = sum(n * q for n, q in PDG_GRUPOS.values())                # 974,5
PDG_CHI2_DOF = PDG_CHI2 / (PDG_N - PDG_NPAR)                         # 0,962


def s_M(M, eM, g):
    """s_M^ab = (m_a + m_p + M)^2 e o seu erro (propagado só de M)."""
    soma = MASSA_GRUPO[g] + M_P + M
    return soma**2, 2 * soma * eM


def carrega(canais, com_rho=True):
    """Junta sigma_tot (coluna obs = 'sigma') e rho (obs = 'rho') dos canais pedidos, já com cortes e exclusões."""
    partes = []
    for c in canais:
        d = pd.read_csv(PASTA / f"{c}_total.csv").assign(canal=c, obs="sigma", y=lambda x: x["sigma"])
        partes.append(d)
        arq = PASTA / f"{c}_rho.csv"
        if com_rho and arq.exists():
            partes.append(pd.read_csv(arq).assign(canal=c, obs="rho", y=lambda x: x["rho"]))
    d = pd.concat(partes, ignore_index=True)
    d = d[d["sqrt_s"] >= CORTE]
    nome = d["referencia"].str.split().str[0]
    d = d[~nome.isin(RAIOS_COSMICOS) & ~nome.str.startswith(EXCLUIR_REFS)].copy()
    d["err"] = 0.5 * (d["erro_mais"] + d["erro_menos"])
    d["grupo"] = d["canal"].map(lambda c: CANAIS[c][0])
    d["sinal"] = d["canal"].map(lambda c: CANAIS[c][1])
    d["m_a"] = d["canal"].map(lambda c: CANAIS[c][2])
    return d.reset_index(drop=True)


def ajusta(d):
    grupos = [g for g in GRUPOS if (d["grupo"] == g).any()]
    gi = d["grupo"].map({g: i for i, g in enumerate(grupos)}).values
    s, sinal, m_a = d["sqrt_s"].values ** 2, d["sinal"].values, d["m_a"].values

    e_rho = (d["obs"] == "rho").values

    def f(_, M, eta1, eta2, *pr):
        pr = np.reshape(pr, (len(grupos), 3))
        a = (s, sinal, m_a, M, eta1, eta2, pr[gi, 0], pr[gi, 1], pr[gi, 2])
        return np.where(e_rho, rho(*a), sigma(*a))

    p0 = [2.1, 0.45, 0.55]
    for g in grupos:
        p0 += [PDG[g]["P"][0], max(PDG[g]["R1"][0], 1.0), max(PDG[g]["R2"][0], 1.0)]
    p, cov = curve_fit(f, np.zeros(len(d)), d["y"].values, p0=p0, sigma=d["err"].values,
                       absolute_sigma=True, maxfev=400000)
    e = np.sqrt(np.diag(cov))           # 1 sigma (68,3 %), Delta chi2 = 1
    resid = (d["y"].values - f(None, *p)) / d["err"].values
    res = dict(M=(p[0], e[0]), eta1=(p[1], e[1]), eta2=(p[2], e[2]))
    H = np.pi * HC2 / p[0] ** 2
    res["H"] = (H, 2 * H * e[0] / p[0])
    for i, g in enumerate(grupos):
        j = 3 + 3 * i
        res[g] = dict(P=(p[j], e[j]), R1=(p[j + 1], e[j + 1]), R2=(p[j + 2], e[j + 2]),
                      N=int((gi == i).sum()), chi2=float(np.sum(resid[gi == i] ** 2)),
                      N_sig=int(((gi == i) & ~e_rho).sum()), chi2_sig=float(np.sum(resid[(gi == i) & ~e_rho] ** 2)),
                      N_rho=int(((gi == i) & e_rho).sum()), chi2_rho=float(np.sum(resid[(gi == i) & e_rho] ** 2)))
    res["chi2"], res["N"], res["dof"] = float(np.sum(resid**2)), len(d), len(d) - len(p)
    res["N_sig"], res["N_rho"] = int((~e_rho).sum()), int(e_rho.sum())
    return res


def cel(v, e, s):
    a, b = fmt(v, e, s)
    return f"${a}\\pm{b}$"


def tabela_latex(r_pp, r_all):
    s = SEPARADOR_DECIMAL
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Ajuste simult\^aneo de $\sigma_{\mathrm{tot}}$ e $\rho$ com $\sigma^{a^{\mp}b}=H\ln^2(s/s_M^{ab})+P^{ab}"
         r"+R_1^{ab}(s/s_M^{ab})^{-\eta_1}\pm R_2^{ab}(s/s_M^{ab})^{-\eta_2}$, $H=\pi(\hbar c)^2/M^2$, $s_M^{ab}=(m_a+m_b+M)^2$, "
         r"e $\rho$ pela rela\c{c}\~ao de dispers\~ao do PDG 2016 (conven\c{c}\~ao do PDG 2016), com $\sqrt{s}\geq5$~GeV e s\'o "
         r"dados de acelerador; $M$, $\eta_1$ e $\eta_2$ s\~ao comuns a todos os processos. O PDG inclui ainda alvos de n\^eutron "
         r"e d\^euteron, $\gamma$p, $\gamma\gamma$ e $\gamma$d; seu $\chi^2/\mathrm{dof}$ global foi obtido somando "
         r"$(\chi^2/n_{\mathrm{pt}})\,n_{\mathrm{pt}}$ dos 12 grupos da tabela do PDG e dividindo por $1048-35$. Incertezas de $1\sigma$ (68{,}3\,\% de confian\c{c}a, "
         r"$\Delta\chi^2=1$).}",
         r"\label{tab:ajuste_universal}", r"\begin{tabular}{llccc}", r"\toprule",
         r" & Par\^ametro & pp e $\bar{\mathrm{p}}$p & Todos os processos & PDG 2016 \\", r"\midrule"]
    vazio = "---"
    for k, rot in [("M", r"$M$ (GeV)"), ("H", r"$H$ (mb)"), ("eta1", r"$\eta_1$"), ("eta2", r"$\eta_2$")]:
        L.append(f" & {rot} & {cel(*r_pp[k], s)} & {cel(*r_all[k], s)} & {cel(*PDG[k], s)} \\\\")
    for g in GRUPOS:
        L.append(r"\midrule")
        a_s0 = cel(*s_M(*r_pp["M"], g), s) if g in r_pp else vazio
        L.append(f"{NOME_GRUPO[g]} & $s_M$ (GeV$^2$) & {a_s0} & {cel(*s_M(*r_all['M'], g), s)} & "
                 f"{cel(*s_M(*PDG['M'], g), s)} \\\\")
        for k, rot in [("P", r"$P$ (mb)"), ("R1", r"$R_1$ (mb)"), ("R2", r"$R_2$ (mb)")]:
            a = cel(*r_pp[g][k], s) if g in r_pp else vazio
            L.append(f" & {rot} & {a} & {cel(*r_all[g][k], s)} & {cel(*PDG[g][k], s)} \\\\")
    L.append(r"\midrule")
    q = lambda r: f"{r['chi2'] / r['dof']:.2f}".replace(".", s)
    n = lambda r: f"{r['N']} ({r['N_sig']} + {r['N_rho']})"
    L.append(rf" & $N$ ($\sigma_{{\mathrm{{tot}}}}$ + $\rho$) & {n(r_pp)} & {n(r_all)} & {PDG_N} \\")
    L.append(rf" & $\chi^2/\mathrm{{dof}}$ & {q(r_pp)} & {q(r_all)} & "
             rf"{f'{PDG_CHI2_DOF:.2f}'.replace('.', s)} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def figura(d, r):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
    rs = np.logspace(np.log10(CORTE), 5, 400)
    est_menos = dict(color=EST_PP["color"], marker="o")      # pp, pi+p, K+p
    est_mais = dict(color=EST_PBARP["color"], marker="s")    # p̄p, pi-p, K-p
    rot = {"pp": "pp", "pbarp": r"$\bar{\mathrm{p}}\mathrm{p}$", "pipp": r"$\pi^{+}\mathrm{p}$",
           "pimp": r"$\pi^{-}\mathrm{p}$", "kpp": r"$K^{+}\mathrm{p}$", "kmp": r"$K^{-}\mathrm{p}$",
           "sigmamp": r"$\Sigma^{-}\mathrm{p}$"}
    lim_y = {"pp": (30, 140), "pi": (21, 30), "k": (16, 24), "sigma": (30, 40)}
    lim_x = {"pp": (4.5, 1e5), "pi": (4.5, 100), "k": (4.5, 100), "sigma": (4.5, 100)}   # pi, K, Sigma: dados só até ~35 GeV
    for ax, g in zip(axs.flat, GRUPOS):
        for c, (gc, sinal, m_a) in CANAIS.items():
            if gc != g:
                continue
            x = d[(d["canal"] == c) & (d["obs"] == "sigma")]
            est = est_mais if (sinal > 0 or c == "sigmamp") else est_menos
            ax.errorbar(x["sqrt_s"], x["y"], yerr=[x["erro_menos"], x["erro_mais"]], fmt=est["marker"],
                        color=est["color"], ms=3.5, lw=0.8, capsize=0, alpha=0.85, label=rot[c])
            pr = r[g]
            ax.plot(rs, sigma(rs**2, sinal, m_a, r["M"][0], r["eta1"][0], r["eta2"][0],
                              pr["P"][0], pr["R1"][0], pr["R2"][0]), color=est["color"], lw=1.6)
        ax.set_xscale("log")
        ax.set_xlim(*lim_x[g])
        ax.set_ylim(*lim_y[g])
        ax.grid(alpha=0.3, which="both")
        ax.legend(loc="upper left")
    for ax in axs[1]:
        ax.set_xlabel(ROTULO_RAIZ_S)
    for ax in axs[:, 0]:
        ax.set_ylabel(ROTULO_SIGMA_TOT)
    fig.tight_layout()
    saida = PASTA_FIGS / "ajuste_universal.png"
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)


def figura_rho(d, r):
    """rho dos dados e da relação de dispersão, um painel por par de processos (Sigma-p não tem rho)."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    rot = {"pp": "pp", "pbarp": r"$\bar{\mathrm{p}}\mathrm{p}$", "pipp": r"$\pi^{+}\mathrm{p}$",
           "pimp": r"$\pi^{-}\mathrm{p}$", "kpp": r"$K^{+}\mathrm{p}$", "kmp": r"$K^{-}\mathrm{p}$"}
    lim_x = {"pp": (4.5, 1e5), "pi": (4.5, 100), "k": (4.5, 100)}
    for ax, g in zip(axs, ["pp", "pi", "k"]):
        rs = np.logspace(np.log10(CORTE), np.log10(lim_x[g][1]), 400)
        for c, (gc, sinal, m_a) in CANAIS.items():
            if gc != g:
                continue
            x = d[(d["canal"] == c) & (d["obs"] == "rho")]
            est = dict(color=EST_PBARP["color"], marker="s") if sinal > 0 else dict(color=EST_PP["color"], marker="o")
            ax.errorbar(x["sqrt_s"], x["y"], yerr=[x["erro_menos"], x["erro_mais"]], fmt=est["marker"],
                        color=est["color"], ms=3.5, lw=0.8, capsize=0, alpha=0.85, label=rot[c])
            pr = r[g]
            ax.plot(rs, rho(rs**2, sinal, m_a, r["M"][0], r["eta1"][0], r["eta2"][0],
                            pr["P"][0], pr["R1"][0], pr["R2"][0]), color=est["color"], lw=1.6)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlim(*lim_x[g])
        ax.set_ylim(-0.4, 0.3)
        ax.grid(alpha=0.3, which="both")
        ax.set_xlabel(ROTULO_RAIZ_S)
        ax.legend(loc="lower right")
    axs[0].set_ylabel(r"$\rho$")
    fig.tight_layout()
    saida = PASTA_FIGS / "ajuste_universal_rho.png"
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)


def imprime(nome, r):
    print(f"\n{nome}: N = {r['N']}, chi2/dof = {r['chi2']:.1f}/{r['dof']} = {r['chi2'] / r['dof']:.3f}")
    for k in ("M", "H", "eta1", "eta2"):
        print(f"   {k:5s} {r[k][0]:9.4f} ± {r[k][1]:.4f}   (PDG {PDG[k][0]})")
    for g in GRUPOS:
        if g in r:
            x = r[g]
            print(f"   {g:6s} sigma: N={x['N_sig']:3d} chi2/N={x['chi2_sig'] / max(x['N_sig'], 1):.2f}   "
                  f"rho: N={x['N_rho']:3d} chi2/N={x['chi2_rho'] / max(x['N_rho'], 1):.2f}")
            print("          " +
                  "  ".join(f"{k}={x[k][0]:.3f}±{x[k][1]:.3f} (PDG {PDG[g][k][0]})" for k in ("P", "R1", "R2")))


def main():
    d_pp = carrega(["pp", "pbarp"])
    d_all = carrega(list(CANAIS))
    r_pp, r_all = ajusta(d_pp), ajusta(d_all)
    imprime("só pp e p̄p", r_pp)
    imprime("todos os processos", r_all)
    print(f"\nPDG 2016 (global): N = {PDG_N}, chi2/dof = {PDG_CHI2:.1f}/{PDG_N - PDG_NPAR} = {PDG_CHI2_DOF:.3f}")

    linhas = []
    for nome, r in [("pp_pbarp", r_pp), ("todos", r_all)]:
        for k in ("M", "H", "eta1", "eta2"):
            linhas.append(dict(ajuste=nome, grupo="universal", parametro=k, valor=r[k][0], erro=r[k][1]))
        for g in GRUPOS:
            if g in r:
                for k in ("P", "R1", "R2"):
                    linhas.append(dict(ajuste=nome, grupo=g, parametro=k, valor=r[g][k][0], erro=r[g][k][1]))
        linhas.append(dict(ajuste=nome, grupo="total", parametro="chi2/dof", valor=r["chi2"] / r["dof"], erro=np.nan))
    pd.DataFrame(linhas).to_csv(PASTA / "ajuste_universal_parametros.csv", index=False, float_format="%.6g")
    PASTA_TAB.mkdir(exist_ok=True)
    (PASTA_TAB / "ajuste_universal.tex").write_text(tabela_latex(r_pp, r_all), encoding="utf-8")
    print("salvo:", PASTA_TAB / "ajuste_universal.tex")
    figura(d_all, r_all)
    figura_rho(d_all, r_all)


if __name__ == "__main__":
    main()
