"""Ajuste global completo, como no PDG 2016: todos os processos do ajuste universal (pp, p̄p, pi±p, K±p, Sigma-p)
e, pedido da reunião de 19/11/2026, também alvos de nêutron (pn, p̄n, K±n), de dêuteron (pd, p̄d, pi±d, K±d) e
fótons (gamma p, gamma d, gamma gamma).

    hádrons:   sigma = H ln^2(s/s_M) + P + R1 (s/s_M)^(-eta1) ± R2 (s/s_M)^(-eta2)
    dêuteron:  H -> lambda H                       (sombra: lambda livre, esperado entre 1 e 2)
    gamma p:   sigma = delta   [H ln^2 + P^pp]          + R1 (s/s_M)^(-eta1)
    gamma d:   sigma = delta   [lambda H ln^2 + P^pd]   + R1 (s/s_M)^(-eta1)
    gamma gamma: sigma = delta^2 [H ln^2 + P^pp]        + R1 (s/s_M)^(-eta1)

    H = pi (hbar c)^2 / M^2,  s_M = (m_a + m_b + M)^2,  massa do fóton virtual = m_rho(770).
    rho pela relação de dispersão do PDG 2016 (com lambda H no lugar de H para o dêuteron).

Fórmulas em modelo_heisenberg.py (CANAIS_COMPLETO, sigma_geral, rho_geral). Parâmetros livres: M, eta1, eta2, delta e
lambda (universais), P, R1, R2 de 9 grupos hadrônicos e R1 de 3 grupos de fótons = 35, como no PDG 2016. Corte
sqrt(s) >= 5 GeV, erros estatístico e sistemático em quadratura, incertezas de 1 sigma.

Conjunto de dados (decisões do orientador de 25/11/2026: usar todos os pontos do PDG, o mais próximo possível do
conjunto do PDG 2016, mais as medidas do LHC que saíram depois):
  - todos os pontos de sigma_tot e rho do PDG 2022 com sqrt(s) >= 5 GeV, inclusive os de raios cósmicos (o PDG 2016
    também os usou: a contagem do grupo p̄(p)p dele, 258, só fecha com eles), o rho do pn e o np (feixe de nêutron);
  - menos as 16 extrações de sigma(pi+p) por modelo (PETROV, RYUTIN, KHOZE): não são medidas, e não estavam no PDG
    2016 (entraram só no banco de 2022);
  - menos pontos com erro total zero (1 ponto de np, WARD 75B), que não podem entrar no chi^2;
  - mais as medidas de 13 TeV que não estão no PDG 2022 (data/extra/medidas_adicionais.csv, com a fonte de cada uma):
    ATLAS (sigma_tot e rho) e TOTEM (sigma_tot e os dois valores de rho, 0,09 e 0,10, do mesmo artigo).
As opções abaixo permitem voltar ao conjunto anterior (só acelerador, sem rho do pn, sem medidas adicionais).

Entrada: data/processed/<canal>_total.csv e <canal>_rho.csv (rodar processa_pdg.py antes)
Saídas : data/processed/ajuste_completo_parametros.csv, tabelas/ajuste_completo.tex,
         figs/ajuste_completo.png (sigma_tot, um painel por grupo), figs/ajuste_completo_rho.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import chi2 as dist_chi2

from ajuste_total import SEPARADOR_DECIMAL, fmt
from ajuste_universal import CORTE, EXCLUIR_REFS, PDG_CHI2, PDG_CHI2_DOF, PDG_GRUPOS, PDG_N, PDG_NPAR
from graficos import EST_PBARP, EST_PP, RAIOS_COSMICOS, ROTULO_RAIZ_S
from modelo_heisenberg import CANAIS_COMPLETO, GRUPOS_COMPLETO, GRUPOS_FOTON, HC2, rho_geral, sigma_geral

RAIZ = Path(__file__).resolve().parent.parent
PASTA = RAIZ / "data" / "processed"
PASTA_FIGS = RAIZ / "figs"
PASTA_TAB = RAIZ / "tabelas"

INCLUIR_RAIOS_COSMICOS = True       # 25/11: sim (como o PDG 2016)
INCLUIR_RHO_NEUTRON = True          # 25/11: sim (rho do pn; o PDG 2016 não usou)
INCLUIR_MEDIDAS_ADICIONAIS = True   # 25/11: sim (ATLAS e TOTEM em 13 TeV que não estão no PDG 2022)
ARQ_ADICIONAIS = RAIZ / "data" / "extra" / "medidas_adicionais.csv"
CANAIS_RHO = ["pp", "pbarp", "pipp", "pimp", "kpp", "kmp"] + (["pn"] if INCLUIR_RHO_NEUTRON else [])
UNIVERSAIS = ["M", "eta1", "eta2", "delta", "lambda"]
PDG_P_VALUE = float(dist_chi2.sf(PDG_CHI2, PDG_N - PDG_NPAR))   # 0,80 (chi^2 = 974,5 com 1013 graus de liberdade)

# PDG 2016, tabela do HPR1R2 (sqrt(s) >= 5 GeV, 35 parâmetros, 1048 pontos)
PDG = {"M": (2.1206, 0.0094), "H": (0.2720, 0.0024), "eta1": (0.4473, 0.0077), "eta2": (0.5486, 0.0049),
       "delta": (3.063e-3, 0.014e-3), "lambda": (1.624, 0.033),
       "pp": dict(P=(34.41, 0.13), R1=(13.07, 0.17), R2=(7.394, 0.081)),
       "pn": dict(P=(34.71, 0.17), R1=(12.52, 0.34), R2=(6.66, 0.15)),
       "sigma": dict(P=(34.7, 1.3), R1=(-46.0, 18.0), R2=(-48.0, 18.0)),
       "pi": dict(P=(18.75, 0.11), R1=(9.56, 0.15), R2=(1.767, 0.030)),
       "k": dict(P=(16.36, 0.09), R1=(4.29, 0.13), R2=(3.408, 0.044)),
       "kn": dict(P=(16.31, 0.10), R1=(3.70, 0.19), R2=(1.826, 0.068)),
       "gp": dict(R1=(0.0139, 0.0011)),
       "gg": dict(R1=(-4e-6, 17e-6)),
       "gd": dict(R1=(0.0370, 0.0019)),
       "pd": dict(P=(64.45, 0.32), R1=(29.66, 0.39), R2=(14.94, 0.18)),
       "pid": dict(P=(36.65, 0.26), R1=(18.75, 0.36), R2=(0.341, 0.091)),
       "kd": dict(P=(32.06, 0.19), R1=(7.70, 0.31), R2=(5.616, 0.082))}
# nome do grupo na tabela do PDG (para npt e chi2/npt em PDG_GRUPOS)
NOME_PDG = {"pp": "p̄(p)/p", "pn": "p̄(p)/n", "sigma": "Σ⁻/p", "pi": "π∓/p", "k": "K∓/p", "kn": "K∓/n",
            "gp": "γ/p", "gg": "γ/γ", "gd": "γ/d", "pd": "p̄(p)/d", "pid": "π∓/d", "kd": "K∓/d"}
NOME_TEX = {"pp": r"$\bar{\mathrm{p}}(\mathrm{p})\mathrm{p}$", "pn": r"$\bar{\mathrm{p}}(\mathrm{p})\mathrm{n}$",
            "sigma": r"$\Sigma^{-}\mathrm{p}$", "pi": r"$\pi^{\mp}\mathrm{p}$", "k": r"$K^{\mp}\mathrm{p}$",
            "kn": r"$K^{\mp}\mathrm{n}$", "gp": r"$\gamma\mathrm{p}$", "gg": r"$\gamma\gamma$",
            "gd": r"$\gamma\mathrm{d}$", "pd": r"$\bar{\mathrm{p}}(\mathrm{p})\mathrm{d}$",
            "pid": r"$\pi^{\mp}\mathrm{d}$", "kd": r"$K^{\mp}\mathrm{d}$"}
ROTULO_CANAL = {"pp": "pp", "pbarp": r"$\bar{\mathrm{p}}\mathrm{p}$", "pn": "pn", "np": "np", "pbarn": r"$\bar{\mathrm{p}}\mathrm{n}$",
                "sigmamp": r"$\Sigma^{-}\mathrm{p}$", "pipp": r"$\pi^{+}\mathrm{p}$", "pimp": r"$\pi^{-}\mathrm{p}$",
                "kpp": r"$K^{+}\mathrm{p}$", "kmp": r"$K^{-}\mathrm{p}$", "kpn": r"$K^{+}\mathrm{n}$",
                "kmn": r"$K^{-}\mathrm{n}$", "gammap": r"$\gamma\mathrm{p}$", "gammagamma": r"$\gamma\gamma$",
                "gammadeut": r"$\gamma\mathrm{d}$", "pdeut": "pd", "pbardeut": r"$\bar{\mathrm{p}}\mathrm{d}$",
                "pipdeut": r"$\pi^{+}\mathrm{d}$", "pimdeut": r"$\pi^{-}\mathrm{d}$", "kpdeut": r"$K^{+}\mathrm{d}$",
                "kmdeut": r"$K^{-}\mathrm{d}$"}


def carrega():
    """sigma_tot de todos os canais de CANAIS_COMPLETO e rho de CANAIS_RHO, com corte e exclusões."""
    partes = []
    for c in CANAIS_COMPLETO:
        arq = PASTA / f"{c}_total.csv"
        if arq.exists():
            partes.append(pd.read_csv(arq).assign(canal=c, obs="sigma", y=lambda x: x["sigma"]))
        else:
            print(f"aviso: {arq.name} não encontrado (rodar processa_pdg.py); canal {c} fora do ajuste")
    for c in CANAIS_RHO:
        partes.append(pd.read_csv(PASTA / f"{c}_rho.csv").assign(canal=c, obs="rho", y=lambda x: x["rho"]))
    d = pd.concat(partes, ignore_index=True).assign(origem="PDG 2022")
    if INCLUIR_MEDIDAS_ADICIONAIS:
        e = pd.read_csv(ARQ_ADICIONAIS)
        d = pd.concat([d, e.rename(columns={"observavel": "obs", "valor": "y"})
                         .assign(origem="adicionada (data/extra)", flag_W=False)], ignore_index=True)
    d = d[d["sqrt_s"] >= CORTE]
    nome = d["referencia"].str.split().str[0]
    d["cosmico"] = nome.isin(RAIOS_COSMICOS)
    manter = ~nome.str.startswith(EXCLUIR_REFS)
    if not INCLUIR_RAIOS_COSMICOS:
        manter &= ~d["cosmico"]
    d = d[manter].copy()
    d["err"] = 0.5 * (d["erro_mais"] + d["erro_menos"])
    zero = d["err"] <= 0
    for r in d[zero].itertuples():
        print(f"aviso: ponto sem erro fica fora do ajuste: {r.canal} sqrt_s={r.sqrt_s:.4g} GeV, {r.referencia}")
    d = d[~zero]
    d["grupo"] = d["canal"].map(lambda c: CANAIS_COMPLETO[c][0])
    return d.reset_index(drop=True)


def nomes_parametros(grupos):
    nomes = list(UNIVERSAIS)
    for g in grupos:
        nomes += [(g, "R1")] if g in GRUPOS_FOTON else [(g, "P"), (g, "R1"), (g, "R2")]
    return nomes


def vetor_para_par(v, nomes):
    par = {}
    for n, x in zip(nomes, v):
        if isinstance(n, tuple):
            par.setdefault(n[0], {})[n[1]] = x
        else:
            par[n] = x
    return par


def modelo(d, par):
    y = np.empty(len(d))
    for (c, ob), idx in d.groupby(["canal", "obs"]).groups.items():
        f = rho_geral if ob == "rho" else sigma_geral
        y[d.index.get_indexer(idx)] = f(d.loc[idx, "sqrt_s"].values, c, par)
    return y


def ajusta(d):
    grupos = [g for g in GRUPOS_COMPLETO if (d["grupo"] == g).any()]
    nomes = nomes_parametros(grupos)
    p0 = [PDG[n][0] if not isinstance(n, tuple) else PDG[n[0]][n[1]][0] for n in nomes]
    f = lambda _, *v: modelo(d, vetor_para_par(v, nomes))
    p, cov = curve_fit(f, np.zeros(len(d)), d["y"].values, p0=p0, sigma=d["err"].values,
                       absolute_sigma=True, maxfev=200000)
    e = np.sqrt(np.diag(cov))            # 1 sigma (68,3 %), Delta chi2 = 1
    par = vetor_para_par(p, nomes)
    resid = (d["y"].values - modelo(d, par)) / d["err"].values
    res = {"nomes": nomes, "p": p, "cov": cov, "par": par, "grupos": grupos}
    for n, v, ev in zip(nomes, p, e):
        if isinstance(n, tuple):
            res.setdefault(n[0], {})[n[1]] = (v, ev)
        else:
            res[n] = (v, ev)
    H = np.pi * HC2 / p[0] ** 2
    res["H"] = (H, 2 * H * e[0] / p[0])
    for g in grupos:
        m = (d["grupo"] == g).values
        res[g].update(N=int(m.sum()), chi2=float(np.sum(resid[m] ** 2)),
                      N_rho=int((m & (d["obs"] == "rho").values).sum()))
    res["chi2"], res["N"], res["dof"] = float(np.sum(resid**2)), len(d), len(d) - len(p)
    # p-value: probabilidade de um chi^2 >= o obtido, se o modelo e os erros estiverem certos (pedido de 25/11).
    # Na convenção do PDG, é também o "nível de confiança" (CL) do ajuste.
    res["p_value"] = float(dist_chi2.sf(res["chi2"], res["dof"]))
    res["N_sig"], res["N_rho"] = int((d["obs"] == "sigma").sum()), int((d["obs"] == "rho").sum())
    res["resid"] = resid
    return res


def cel(v, e, s=SEPARADOR_DECIMAL):
    a, b = fmt(v, e, s)
    return f"${a}\\pm{b}$"


def tabela_latex(r):
    s = SEPARADOR_DECIMAL
    q = lambda x: f"{x:.2f}".replace(".", s)
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Ajuste global completo de $\sigma_{\mathrm{tot}}$ e $\rho$ ($\sqrt{s}\geq5$~GeV; todos os pontos "
         r"do PDG 2022, inclusive raios c\'osmicos, mais as medidas do ATLAS e do TOTEM em 13~TeV que n\~ao est\~ao "
         r"no PDG 2022), na conven\c{c}\~ao do PDG 2016: $\sigma^{a^{\mp}b}=H\ln^2(s/s_M^{ab})+P^{ab}+R_1^{ab}"
         r"(s/s_M^{ab})^{-\eta_1}\pm R_2^{ab}(s/s_M^{ab})^{-\eta_2}$, $H=\pi(\hbar c)^2/M^2$, $s_M^{ab}=(m_a+m_b+M)^2$. "
         r"Para alvos de d\^euteron, $H\to\lambda H$ (efeito de sombra). Para f\'otons (fatoriza\c{c}\~ao), "
         r"$H\ln^2+P\to\delta\,[H\ln^2+P^{\mathrm{pp}}]$ ($\gamma$p), $\delta\,[\lambda H\ln^2+P^{\mathrm{pd}}]$ "
         r"($\gamma$d) e $\delta^2\,[H\ln^2+P^{\mathrm{pp}}]$ ($\gamma\gamma$), com $m_\gamma=m_{\rho(770)}$ em $s_M$ "
         r"e s\'o o termo $R_1$. 35 par\^ametros livres, como no PDG 2016. Incertezas de $1\sigma$ "
         r"(68{,}3\,\%, $\Delta\chi^2=1$); $p$-value $=P(\chi^2\geq\chi^2_{\mathrm{min}})$ para o n\'umero de graus de "
         r"liberdade do ajuste, igual ao n\'ivel de confian\c{c}a (CL) do ajuste na conven\c{c}\~ao do PDG; $\chi^2/n_{\mathrm{pt}}$ \'e a contribui\c{c}\~ao de cada grupo ao "
         r"$\chi^2$ global dividida pelo seu n\'umero de pontos.}",
         r"\label{tab:ajuste_completo}", r"\begin{tabular}{llcc}", r"\toprule",
         r" & Par\^ametro & Este trabalho & PDG 2016 \\", r"\midrule"]
    for k, rot in [("M", r"$M$ (GeV)"), ("H", r"$H$ (mb)"), ("eta1", r"$\eta_1$"), ("eta2", r"$\eta_2$"),
                   ("lambda", r"$\lambda$")]:
        L.append(f" & {rot} & {cel(*r[k])} & {cel(*PDG[k])} \\\\")
    L.append(rf" & $\delta\ (10^{{-3}})$ & {cel(r['delta'][0] * 1e3, r['delta'][1] * 1e3)} & "
             rf"{cel(PDG['delta'][0] * 1e3, PDG['delta'][1] * 1e3)} \\")
    for g in r["grupos"]:
        L.append(r"\midrule")
        n_pdg, q_pdg = PDG_GRUPOS[NOME_PDG[g]]
        L.append(f"{NOME_TEX[g]} & $n_{{\\mathrm{{pt}}}}$; $\\chi^2/n_{{\\mathrm{{pt}}}}$ & {r[g]['N']}; "
                 f"{q(r[g]['chi2'] / r[g]['N'])} & {n_pdg}; {q(q_pdg)} \\\\")
        if g == "gg":   # R1 de gamma gamma é da ordem de 1e-6 mb
            L.append(rf" & $R_1\ (10^{{-6}}$ mb) & {cel(r[g]['R1'][0] * 1e6, r[g]['R1'][1] * 1e6)} & "
                     rf"{cel(PDG[g]['R1'][0] * 1e6, PDG[g]['R1'][1] * 1e6)} \\")
            continue
        for k in (["R1"] if g in GRUPOS_FOTON else ["P", "R1", "R2"]):
            L.append(f" & ${k[0]}{'_' + k[1] if len(k) > 1 else ''}$ (mb) & {cel(*r[g][k])} & {cel(*PDG[g][k])} \\\\")
    L.append(r"\midrule")
    L.append(rf" & $N$ ($\sigma_{{\mathrm{{tot}}}}$ + $\rho$) & {r['N']} ({r['N_sig']} + {r['N_rho']}) & {PDG_N} \\")
    L.append(rf" & $\chi^2/\mathrm{{dof}}$ & {q(r['chi2'] / r['dof'])} & {q(PDG_CHI2_DOF)} \\")
    L.append(rf" & $p$-value (CL) & {q(r['p_value'])} & {q(PDG_P_VALUE)} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def _par_pdg():
    """Parâmetros do PDG 2016 no formato de sigma_geral/rho_geral (só valores centrais)."""
    par = {k: PDG[k][0] for k in UNIVERSAIS}
    for g in GRUPOS_COMPLETO:
        par[g] = {k: v[0] for k, v in PDG[g].items()}
    return par


def _estilo(c):
    """Cor e marcador de cada canal: partícula (sinal -) em azul, antipartícula (sinal +) e Sigma-p em vermelho,
    np em verde."""
    if c == "np":
        return dict(color="#2ca02c", marker="^")
    sinal = CANAIS_COMPLETO[c][1]
    return (dict(color=EST_PBARP["color"], marker="s") if (sinal > 0 or c == "sigmamp")
            else dict(color=EST_PP["color"], marker="o"))


def _painel(ax, d, g, obs, par, par_pdg, esc=1.0):
    """Um painel: dados de cada canal do grupo, curva do ajuste (cheia) e do PDG 2016 (tracejada), com as escalas
    ajustadas aos dados do painel: eixo x de 5 GeV até um pouco além do último ponto, eixo y em torno dos dados."""
    sel = d[(d["grupo"] == g) & (d["obs"] == obs)]
    xmax = sel["sqrt_s"].max()
    rs = np.logspace(np.log10(CORTE), np.log10(xmax * 1.6), 300)
    f = rho_geral if obs == "rho" else sigma_geral
    ys = [sel["y"].values * esc]
    for c in dict.fromkeys(sel["canal"]):
        x = sel[sel["canal"] == c]
        est = _estilo(c)
        normal = x[(x["origem"] == "PDG 2022") & ~x["cosmico"]]
        ax.errorbar(normal["sqrt_s"], normal["y"] * esc, yerr=[normal["erro_menos"] * esc, normal["erro_mais"] * esc],
                    fmt=est["marker"], color=est["color"], ms=3, lw=0.7, capsize=0, alpha=0.85,
                    label=ROTULO_CANAL[c])
        cos = x[x["cosmico"]]
        if len(cos):
            ax.errorbar(cos["sqrt_s"], cos["y"] * esc, yerr=[cos["erro_menos"] * esc, cos["erro_mais"] * esc],
                        fmt=est["marker"], mfc="white", color=est["color"], ms=4, lw=0.7, capsize=0,
                        label=r"raios c\'osmicos" if plt.rcParams["text.usetex"] else "raios cósmicos")
        extra = x[x["origem"] != "PDG 2022"]
        if len(extra):
            ax.errorbar(extra["sqrt_s"], extra["y"] * esc, yerr=[extra["erro_menos"] * esc, extra["erro_mais"] * esc],
                        fmt="*", color="k", ms=8, lw=0.9, capsize=0, label="ATLAS, TOTEM 13 TeV")
        yc = f(rs, c, par) * esc
        ax.plot(rs, yc, color=est["color"], lw=1.5)
        ax.plot(rs, f(rs, c, par_pdg) * esc, color=est["color"], lw=1.0, ls="--", alpha=0.7)
        ys.append(yc)
    ax.plot([], [], color="0.3", lw=1.5, label="este trabalho")
    ax.plot([], [], color="0.3", lw=1.0, ls="--", label="PDG 2016")
    lo, hi = min(v.min() for v in ys), max(v.max() for v in ys)
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.30 * (hi - lo))
    ax.set_xscale("log")
    ax.set_xlim(CORTE * 0.93, rs[-1])
    if rs[-1] / CORTE < 300:     # faixa curta: marcas em 5, 10, 20, 50, 100... escritas por extenso
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8, ncol=2)


def figura(d, r):
    """sigma_tot de cada grupo (fótons em microbarn), com o ajuste e a curva do PDG 2016."""
    fig, axs = plt.subplots(3, 4, figsize=(16, 11))
    par, par_pdg = r["par"], _par_pdg()
    for ax, g in zip(axs.flat, GRUPOS_COMPLETO):
        if g not in r["grupos"]:
            ax.set_visible(False)
            continue
        esc, un = (1e3, r"$\mu$b") if g in GRUPOS_FOTON else (1.0, "mb")
        _painel(ax, d, g, "sigma", par, par_pdg, esc)
        ax.set_ylabel(rf"$\sigma_{{\mathrm{{tot}}}}$ ({un})")
        if g == "pp":   # zoom da região de baixa energia, onde estão quase todos os pontos
            ins = ax.inset_axes([0.09, 0.55, 0.45, 0.40])
            sel = d[(d["grupo"] == "pp") & (d["obs"] == "sigma") & (d["sqrt_s"] <= 60)]
            rs = np.logspace(np.log10(CORTE), np.log10(60), 200)
            for c in ("pp", "pbarp"):
                x, est = sel[sel["canal"] == c], _estilo(c)
                ins.errorbar(x["sqrt_s"], x["y"], yerr=[x["erro_menos"], x["erro_mais"]], fmt=est["marker"],
                             color=est["color"], ms=2, lw=0.6, capsize=0, alpha=0.85)
                ins.plot(rs, sigma_geral(rs, c, par), color=est["color"], lw=1.2)
                ins.plot(rs, sigma_geral(rs, c, par_pdg), color=est["color"], lw=0.8, ls="--", alpha=0.7)
            ins.set_xscale("log")
            ins.set_xlim(CORTE * 0.95, 60)
            ins.set_ylim(36, 54)
            ins.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ins.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ins.xaxis.set_minor_formatter(NullFormatter())
            ins.tick_params(labelsize=7)
            ins.grid(alpha=0.3, which="both")
            ax.set_ylim(0, ax.get_ylim()[1])                   # espaço embaixo para a legenda
            ax.legend(loc="lower right", fontsize=7, ncol=2)     # o zoom ocupa o canto superior esquerdo
    for ax in axs[-1]:
        ax.set_xlabel(ROTULO_RAIZ_S)
    fig.tight_layout()
    saida = PASTA_FIGS / "ajuste_completo.png"
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)


def figura_rho(d, r):
    """rho dos grupos que têm dados de rho, com o ajuste e a curva do PDG 2016."""
    par, par_pdg = r["par"], _par_pdg()
    grupos = [g for g in GRUPOS_COMPLETO if ((d["grupo"] == g) & (d["obs"] == "rho")).any()]
    fig, axs = plt.subplots(1, len(grupos), figsize=(4.6 * len(grupos), 4.6), squeeze=False)
    for ax, g in zip(axs[0], grupos):
        _painel(ax, d, g, "rho", par, par_pdg)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel(ROTULO_RAIZ_S)
    axs[0][0].set_ylabel(r"$\rho$")
    fig.tight_layout()
    saida = PASTA_FIGS / "ajuste_completo_rho.png"
    fig.savefig(saida, dpi=150)
    print("salvo:", saida)


def imprime(r):
    print(f"\nAjuste completo: N = {r['N']} ({r['N_sig']} sigma + {r['N_rho']} rho), "
          f"chi2/dof = {r['chi2']:.1f}/{r['dof']} = {r['chi2'] / r['dof']:.3f}   "
          f"(PDG 2016: N = {PDG_N}, chi2/dof = {PDG_CHI2_DOF:.3f})")
    print(f"   p-value (CL) = {r['p_value']:.3f}   (PDG 2016: {PDG_P_VALUE:.3f})")
    for k in ("M", "H", "eta1", "eta2", "lambda", "delta"):
        print(f"   {k:7s} {r[k][0]:10.5g} ± {r[k][1]:.2g}   (PDG {PDG[k][0]:.5g} ± {PDG[k][1]:.2g})")
    print(f"   {'grupo':7s} {'npt':>4s} {'chi2/npt':>8s} | {'PDG npt':>7s} {'chi2/npt':>8s} | parâmetros (PDG)")
    for g in r["grupos"]:
        n_pdg, q_pdg = PDG_GRUPOS[NOME_PDG[g]]
        ks = ["R1"] if g in GRUPOS_FOTON else ["P", "R1", "R2"]
        par = "  ".join(f"{k}={r[g][k][0]:.4g}±{r[g][k][1]:.2g} ({PDG[g][k][0]:.4g})" for k in ks)
        print(f"   {g:7s} {r[g]['N']:4d} {r[g]['chi2'] / r[g]['N']:8.2f} | {n_pdg:7d} {q_pdg:8.2f} | {par}")


def main():
    d = carrega()
    r = ajusta(d)
    imprime(r)
    linhas = []
    for n, v, e in zip(r["nomes"], r["p"], np.sqrt(np.diag(r["cov"]))):
        g, k = n if isinstance(n, tuple) else ("universal", n)
        linhas.append(dict(ajuste="completo", grupo=g, parametro=k, valor=v, erro=e))
    linhas.append(dict(ajuste="completo", grupo="universal", parametro="H", valor=r["H"][0], erro=r["H"][1]))
    linhas.append(dict(ajuste="completo", grupo="total", parametro="chi2/dof", valor=r["chi2"] / r["dof"], erro=np.nan))
    linhas.append(dict(ajuste="completo", grupo="total", parametro="p_value", valor=r["p_value"], erro=np.nan))
    pd.DataFrame(linhas).to_csv(PASTA / "ajuste_completo_parametros.csv", index=False, float_format="%.6g")
    # matriz de covariância (e de correlação) dos 35 parâmetros, usada nas bandas de incerteza (bandas_incerteza.py)
    rot = [n if isinstance(n, str) else f"{n[0]}_{n[1]}" for n in r["nomes"]]
    ep = np.sqrt(np.diag(r["cov"]))
    pd.DataFrame(r["cov"], index=rot, columns=rot).to_csv(PASTA / "ajuste_completo_covariancia.csv", float_format="%.8g")
    pd.DataFrame(r["cov"] / np.outer(ep, ep), index=rot, columns=rot).to_csv(
        PASTA / "ajuste_completo_correlacao.csv", float_format="%.4f")
    PASTA_TAB.mkdir(exist_ok=True)
    (PASTA_TAB / "ajuste_completo.tex").write_text(tabela_latex(r), encoding="utf-8")
    print("salvo:", PASTA_TAB / "ajuste_completo.tex")
    figura(d, r)
    figura_rho(d, r)
    confere_minuit(d, r)


def confere_minuit(d, r):
    """Conferência com o Minuit2 (pacote iminuit), o minimizador padrão em física de partículas: refaz o ajuste com
    MIGRAD, calcula os erros com HESSE e os erros assimétricos com MINOS (Delta chi^2 = 1) para os parâmetros
    universais. Salva data/processed/ajuste_completo_minuit.csv. Se o iminuit não estiver instalado, só avisa."""
    try:
        from iminuit import Minuit
    except ImportError:
        print("iminuit não instalado (pip install iminuit): conferência com o Minuit2 não feita")
        return
    nomes, y, e = r["nomes"], d["y"].values, d["err"].values
    rot = [n if isinstance(n, str) else f"{n[0]}_{n[1]}" for n in nomes]
    f = lambda *v: float(np.sum(((y - modelo(d, vetor_para_par(v, nomes))) / e) ** 2))
    m = Minuit(f, *r["p"], name=rot)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad()
    m.hesse()
    m.minos(*UNIVERSAIS)
    print(f"\nMinuit2: MIGRAD válido = {m.valid}, chi2 = {m.fval:.2f} (curve_fit: {r['chi2']:.2f})")
    linhas = []
    for i, k in enumerate(rot):
        lin = dict(parametro=k, curve_fit=r["p"][i], erro_curve_fit=np.sqrt(r["cov"][i, i]),
                   minuit=m.values[i], erro_hesse=m.errors[i])
        if k in m.merrors:
            lin.update(minos_menos=m.merrors[k].lower, minos_mais=m.merrors[k].upper)
            print(f"   {k:7s} {m.values[i]:.5g}  HESSE ±{m.errors[i]:.2g}  MINOS {m.merrors[k].lower:+.2g} "
                  f"{m.merrors[k].upper:+.2g}   (curve_fit {r['p'][i]:.5g} ± {np.sqrt(r['cov'][i, i]):.2g})")
        linhas.append(lin)
    pd.DataFrame(linhas).to_csv(PASTA / "ajuste_completo_minuit.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
