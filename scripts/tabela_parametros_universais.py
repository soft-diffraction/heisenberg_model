"""Tabela 2 do artigo: parâmetros universais do PDG 2016 e de três ajustes deste trabalho.

  (A) só reações com alvo de próton (p̄(p)p, pi∓p, K∓p, Sigma-p), sem raios cósmicos: scripts/ajuste_universal.py
  (B) todas as reações, base próxima à do PDG 2016: scripts/ajuste_base_pdg2016.py
  (C) ajuste final, todas as reações e todos os dados: scripts/ajuste_completo.py

Refaz os três ajustes (leva alguns minutos) e escreve tabelas/parametros_universais.tex e
data/processed/parametros_universais.csv.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import chi2 as dist_chi2

import ajuste_base_pdg2016 as B
import ajuste_completo as C
import ajuste_universal as U
from ajuste_total import SEPARADOR_DECIMAL, fmt
from modelo_heisenberg import CANAIS

RAIZ = Path(__file__).resolve().parent.parent


def main():
    rA = U.ajusta(U.carrega(list(CANAIS)))
    dB = B.carrega_base_pdg2016()
    rB = C.ajusta(dB)
    import importlib
    importlib.reload(C)                      # volta às opções do ajuste final
    rC = C.ajusta(C.carrega())
    s = SEPARADOR_DECIMAL
    cel = lambda v, e: "$" + "\\pm".join(fmt(v, e, s)) + "$"
    q = lambda x: f"{x:.2f}".replace(".", s)
    linhas, tabela = [], []
    rot = {"M": "$M$ (GeV)", "H": "$H$ (mb)", "eta1": r"$\eta_1$", "eta2": r"$\eta_2$", "lambda": r"$\lambda$",
           "delta": r"$\delta$ ($10^{-3}$)"}
    for k, nome in rot.items():
        esc = 1e3 if k == "delta" else 1.0
        cols = [cel(C.PDG[k][0] * esc, C.PDG[k][1] * esc)]
        for nome_aj, r in zip("ABC", (rA, rB, rC)):
            cols.append(cel(r[k][0] * esc, r[k][1] * esc) if k in r else "---")
            if k in r:
                linhas.append(dict(parametro=k, ajuste=nome_aj, valor=r[k][0], erro=r[k][1]))
        tabela.append(f"{nome} & " + " & ".join(cols) + r" \\")
    p = [dist_chi2.sf(r["chi2"], r["dof"]) for r in (rA, rB, rC)]
    tabela.append(r"$N$ (pontos) & " + " & ".join(str(x) for x in [C.PDG_N, rA["N"], rB["N"], rC["N"]]) + r" \\")
    tabela.append(r"$\chi^2/\nu$ & " + " & ".join(q(x) for x in [C.PDG_CHI2_DOF] + [r["chi2"] / r["dof"] for r in
                                                                                     (rA, rB, rC)]) + r" \\")
    tabela.append(r"$p$-valor & " + " & ".join(q(x) for x in [C.PDG_P_VALUE] + p) + r" \\")
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Par\^ametros universais do ajuste global de $\sigma_{\mathrm{tot}}$ e $\rho$ ($\sqrt{s}\geq5$~GeV), "
         r"comparados com os do PDG 2016. (A) Ajuste restrito \`as rea\c{c}\~oes com alvo de pr\'oton. (B) Todas as "
         r"rea\c{c}\~oes, base de dados pr\'oxima \`a do PDG 2016. (C) Ajuste final, com todas as rea\c{c}\~oes e "
         r"todos os dados. Incertezas de um desvio-padr\~ao.}",
         r"\label{tab:parametros_universais}", r"\begin{tabular}{lcccc}", r"\toprule",
         r" & PDG 2016 & (A) alvo de pr\'oton & (B) base do PDG 2016 & (C) este trabalho \\", r"\midrule",
         *tabela, r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RAIZ / "tabelas" / "parametros_universais.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(linhas).to_csv(RAIZ / "data" / "processed" / "parametros_universais.csv", index=False,
                                float_format="%.6g")
    for nome, r, pv in zip("ABC", (rA, rB, rC), p):
        print(f"({nome}) N = {r['N']}, chi2/dof = {r['chi2'] / r['dof']:.3f}, p = {pv:.2f}, "
              f"M = {r['M'][0]:.4f} ± {r['M'][1]:.4f}")
    print("salvo:", RAIZ / "tabelas" / "parametros_universais.tex")


if __name__ == "__main__":
    main()
