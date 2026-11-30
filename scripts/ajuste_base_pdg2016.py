"""Ajuste completo (35 parâmetros) com a base de dados próxima à do PDG 2016 (coluna B da Tabela 2 do artigo).

Mesma parametrização e mesmo código de scripts/ajuste_completo.py, mas só com os dados que o PDG 2016 usou:
sem os pontos de rho do pn, sem o np (feixe de nêutron), sem raios cósmicos e sem as medidas de 13 TeV acrescentadas
em data/extra. Serve para validar o procedimento: com essa base, os parâmetros universais do PDG 2016 são
recuperados dentro de uma fração de desvio-padrão.

Saída: data/processed/ajuste_base_pdg2016_parametros.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import ajuste_completo as A

PASTA = Path(__file__).resolve().parent.parent / "data" / "processed"


def carrega_base_pdg2016():
    A.INCLUIR_RAIOS_COSMICOS = False
    A.INCLUIR_RHO_NEUTRON = False
    A.INCLUIR_MEDIDAS_ADICIONAIS = False
    A.CANAIS_RHO = ["pp", "pbarp", "pipp", "pimp", "kpp", "kmp"]
    d = A.carrega()
    return d[d["canal"] != "np"].reset_index(drop=True)


def main():
    d = carrega_base_pdg2016()
    r = A.ajusta(d)
    A.imprime(r)
    linhas = []
    for n, v, e in zip(r["nomes"], r["p"], np.sqrt(np.diag(r["cov"]))):
        g, k = n if isinstance(n, tuple) else ("universal", n)
        linhas.append(dict(ajuste="base_pdg2016", grupo=g, parametro=k, valor=v, erro=e))
    linhas.append(dict(ajuste="base_pdg2016", grupo="universal", parametro="H", valor=r["H"][0], erro=r["H"][1]))
    linhas.append(dict(ajuste="base_pdg2016", grupo="total", parametro="chi2/dof", valor=r["chi2"] / r["dof"],
                       erro=np.nan))
    linhas.append(dict(ajuste="base_pdg2016", grupo="total", parametro="p_value", valor=r["p_value"], erro=np.nan))
    pd.DataFrame(linhas).to_csv(PASTA / "ajuste_base_pdg2016_parametros.csv", index=False, float_format="%.6g")
    print("salvo:", PASTA / "ajuste_base_pdg2016_parametros.csv")
    return r


if __name__ == "__main__":
    main()
