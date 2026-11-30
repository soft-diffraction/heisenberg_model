"""Modelo de Heisenberg com termos de Regge (convenção do PDG 2016): sigma_tot e rho.

Este módulo reúne só as fórmulas, para poderem ser usadas por qualquer script ou notebook:

    sigma^{a∓b}(s) = H ln^2(s/s_M^ab) + P^ab + R1^ab (s/s_M^ab)^(-eta1) ± R2^ab (s/s_M^ab)^(-eta2)

    rho^{a∓b}(s)   = [ pi H ln(s/s_M^ab) - R1^ab (s/s_M^ab)^(-eta1) tan(eta1 pi/2)
                       ± R2^ab (s/s_M^ab)^(-eta2) cot(eta2 pi/2) ] / sigma^{a∓b}(s)

    H = pi (hbar c)^2 / M^2,      s_M^ab = (m_a + m_b + M)^2,      m_b = m_p (alvo próton).

  - H ln^2(s/s_M): crescimento geométrico do modelo de Heisenberg (o Pomeron); universal, igual para todos os
    processos (M é um só);
  - P: termo constante (Pomeranchuk), próprio de cada processo;
  - R1, R2: termos de Regge, caem como ~1/sqrt(s); R2 troca de sinal entre partícula e antipartícula
    (+ para p̄p, pi-p e K-p; - para pp, pi+p, K+p e Sigma-p, como no PDG 2016);
  - eta1, eta2: expoentes de Regge, universais;
  - rho = Re/Im da amplitude elástica para frente, pela relação de dispersão do PDG 2016 (derivada de sigma em ln s).

Unidades: sqrt(s) em GeV, s em GeV^2, sigma e P, R1, R2 em mb, M em GeV.

Uso:
    from modelo_heisenberg import sigma_tot, rho_canal, le_parametros
    par = le_parametros()                       # parâmetros do ajuste global (todos os processos)
    sigma_tot(13000, "pp", par)                 # sigma_tot do pp a 13 TeV, em mb
    rho_canal(13000, "pp", par)

Rodar este arquivo diretamente imprime uma tabela de previsões com os parâmetros do ajuste global.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HC2 = 0.3893794              # (hbar c)^2 em mb GeV^2
M_P = 0.938272               # massa do próton (GeV)
MASSA_GRUPO = {"pp": M_P, "pi": 0.13957, "k": 0.493677, "sigma": 1.197449}
# canal: (grupo de parâmetros, sinal de R2, massa do projétil em GeV); o alvo é sempre o próton
CANAIS = {"pp": ("pp", -1, M_P), "pbarp": ("pp", +1, M_P),
          "pipp": ("pi", -1, 0.13957), "pimp": ("pi", +1, 0.13957),
          "kpp": ("k", -1, 0.493677), "kmp": ("k", +1, 0.493677),
          "sigmamp": ("sigma", -1, 1.197449)}
GRUPOS = ["pp", "pi", "k", "sigma"]

PARAMETROS_CSV = Path(__file__).resolve().parent.parent / "data" / "processed" / "ajuste_universal_parametros.csv"
PARAMETROS_COMPLETO_CSV = PARAMETROS_CSV.with_name("ajuste_completo_parametros.csv")

# ------------------------------------------------------------------------------------------------------------------
# Ajuste completo (reunião de 19/11/2026), como no PDG 2016: também alvos de nêutron e de dêuteron, gamma p,
# gamma d e gamma gamma.
#   - nêutron: tratado como o próton, com a sua própria massa em s_M;
#   - dêuteron (sombra, "shadowing"): H_d = lambda * H, com lambda livre (esperado entre 1 e 2);
#   - fótons (fatorização): o fóton vira um par quark-antiquark com probabilidade ~delta << 1, então
#       sigma(gamma p) = delta   * [H ln^2(s/s_M) + P^pp] + R1 (s/s_M)^(-eta1)
#       sigma(gamma d) = delta   * [lambda H ln^2(s/s_M) + P^pd] + R1 (s/s_M)^(-eta1)
#       sigma(gamma gamma) = delta^2 * [H ln^2(s/s_M) + P^pp] + R1 (s/s_M)^(-eta1)
#     com a massa do rho(770) no lugar da massa (nula) do fóton em s_M (m_gamma* = m_rho). O P do fóton é o do
#     próton (ou do dêuteron): não há P próprio para os fótons; eles só têm um termo R1.
#     (No PDF do PDG 2016 a substituição aparece escrita com "pi H"; é erro de digitação: H já contém pi, e com o
#     pi extra a seção de choque gamma p sairia ~70 % acima dos dados do HERA.)
# Parâmetros: M, eta1, eta2, delta, lambda (universais) + P, R1, R2 de 9 grupos hadrônicos + R1 de 3 grupos de
# fótons = 35, como no PDG 2016.
M_N = 0.939565               # massa do nêutron (GeV)
M_D = 1.875613               # massa do dêuteron (GeV)
M_RHO = 0.77526              # massa do rho(770) (GeV), usada como massa do fóton virtual
M_PI, M_K, M_SIGMA = 0.13957, 0.493677, 1.197449
# canal: (grupo, sinal de R2, massa do projétil, massa do alvo, tipo); tipo: "had" (hádron), "deut" (alvo de
# dêuteron), "gp" (gamma p), "gd" (gamma d), "gg" (gamma gamma)
CANAIS_COMPLETO = {
    "pp": ("pp", -1, M_P, M_P, "had"), "pbarp": ("pp", +1, M_P, M_P, "had"),
    "pn": ("pn", -1, M_P, M_N, "had"), "pbarn": ("pn", +1, M_P, M_N, "had"),
    "np": ("pn", -1, M_N, M_P, "had"),        # feixe de nêutron em alvo de próton: mesma reação que pn
    "sigmamp": ("sigma", -1, M_SIGMA, M_P, "had"),
    "pipp": ("pi", -1, M_PI, M_P, "had"), "pimp": ("pi", +1, M_PI, M_P, "had"),
    "kpp": ("k", -1, M_K, M_P, "had"), "kmp": ("k", +1, M_K, M_P, "had"),
    "kpn": ("kn", -1, M_K, M_N, "had"), "kmn": ("kn", +1, M_K, M_N, "had"),
    "gammap": ("gp", 0, M_RHO, M_P, "gp"), "gammagamma": ("gg", 0, M_RHO, M_RHO, "gg"),
    "gammadeut": ("gd", 0, M_RHO, M_D, "gd"),
    "pdeut": ("pd", -1, M_P, M_D, "deut"), "pbardeut": ("pd", +1, M_P, M_D, "deut"),
    "pipdeut": ("pid", -1, M_PI, M_D, "deut"), "pimdeut": ("pid", +1, M_PI, M_D, "deut"),
    "kpdeut": ("kd", -1, M_K, M_D, "deut"), "kmdeut": ("kd", +1, M_K, M_D, "deut"),
}
# mesma ordem da tabela do PDG 2016
GRUPOS_COMPLETO = ["pp", "pn", "sigma", "pi", "k", "kn", "gp", "gg", "gd", "pd", "pid", "kd"]
GRUPOS_FOTON = ("gp", "gg", "gd")          # só R1


def _termos(s, canal, par):
    """Devolve (A, B, x, sinal, p) com sigma = A*ln^2(x) + B + R1 x^-eta1 + sinal R2 x^-eta2 e
    Re = A*pi... (ver sigma_geral e rho_geral)."""
    g, sinal, m_a, m_b, tipo = CANAIS_COMPLETO[canal]
    M = par["M"]
    H = np.pi * HC2 / M**2
    x = s / (m_a + m_b + M) ** 2
    lam, dl = par.get("lambda", 1.0), par.get("delta", 1.0)
    p = par[g]
    if tipo == "had":
        A, B = H, p["P"]
    elif tipo == "deut":
        A, B = lam * H, p["P"]
    elif tipo == "gp":
        A, B = dl * H, dl * par["pp"]["P"]
    elif tipo == "gd":
        A, B = dl * lam * H, dl * par["pd"]["P"]
    else:   # gg
        A, B = dl**2 * H, dl**2 * par["pp"]["P"]
    return A, B, x, sinal, p


def sigma_geral(sqrt_s, canal, par):
    """sigma_tot (mb) de qualquer canal de CANAIS_COMPLETO; par = dicionário de le_parametros(...)."""
    s = np.asarray(sqrt_s, dtype=float) ** 2
    A, B, x, sinal, p = _termos(s, canal, par)
    R2 = p.get("R2", 0.0)
    return A * np.log(x) ** 2 + B + p["R1"] * x ** (-par["eta1"]) + sinal * R2 * x ** (-par["eta2"])


def rho_geral(sqrt_s, canal, par):
    """rho de qualquer canal de CANAIS_COMPLETO (relação de dispersão do PDG 2016)."""
    s = np.asarray(sqrt_s, dtype=float) ** 2
    A, B, x, sinal, p = _termos(s, canal, par)
    R2 = p.get("R2", 0.0)
    re = (np.pi * A * np.log(x) - p["R1"] * x ** (-par["eta1"]) * np.tan(par["eta1"] * np.pi / 2)
          + sinal * R2 * x ** (-par["eta2"]) / np.tan(par["eta2"] * np.pi / 2))
    return re / sigma_geral(sqrt_s, canal, par)


def sigma(s, sinal, m_a, M, eta1, eta2, P, R1, R2):
    """sigma_tot (mb) para s (GeV^2); sinal = sinal de R2 (-1 ou +1), m_a = massa do projétil (GeV)."""
    sM = (m_a + M_P + M) ** 2
    H = np.pi * HC2 / M**2
    x = s / sM
    return H * np.log(x) ** 2 + P + R1 * x ** (-eta1) + sinal * R2 * x ** (-eta2)


def rho(s, sinal, m_a, M, eta1, eta2, P, R1, R2):
    """rho = Re/Im pela relação de dispersão do PDG 2016 (mesmos argumentos de sigma)."""
    sM = (m_a + M_P + M) ** 2
    H = np.pi * HC2 / M**2
    x = s / sM
    re = (np.pi * H * np.log(x) - R1 * x ** (-eta1) * np.tan(eta1 * np.pi / 2)
          + sinal * R2 * x ** (-eta2) / np.tan(eta2 * np.pi / 2))
    return re / sigma(s, sinal, m_a, M, eta1, eta2, P, R1, R2)


def le_parametros(ajuste="todos", arquivo=PARAMETROS_CSV):
    """Lê os parâmetros salvos por ajuste_universal.py ('todos' ou 'pp_pbarp') como dicionário.
    Para o ajuste completo (com nêutron, dêuteron e fótons): le_parametros("completo", PARAMETROS_COMPLETO_CSV)."""
    d = pd.read_csv(arquivo)
    d = d[d["ajuste"] == ajuste]
    par = {r.parametro: r.valor for r in d[d["grupo"] == "universal"].itertuples()}
    for g in dict.fromkeys(GRUPOS + GRUPOS_COMPLETO):
        x = d[d["grupo"] == g]
        if len(x):
            par[g] = {r.parametro: r.valor for r in x.itertuples()}
    return par


def _args(canal, par):
    g, sinal, m_a = CANAIS[canal]
    p = par[g]
    return sinal, m_a, par["M"], par["eta1"], par["eta2"], p["P"], p["R1"], p["R2"]


def sigma_tot(sqrt_s, canal, par):
    """sigma_tot (mb) de um canal ('pp', 'pbarp', 'pipp', 'pimp', 'kpp', 'kmp', 'sigmamp') em sqrt(s) (GeV)."""
    return sigma(np.asarray(sqrt_s, dtype=float) ** 2, *_args(canal, par))


def rho_canal(sqrt_s, canal, par):
    """rho de um canal em sqrt(s) (GeV)."""
    return rho(np.asarray(sqrt_s, dtype=float) ** 2, *_args(canal, par))


if __name__ == "__main__":
    par = le_parametros()
    print("Previsões do ajuste global (todos os processos):")
    print(f"{'canal':8s} {'sqrt(s) (GeV)':>14s} {'sigma_tot (mb)':>15s} {'rho':>8s}")
    for canal in ("pp", "pbarp"):
        for rs in (10, 100, 1800, 7000, 13000, 100000):
            print(f"{canal:8s} {rs:14g} {float(sigma_tot(rs, canal, par)):15.2f} {float(rho_canal(rs, canal, par)):8.3f}")
