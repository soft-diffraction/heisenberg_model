"""Processa os dados hadrônicos do PDG: pp e p̄p (sigma_total e sigma_elástico) e, para o ajuste global da
universalidade (reunião de 12/11/2026), sigma_total de pi+p, pi-p, K+p, K-p e Sigma-p. Reunião de 19/11/2026: também
alvos de nêutron (pn, p̄n, K±n), de dêuteron (pd, p̄d, pi±d, K±d) e fótons (gamma p, gamma d, gamma gamma).

Entrada : data/raw_2022/rpp2022-<canal>_<tipo>.dat   (arquivos originais do PDG 2022)
Saída   : data/processed/<canal>_<tipo>.csv     (colunas: sqrt_s, sigma, erro_mais, erro_menos, ...)

Passos:
  1. lê o .dat (separando por espaços em branco, pois o formato não é totalmente fixo);
  2. converte p_lab (GeV/c) em sqrt(s) (GeV);
  3. mantém apenas sqrt(s) >= SQRT_S_MIN;
  4. converte o erro sistemático de % para mb;
  5. soma erro estatístico e sistemático em quadratura, separadamente para o lado + e o lado -
     (sem fazer média dos erros assimétricos).

Unidades finais: sqrt_s em GeV; sigma e erros em mb.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- parâmetros
ANO = 2022                  # edição do PDG
M_P = 0.938272              # massa do próton (GeV); p̄ tem a mesma massa
M_N = 0.939565              # massa do nêutron (GeV)
M_D = 1.875613              # massa do dêuteron (GeV)
M_PI, M_K = 0.13957, 0.493677
# massa do projétil (GeV) de cada canal (fóton: 0 na cinemática)
MASSA_FEIXE = {"pp": M_P, "pbarp": M_P, "pipp": M_PI, "pimp": M_PI,
               "kpp": M_K, "kmp": M_K, "sigmamp": 1.197449,
               "pn": M_P, "pbarn": M_P, "np": M_N, "kpn": M_K, "kmn": M_K,
               "pdeut": M_P, "pbardeut": M_P, "pipdeut": M_PI, "pimdeut": M_PI, "kpdeut": M_K, "kmdeut": M_K,
               "gammap": 0.0, "gammadeut": 0.0, "gammagamma": 0.0}
# massa do alvo (GeV); quando não está aqui, o alvo é o próton
MASSA_ALVO = {"pn": M_N, "pbarn": M_N, "kpn": M_N, "kmn": M_N,
              "pdeut": M_D, "pbardeut": M_D, "pipdeut": M_D, "pimdeut": M_D, "kpdeut": M_D, "kmdeut": M_D,
              "gammadeut": M_D}
# canais cujo arquivo já traz sqrt(s) (coluna ECM) no lugar de p_lab, e nome do arquivo quando foge do padrão
COLUNA_ECM = {"gammagamma"}
ARQUIVO = {("gammagamma", "total"): "rpp{ano}-gammagamma_hadrons.dat"}
SQRT_S_MIN = 5.0            # GeV, corte pedido pelo professor
USAR_FORMULA_EXATA = True   # False -> aproximação s = 2*m*p_lab (alta energia)
EXCLUIR_FLAG_W = False      # True -> descarta pontos marcados com 'W' (significado a confirmar)

# Descarte pedido pelo professor (reunião de 19/10/2026), SÓ para sigma_elástico:
# pontos de baixa energia com erro grande não ajudam na análise estatística.
# Critério adotado (a confirmar com ele): sqrt(s) < DESCARTE_SQRT_S_MAX E erro relativo > DESCARTE_ERRO_REL.
DESCARTE_SQRT_S_MAX = 20.0  # GeV
DESCARTE_ERRO_REL = 0.10    # 10 %

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RAW = RAIZ / "data" / "raw_2022"   # arquivos do PDG 2022 (data/raw_2016: edição de 2016, só para comparação)
PASTA_OUT = RAIZ / "data" / "processed"

CANAIS = ["pp", "pbarp"]
TIPOS = ["total", "elastic"]
CANAIS_SO_TOTAL = ["pipp", "pimp", "kpp", "kmp", "sigmamp",   # só sigma_total (universalidade)
                   "pn", "pbarn", "np", "kpn", "kmn",            # nêutron (19/11/2026; np = feixe de nêutron, 25/11)
                   "pdeut", "pbardeut", "pipdeut", "pimdeut", "kpdeut", "kmdeut",   # alvo de dêuteron
                   "gammap", "gammadeut", "gammagamma"]          # fótons
# rho = Re/Im da amplitude elástica para frente (arquivos *_elastic.reim, coluna ALPHA); pedido de 13/11/2026
CANAIS_RHO = ["pp", "pbarp", "pipp", "pimp", "kpp", "kmp", "pn", "pbarn", "kmn"]


# ------------------------------------------------------------------ funções
def sqrt_s_de_plab(p_lab, m_feixe=M_P, m_alvo=M_P, exata=USAR_FORMULA_EXATA):
    """Converte p_lab (GeV/c, alvo fixo) em sqrt(s) (GeV): s = m_a^2 + m_b^2 + 2 m_b sqrt(p_lab^2 + m_a^2)."""
    p_lab = np.asarray(p_lab, dtype=float)
    if exata:
        s = m_feixe**2 + m_alvo**2 + 2 * m_alvo * np.sqrt(p_lab**2 + m_feixe**2)
    else:
        s = 2 * m_alvo * p_lab
    return np.sqrt(s)


def le_dat(caminho):
    """Lê um .dat do PDG. Colunas após o número do ponto:
    PLAB, PLAB_MIN, PLAB_MAX, SIG(mb), STAT+, STAT-, SYS+(%), SYS-(%), referência..., [flag]
    """
    linhas = []
    for linha in caminho.read_text().splitlines():
        t = linha.split()
        if len(t) < 9 or not t[0].isdigit():
            continue  # cabeçalho ou linha vazia
        try:
            v = [float(x) for x in t[1:9]]
        except ValueError:
            continue
        linhas.append({
            "plab": v[0], "sigma": v[3],
            "stat_mais": v[4], "stat_menos": v[5],
            "sist_mais_pct": v[6], "sist_menos_pct": v[7],
            "referencia": " ".join(t[9:-1]) if t[-1] == "W" else " ".join(t[9:]),
            "flag_W": t[-1] == "W",
        })
    return pd.DataFrame(linhas)


def processa(df, tipo, canal="pp"):
    """Aplica conversão de energia, corte e soma de erros em quadratura."""
    df = df.copy()
    if canal in COLUNA_ECM:     # a coluna já é sqrt(s) (gamma gamma)
        df["sqrt_s"] = df["plab"]
    else:
        df["sqrt_s"] = sqrt_s_de_plab(df["plab"], m_feixe=MASSA_FEIXE[canal], m_alvo=MASSA_ALVO.get(canal, M_P))
    df = df[df["sqrt_s"] >= SQRT_S_MIN]
    if EXCLUIR_FLAG_W:
        df = df[~df["flag_W"]]

    # erros assimétricos: NÃO se faz média (orientação do professor).
    # Cada lado soma estatístico e sistemático em quadratura.
    sist_mais = df["sist_mais_pct"] / 100.0 * df["sigma"].abs()    # % -> mb (ou % de rho)
    sist_menos = df["sist_menos_pct"] / 100.0 * df["sigma"].abs()
    df["erro_mais"] = np.sqrt(df["stat_mais"]**2 + sist_mais**2)
    df["erro_menos"] = np.sqrt(df["stat_menos"]**2 + sist_menos**2)

    # pontos com erro estatístico zero: marcados para investigar no artigo original
    df["flag_stat_zero"] = (df["stat_mais"] == 0) & (df["stat_menos"] == 0)
    # descarte de baixo sqrt(s) com erro grande (só sigma_elástico). A linha continua no CSV,
    # marcada com descartar_ruido=True, para os scripts de gráfico/ajuste poderem ignorá-la.
    erro_rel = 0.5 * (df["erro_mais"] + df["erro_menos"]) / df["sigma"].abs()
    df["descartar_ruido"] = (tipo == "elastic") & (df["sqrt_s"] < DESCARTE_SQRT_S_MAX) \
                            & (erro_rel > DESCARTE_ERRO_REL)
    df = df.sort_values("sqrt_s")
    return df[["sqrt_s", "sigma", "erro_mais", "erro_menos",
               "referencia", "flag_W", "flag_stat_zero", "descartar_ruido"]]


def main():
    PASTA_OUT.mkdir(parents=True, exist_ok=True)
    pares = [(c, tp) for c in CANAIS for tp in TIPOS] + [(c, "total") for c in CANAIS_SO_TOTAL] \
        + [(c, "rho") for c in CANAIS_RHO]
    for canal, tipo in pares:
        padrao = f"rpp{{ano}}-{canal}_elastic.reim" if tipo == "rho" else f"rpp{{ano}}-{canal}_{tipo}.dat"
        entrada = PASTA_RAW / ARQUIVO.get((canal, tipo), padrao).format(ano=ANO)
        if not entrada.exists():
            print(f"{canal:6s} {tipo:8s}: arquivo {entrada.name} não encontrado em data/raw_2022/ (canal ignorado)")
            continue
        bruto = le_dat(entrada)
        limpo = processa(bruto, tipo, canal)
        if tipo == "rho":   # a coluna de valor é rho (adimensional), não sigma
            limpo = limpo.rename(columns={"sigma": "rho"})
        saida = PASTA_OUT / f"{canal}_{tipo}.csv"
        limpo.to_csv(saida, index=False, float_format="%.6g")
        print(f"{canal:6s} {tipo:8s}: {len(bruto):3d} pontos lidos -> "
              f"{len(limpo):3d} com sqrt(s) >= {SQRT_S_MIN} GeV  ({saida.name})")
        n_desc = int(limpo["descartar_ruido"].sum())
        if n_desc:
            print(f"    {n_desc} pontos marcados para descarte (baixo sqrt(s), erro relativo > {DESCARTE_ERRO_REL:.0%})")
        zeros = limpo[limpo["flag_stat_zero"]]
        for _, r in zeros.iterrows():
            if tipo != "rho":
                print(f"    [stat = 0] sqrt_s={r.sqrt_s:.4g} GeV, sigma={r.sigma} mb, {r.referencia}")


if __name__ == "__main__":
    main()
