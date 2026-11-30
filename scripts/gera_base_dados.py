"""Gera a base de dados usada no ajuste global (sigma_tot e rho), por reação e completa, com o corte sqrt(s) >= 5 GeV.

É exatamente o conjunto que entra em scripts/ajuste_completo.py (mesma função `carrega`), o ajuste global como no
PDG 2016 (reunião de 19/11/2026):
  - reações: pp, p̄p, pi±p, K±p e Sigma-p; nêutron (pn, p̄n, np, K±n); alvos de dêuteron (pd, p̄d, pi±d, K±d);
    fótons (gamma p, gamma d, gamma gamma). sigma_tot de todas; rho de pp, p̄p, pn, pi±p e K±p;
  - corte sqrt(s) >= 5 GeV;
  - todos os pontos do PDG 2022, inclusive raios cósmicos e o rho do pn (decisão de 25/11/2026), menos as
    extrações de pi+p por modelo (PETROV 2010, RYUTIN 2017, KHOZE 2017) e um ponto de np sem erro;
  - mais as medidas de 13 TeV que não estão no PDG 2022 (data/extra/medidas_adicionais.csv): ATLAS (sigma_tot e
    rho) e TOTEM (sigma_tot e os dois valores de rho); coluna `origem`;
  - erros: estatístico e sistemático somados em quadratura, separados para cima e para baixo; `erro` = média dos
    dois lados, usada como peso no chi^2.
A coluna `ajuste_universal` marca os pontos do ajuste anterior (scripts/ajuste_universal.py: pp, p̄p, pi±p, K±p e
Sigma-p), para os dois ajustes poderem ser refeitos a partir do mesmo arquivo.

Entrada: data/processed/<canal>_total.csv e <canal>_rho.csv  (rodar scripts/processa_pdg.py antes)
Saída  : data/base_sqrts_ge_5GeV/<canal>_sigma_tot.csv, <canal>_rho.csv, base_completa.csv e LEIAME.md
"""
from pathlib import Path

import pandas as pd

from ajuste_completo import ARQ_ADICIONAIS, NOME_PDG, carrega
from ajuste_universal import CORTE, EXCLUIR_REFS, PDG_GRUPOS
from modelo_heisenberg import CANAIS, CANAIS_COMPLETO, GRUPOS_COMPLETO

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "data" / f"base_sqrts_ge_{CORTE:g}GeV"
NOMES = {"pp": "pp", "pbarp": "p̄p", "pn": "pn", "np": "np", "pbarn": "p̄n", "sigmamp": "Σ⁻p", "pipp": "π⁺p", "pimp": "π⁻p",
         "kpp": "K⁺p", "kmp": "K⁻p", "kpn": "K⁺n", "kmn": "K⁻n", "gammap": "γp", "gammagamma": "γγ",
         "gammadeut": "γd", "pdeut": "pd", "pbardeut": "p̄d", "pipdeut": "π⁺d", "pimdeut": "π⁻d", "kpdeut": "K⁺d",
         "kmdeut": "K⁻d"}
COLUNAS = ["reacao", "observavel", "sqrt_s_GeV", "valor", "erro_mais", "erro_menos", "erro", "unidade",
           "referencia", "flag_W", "origem"]                # colunas dos arquivos por reação
COLUNAS_BASE = COLUNAS + ["grupo", "ajuste_universal"]   # base completa: + grupo do PDG e ajuste anterior
MASSAS = "m_p = 0,938272; m_n = 0,939565; m_d = 1,875613; m_π = 0,13957; m_K = 0,493677; m_Σ = 1,197449"


def main():
    d = carrega()
    d = d.assign(reacao=d["canal"], observavel=d["obs"].map({"sigma": "sigma_tot", "rho": "rho"}),
                 sqrt_s_GeV=d["sqrt_s"], valor=d["y"], erro=d["err"],
                 unidade=d["obs"].map({"sigma": "mb", "rho": "adimensional"}),
                 grupo=d["grupo"].map(NOME_PDG),
                 ajuste_universal=d["canal"].isin(list(CANAIS)) & ~d["cosmico"] & (d["origem"] == "PDG 2022"))
    d = d.sort_values(["reacao", "observavel", "sqrt_s_GeV"])[COLUNAS_BASE]
    SAIDA.mkdir(parents=True, exist_ok=True)

    linhas = []
    for canal in CANAIS_COMPLETO:
        for obs in ("sigma_tot", "rho"):
            x = d[(d["reacao"] == canal) & (d["observavel"] == obs)]
            if len(x):
                x[COLUNAS].to_csv(SAIDA / f"{canal}_{obs}.csv", index=False, float_format="%.6g")
                grupo = NOME_PDG[CANAIS_COMPLETO[canal][0]]
                linhas.append(f"| {NOMES[canal]} | {grupo} | `{canal}_{obs}.csv` | "
                              f"{obs.replace('sigma_tot', 'σ_tot').replace('rho', 'ρ')} | {len(x)} | "
                              f"{x['sqrt_s_GeV'].min():.1f}–{x['sqrt_s_GeV'].max():.0f} |")
    d.to_csv(SAIDA / "base_completa.csv", index=False, float_format="%.6g")
    n_sig, n_rho = (d["observavel"] == "sigma_tot").sum(), (d["observavel"] == "rho").sum()
    d_cos = carrega()["cosmico"].sum()
    n_extra = (d["origem"] != "PDG 2022").sum()
    u = d[d["ajuste_universal"]]

    grupos = []
    for g in GRUPOS_COMPLETO:
        nome = NOME_PDG[g]
        grupos.append(f"| {nome} | {(d['grupo'] == nome).sum()} | {PDG_GRUPOS[nome][0]} |")

    leiame = f"""# Base de dados do ajuste global (corte √s ≥ {CORTE:g} GeV)

Gerada por `scripts/gera_base_dados.py` a partir dos arquivos do PDG 2022 (`data/raw_2022/`). É exatamente o conjunto
usado em `scripts/ajuste_completo.py`, o ajuste global como no PDG 2016 (35 parâmetros).

- Corte: **√s ≥ {CORTE:g} GeV**.
- Todos os pontos do PDG 2022, inclusive os {int(d_cos)} de raios cósmicos e os de ρ do pn (decisão de 25/11), menos
  as 16 extrações de σ(π⁺p) por modelo ({', '.join(EXCLUIR_REFS)}), que não são medidas, e 1 ponto de np sem erro
  (WARD 75B).
- Mais {int(n_extra)} medidas de 13 TeV que não estão no PDG 2022 (`{ARQ_ADICIONAIS.relative_to(RAIZ)}`, com a fonte de
  cada uma): ATLAS (σ_tot e ρ) e TOTEM (σ_tot e os dois valores de ρ, 0,09 e 0,10, do mesmo artigo). Coluna
  `origem`: "PDG 2022" ou "adicionada (data/extra)".
- Erros: estatístico e sistemático somados em quadratura, separados para cima (`erro_mais`) e para baixo
  (`erro_menos`); `erro` é a média dos dois, usada como peso no χ².
- √s calculado com a massa de cada projétil e alvo (GeV): {MASSAS}; fóton com massa 0 na cinemática. O arquivo de
  γγ do PDG já traz √s (coluna ECM).
- σ_tot em mb em todas as reações (nos fótons os valores são pequenos: γp ~ 0,1 mb, γγ ~ 0,0004 mb).
- ρ: pp, p̄p, pn, π±p e K±p (p̄n e K⁻n não têm pontos de ρ acima de 5 GeV).
- `flag_W`: marca W da última coluna dos arquivos do PDG (sem definição no PDG; mantida só como informação).

Total: **{len(d)} pontos** ({n_sig} de σ_tot e {n_rho} de ρ). Arquivo único: `base_completa.csv`, com duas colunas
a mais que os arquivos por reação:
- `grupo`: grupo da tabela do PDG 2016 a que o ponto pertence (p̄(p)/p, K∓/d, γ/p…);
- `ajuste_universal`: `True` para os {len(u)} pontos ({(u['observavel'] == 'sigma_tot').sum()} de σ_tot e
  {(u['observavel'] == 'rho').sum()} de ρ) do ajuste anterior, `scripts/ajuste_universal.py` (pp, p̄p, π±p, K±p
  e Σ⁻p).

## Pontos por grupo, comparados com o PDG 2016

| Grupo | Este trabalho | PDG 2016 |
|---|---|---|
""" + "\n".join(grupos) + f"""
| **Total** | **{len(d)}** | **{sum(n for n, _ in PDG_GRUPOS.values())}** |

Diferenças em relação ao PDG 2016 (conferidas ponto a ponto contra os arquivos da edição de 2016, `data/raw_2016/`,
em 25/11; dos 30 arquivos, só `pp_total`, `pp_elastic.reim` e `pipp_total` mudaram de 2016 para 2022):
- p̄(p)/p: o PDG 2016 tem 258 = 244 pontos do seu arquivo + ATLAS 7 TeV (citado no texto, ref. [5], e ausente do
  arquivo de 2016) + 13 de raios cósmicos. Temos a mais 5 σ_tot do LHC publicados depois (TOTEM 2,76 TeV, ATLAS
  8 TeV, TOTEM 8 TeV de 2016 e TOTEM 13 TeV ×2), o ρ do TOTEM em 8 TeV, o raio cósmico ABBASI 15 e as 5 medidas
  adicionais de 13 TeV: 258 + 6 + 1 + 5 = 270.
- p̄(p)/n: 67 do PDG 2016 (σ_tot de pn e p̄n) + 14 de ρ do pn + 30 de np = 111.
- π∓/p: o arquivo de 2022 ganhou 16 extrações de σ(π⁺p) por modelo que não estavam em 2016; ficam fora.
- γ/γ: 38 contra 37, com arquivos idênticos nas duas edições (dois pontos estão exatamente em √s = 5 GeV; o PDG
  2016 deve ter deixado um deles fora).

## Arquivos por reação

| Reação | Grupo | Arquivo | Observável | Pontos | √s (GeV) |
|---|---|---|---|---|---|
""" + "\n".join(linhas) + "\n"
    (SAIDA / "LEIAME.md").write_text(leiame, encoding="utf-8")
    print(leiame)


if __name__ == "__main__":
    main()
