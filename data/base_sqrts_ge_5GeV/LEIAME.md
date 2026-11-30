# Base de dados do ajuste global (corte √s ≥ 5 GeV)

Gerada por `scripts/gera_base_dados.py` a partir dos arquivos do PDG 2022 (`data/raw_2022/`). É exatamente o conjunto
usado em `scripts/ajuste_completo.py`, o ajuste global como no PDG 2016 (35 parâmetros).

- Corte: **√s ≥ 5 GeV**.
- Todos os pontos do PDG 2022, inclusive os 14 de raios cósmicos e os de ρ do pn (decisão de 25/11), menos
  as 16 extrações de σ(π⁺p) por modelo (PETROV, RYUTIN, KHOZE), que não são medidas, e 1 ponto de np sem erro
  (WARD 75B).
- Mais 5 medidas de 13 TeV que não estão no PDG 2022 (`data/extra/medidas_adicionais.csv`, com a fonte de
  cada uma): ATLAS (σ_tot e ρ) e TOTEM (σ_tot e os dois valores de ρ, 0,09 e 0,10, do mesmo artigo). Coluna
  `origem`: "PDG 2022" ou "adicionada (data/extra)".
- Erros: estatístico e sistemático somados em quadratura, separados para cima (`erro_mais`) e para baixo
  (`erro_menos`); `erro` é a média dos dois, usada como peso no χ².
- √s calculado com a massa de cada projétil e alvo (GeV): m_p = 0,938272; m_n = 0,939565; m_d = 1,875613; m_π = 0,13957; m_K = 0,493677; m_Σ = 1,197449; fóton com massa 0 na cinemática. O arquivo de
  γγ do PDG já traz √s (coluna ECM).
- σ_tot em mb em todas as reações (nos fótons os valores são pequenos: γp ~ 0,1 mb, γγ ~ 0,0004 mb).
- ρ: pp, p̄p, pn, π±p e K±p (p̄n e K⁻n não têm pontos de ρ acima de 5 GeV).
- `flag_W`: marca W da última coluna dos arquivos do PDG (sem definição no PDG; mantida só como informação).

Total: **1105 pontos** (954 de σ_tot e 151 de ρ). Arquivo único: `base_completa.csv`, com duas colunas
a mais que os arquivos por reação:
- `grupo`: grupo da tabela do PDG 2016 a que o ponto pertence (p̄(p)/p, K∓/d, γ/p…);
- `ajuste_universal`: `True` para os 564 pontos (430 de σ_tot e
  134 de ρ) do ajuste anterior, `scripts/ajuste_universal.py` (pp, p̄p, π±p, K±p
  e Σ⁻p).

## Pontos por grupo, comparados com o PDG 2016

| Grupo | Este trabalho | PDG 2016 |
|---|---|---|
| p̄(p)/p | 270 | 258 |
| p̄(p)/n | 111 | 67 |
| Σ⁻/p | 9 | 9 |
| π∓/p | 183 | 183 |
| K∓/p | 121 | 121 |
| K∓/n | 64 | 64 |
| γ/p | 41 | 41 |
| γ/γ | 38 | 37 |
| γ/d | 13 | 13 |
| p̄(p)/d | 85 | 85 |
| π∓/d | 92 | 92 |
| K∓/d | 78 | 78 |
| **Total** | **1105** | **1048** |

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
| pp | p̄(p)/p | `pp_sigma_tot.csv` | σ_tot | 130 | 5.0–94998 |
| pp | p̄(p)/p | `pp_rho.csv` | ρ | 69 | 5.3–13000 |
| p̄p | p̄(p)/p | `pbarp_sigma_tot.csv` | σ_tot | 59 | 5.2–1800 |
| p̄p | p̄(p)/p | `pbarp_rho.csv` | ρ | 12 | 11.5–1800 |
| pn | p̄(p)/n | `pn_sigma_tot.csv` | σ_tot | 34 | 5.3–26 |
| pn | p̄(p)/n | `pn_rho.csv` | ρ | 14 | 5.6–27 |
| p̄n | p̄(p)/n | `pbarn_sigma_tot.csv` | σ_tot | 33 | 5.2–23 |
| np | p̄(p)/n | `np_sigma_tot.csv` | σ_tot | 30 | 5.1–24 |
| Σ⁻p | Σ⁻/p | `sigmamp_sigma_tot.csv` | σ_tot | 9 | 6.1–35 |
| π⁺p | π∓/p | `pipp_sigma_tot.csv` | σ_tot | 50 | 5.2–25 |
| π⁺p | π∓/p | `pipp_rho.csv` | ρ | 8 | 9.0–19 |
| π⁻p | π∓/p | `pimp_sigma_tot.csv` | σ_tot | 95 | 5.0–35 |
| π⁻p | π∓/p | `pimp_rho.csv` | ρ | 30 | 7.6–25 |
| K⁺p | K∓/p | `kpp_sigma_tot.csv` | σ_tot | 40 | 5.1–24 |
| K⁺p | K∓/p | `kpp_rho.csv` | ρ | 10 | 5.2–19 |
| K⁻p | K∓/p | `kmp_sigma_tot.csv` | σ_tot | 63 | 5.1–24 |
| K⁻p | K∓/p | `kmp_rho.csv` | ρ | 8 | 5.2–19 |
| K⁺n | K∓/n | `kpn_sigma_tot.csv` | σ_tot | 28 | 5.2–24 |
| K⁻n | K∓/n | `kmn_sigma_tot.csv` | σ_tot | 36 | 5.1–24 |
| γp | γ/p | `gammap_sigma_tot.csv` | σ_tot | 41 | 5.0–209 |
| γγ | γ/γ | `gammagamma_sigma_tot.csv` | σ_tot | 38 | 5.0–159 |
| γd | γ/d | `gammadeut_sigma_tot.csv` | σ_tot | 13 | 5.1–8 |
| pd | p̄(p)/d | `pdeut_sigma_tot.csv` | σ_tot | 47 | 5.0–37 |
| p̄d | p̄(p)/d | `pbardeut_sigma_tot.csv` | σ_tot | 38 | 5.2–32 |
| π⁺d | π∓/d | `pipdeut_sigma_tot.csv` | σ_tot | 36 | 5.1–36 |
| π⁻d | π∓/d | `pimdeut_sigma_tot.csv` | σ_tot | 56 | 5.1–37 |
| K⁺d | K∓/d | `kpdeut_sigma_tot.csv` | σ_tot | 32 | 5.1–34 |
| K⁻d | K∓/d | `kmdeut_sigma_tot.csv` | σ_tot | 46 | 5.1–34 |
