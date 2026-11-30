# heisenberg_model

Dados e código do ajuste global de seções de choque totais hadrônicas e do parâmetro ρ no modelo de Heisenberg, na parametrização do Particle Data Group (PDG), usados no artigo

> D. A. Fagundes e G. W. Khatib, *O modelo de Heisenberg e a universalidade do crescimento das seções de choque hadrônicas* (Revista Brasileira de Ensino de Física, submetido).

*English summary: data and Python code for a global fit of 1105 measurements of hadronic total cross sections and of the ρ parameter (√s ≥ 5 GeV, twelve groups of reactions: p̄(p)p, p̄(p)n, Σ⁻p, π∓p, K∓p, K∓n, γp, γγ, γd, p̄(p)d, π∓d, K∓d), with a universal Heisenberg ln²s rise, in the PDG 2016 parametrization. Running `python reproduzir.py` rebuilds every table and figure from the original PDG files.*

## O modelo

Seção de choque total, na convenção do PDG 2016:

σ^{a∓b}(s) = H ln²(s/s_M^{ab}) + P^{ab} + R₁^{ab} (s/s_M^{ab})^{−η₁} ± R₂^{ab} (s/s_M^{ab})^{−η₂},  H = π(ħc)²/M²,  s_M^{ab} = (m_a + m_b + M)²,

com o sinal superior para a partícula (por exemplo, − para pp e + para p̄p). M, η₁ e η₂ são universais; P, R₁ e R₂ são próprios de cada grupo de reações. O parâmetro ρ = Re F/Im F vem das relações de dispersão derivativas, sem parâmetros adicionais:

ρ^{a∓b}(s) = [πH ln(s/s_M) − R₁ (s/s_M)^{−η₁} tan(πη₁/2) ± R₂ (s/s_M)^{−η₂} cot(πη₂/2)] / σ^{a∓b}(s).

- **Alvos de dêuteron** (sombreamento): H → λH, com um único λ.
- **Fótons** (fatorização): H ln² + P → δ[H ln² + P^{pp}] para γp, δ[λH ln² + P^{pd}] para γd e δ²[H ln² + P^{pp}] para γγ, só com o termo R₁ e com a massa do ρ(770) no lugar da massa do fóton em s_M.
- **35 parâmetros livres**: M, η₁, η₂, λ, δ (universais); P, R₁, R₂ de nove grupos hadrônicos; R₁ de três grupos de fótons.

As fórmulas estão em `scripts/modelo_heisenberg.py` (funções `sigma_geral` e `rho_geral`, que aceitam qualquer reação).

## Dados

- **Fonte:** arquivos de seções de choque totais (`*_total.dat`) e de ρ (`*_elastic.reim`) da compilação do PDG, edição 2022, em `data/raw_2022/` (originais, sem edição), baixados de https://pdg.lbl.gov/current/xsect/.
- **Medidas posteriores à compilação** (`data/extra/medidas_adicionais.csv`, com a fonte de cada uma): ATLAS em 13 TeV, σ_tot = 104,7 ± 1,1 mb e ρ = 0,098 ± 0,011 ([EPJ C 83 (2023) 441](https://arxiv.org/abs/2207.12246)); TOTEM em 13 TeV, σ_tot = 110,3 ± 3,5 mb e ρ = 0,09 ± 0,01 e 0,10 ± 0,01 ([EPJ C 79 (2019) 785](https://doi.org/10.1140/epjc/s10052-019-7223-4)). Os dois valores de ρ do TOTEM vêm dos mesmos dados.
- **Seleção:** √s ≥ 5 GeV; todos os pontos do PDG 2022, inclusive as 14 estimativas de σ_tot(pp) a partir de raios cósmicos, os 14 pontos de ρ(pn) e as 30 medidas de np; excluídas as 16 extrações de σ(π⁺p) por modelos teóricos (PETROV, RYUTIN, KHOZE), que não são medidas, e um ponto de np sem incerteza.
- **Incertezas:** estatística e sistemática somadas em quadratura, separadamente para cima e para baixo; o peso no χ² é a média dos dois lados.
- **Cinemática:** √s calculado do momento do feixe com a fórmula exata, s = m_a² + m_b² + 2 m_b √(p_lab² + m_a²), com as massas do projétil e do alvo.
- **Base final:** `data/base_sqrts_ge_5GeV/`, com um arquivo por reação e o arquivo único `base_completa.csv` (1105 pontos: 954 de σ_tot e 151 de ρ). A descrição está em `data/base_sqrts_ge_5GeV/LEIAME.md`.
- **Comparação com o PDG 2016:** `data/raw_2016/` traz os arquivos da edição de 2016, usados só para conferir, ponto a ponto, a base do ajuste do PDG 2016 (1048 pontos). Dos 30 arquivos, só `pp_total`, `pp_elastic.reim` e `pipp_total` mudaram de 2016 para 2022.

## Como reproduzir

Python 3.10 ou mais recente:

```
pip install -r requirements.txt
python reproduzir.py
```

Leva cerca de 2 minutos. Os scripts, na ordem em que rodam:

| Script | O que faz | Saídas |
|---|---|---|
| `processa_pdg.py` | lê os arquivos do PDG, calcula √s e soma as incertezas | `data/processed/<reação>_total.csv`, `_rho.csv` |
| `ajuste_universal.py` | ajuste (A): só reações com alvo de próton (564 pontos) | `tabelas/ajuste_universal.tex`, `figs/ajuste_universal*.png` |
| `ajuste_completo.py` | ajuste final (C): todas as reações e todos os dados (1105 pontos); confere o mínimo com o Minuit2 | `tabelas/ajuste_completo.tex` (Tabela 3 do artigo), parâmetros, covariância, correlação, `figs/ajuste_completo*.png` |
| `ajuste_base_pdg2016.py` | ajuste (B): base próxima à do PDG 2016 (1042 pontos), para validar o procedimento | `data/processed/ajuste_base_pdg2016_parametros.csv` |
| `bandas_incerteza.py` | bandas de incerteza por propagação com a matriz de covariância completa e previsões para pp e p̄p | `tabelas/previsoes_pp.tex`, `figs/bandas_*.png`, `data/processed/bandas_incerteza.csv` |
| `gera_base_dados.py` | base de dados final, por reação e completa | `data/base_sqrts_ge_5GeV/` |
| `tabela_parametros_universais.py` | Tabela 2 do artigo: PDG 2016 e os ajustes (A), (B) e (C) | `tabelas/parametros_universais.tex` |

As figuras do artigo são geradas à parte, pelos scripts da pasta `figuras_artigo/` (que exigem LaTeX
instalado); veja `figuras_artigo/LEIAME.md`.

Os demais módulos (`graficos.py`, estilo das figuras; `ajuste_total.py`, ajuste simples B ln²(s/s₀) + Z de pp e p̄p e formatação dos números) são importados pelos scripts acima.

## Método do ajuste

- Minimização do χ² pelo método de Levenberg–Marquardt (`scipy.optimize.curve_fit`, com `absolute_sigma=True`), partindo dos valores do PDG 2016. Incertezas de um desvio-padrão (Δχ² = 1), da matriz de covariância.
- **Conferência com o Minuit2** (pacote `iminuit`: MIGRAD, HESSE e MINOS): mesmo mínimo (χ² = 1106,10); as incertezas do HESSE diferem das do `curve_fit` em no máximo 4 %, e as do MINOS são praticamente simétricas. Comparação em `data/processed/ajuste_completo_minuit.csv`.
- **Estabilidade:** partindo de valores iniciais perturbados em até 30 %, o ajuste converge para o mesmo mínimo.
- **Bandas de incerteza:** Δf(s)² = gᵀ C g, com g = derivadas da curva em relação aos 35 parâmetros e C = matriz de covariância completa (inclusive as correlações). Conferência pelo perfil de χ²: forçando σ_tot(pp, 13 TeV) ou ρ(pp, 13 TeV) a ficar uma banda acima ou abaixo da curva central e reajustando todos os parâmetros, o χ² sobe 0,99 a 1,02 (o esperado é 1).
- **Qualidade:** χ²/ν com ν = N − 35, e p-valor = P(χ² ≥ χ²_min).

## Resultados principais

| | PDG 2016 | (A) alvo de próton | (B) base do PDG 2016 | (C) este trabalho |
|---|---|---|---|---|
| M (GeV) | 2,1206 ± 0,0094 | 2,099 ± 0,011 | 2,118 ± 0,010 | 2,1251 ± 0,0087 |
| H (mb) | 0,2720 ± 0,0024 | 0,2778 ± 0,0028 | 0,2728 ± 0,0026 | 0,2709 ± 0,0022 |
| η₁ | 0,4473 ± 0,0077 | 0,413 ± 0,014 | 0,446 ± 0,012 | 0,452 ± 0,012 |
| η₂ | 0,5486 ± 0,0049 | 0,5414 ± 0,0097 | 0,5487 ± 0,0071 | 0,5497 ± 0,0071 |
| λ | 1,624 ± 0,033 | — | 1,623 ± 0,049 | 1,620 ± 0,049 |
| δ (10⁻³) | 3,063 ± 0,014 | — | 3,064 ± 0,021 | 3,060 ± 0,021 |
| N; χ²/ν; p-valor | 1048; 0,96; 0,80 | 564; 1,07; 0,13 | 1042; 0,98; 0,66 | 1105; 1,03; 0,22 |

Previsão para pp em 13 TeV: σ_tot = 105,3 ± 0,5 mb e ρ = 0,1306 ± 0,0005. As medidas de ρ em 13 TeV (ATLAS e TOTEM) ficam de 3 a 4 desvios-padrão abaixo da previsão, a tensão conhecida da literatura; sem esses três pontos, χ²/ν = 1,003 (p = 0,46).

## Como citar

Se usar estes dados ou este código, cite o artigo acima e a compilação do PDG: R. L. Workman *et al.* (Particle Data Group), Prog. Theor. Exp. Phys. 2022, 083C01 (2022).

## Licença

A definir.
