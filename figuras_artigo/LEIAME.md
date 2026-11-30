# Figuras do artigo

Scripts que geram as figuras do artigo, a partir da base de dados (`data/base_sqrts_ge_5GeV/base_completa.csv`)
e dos parâmetros do ajuste final (`data/processed/ajuste_completo_parametros.csv`, gerado por `python reproduzir.py`).

```
python reproduzir.py                        # ajustes e tabelas (se ainda não rodou)
python figuras_artigo/figuras_artigo.py     # Figs. 4 a 10
python figuras_artigo/fig_regge.py          # Fig. 2
cd figuras_artigo/tikz && pdflatex fig_canais.tex && pdflatex fig_colisao.tex   # Figs. 1 e 3
```

As figuras em PDF vão para `figs/artigo/`. Os gráficos usam o LaTeX do sistema (`text.usetex=True` no
matplotlib); no Linux, instale também o pacote `cm-super`. As marcas dos eixos usam vírgula decimal.

| Arquivo | Figura do artigo | Conteúdo |
|---|---|---|
| `tikz/fig_canais.tex` | 1 | canais s, t e u; troca de uma partícula no canal t |
| `fig_regge.py` → `fig_regge.pdf` | 2 | gráfico de Chew–Frautschi; Pomeron e Reggeon no ajuste de Donnachie e Landshoff (1992) |
| `tikz/fig_colisao.tex` | 3 | esquema da colisão no modelo de Heisenberg (adaptado de Dosch, Gauron e Nicolescu) |
| `fig1_mecanismo.pdf` | 4 | energia disponível e perfil de absorção em função do parâmetro de impacto |
| `fig2_sigma_nucleon.pdf` | 5 | σ_tot com alvos de núcleon |
| `fig3_rho.pdf` | 6 | parâmetro ρ |
| `fig4_deuteron.pdf` | 7 | alvos de dêuteron |
| `fig5_fotons.pdf` | 8 | γp, γd e γγ |
| `fig6_universalidade.pdf` | 9 | colapso de todos os processos sobre H ln²(s/s_M) |
| `fig7_razoes.pdf` | 10 | razões entre seções de choque médias |

`figuras_artigo.py` também grava `data/processed/chi2_grupos.csv` (contribuição de cada grupo ao χ²) e
`data/processed/previsoes_artigo.csv` (previsões para pp comparadas com as do PDG 2016).
