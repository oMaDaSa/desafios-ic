# Trabalho final · previsão de notas no TMDB

| Para quê | Abra |
| --- | --- |
| Entender as decisões e ensaiar respostas | [Relatório e guia de estudo](01_estudo/guia_trabalho_final.html) |
| Apresentar | [Pasta da dupla](05_entrega/README.md) · [Slides em HTML](05_entrega/apresentacao_trabalho_final.html) · [PDF](05_entrega/slide.pdf) |
| Demonstrar uma previsão | [Construtor de filmes offline](05_entrega/apresentacao_trabalho_final.html#construtor) |
| Ensaiar a fala | [Roteiro da dupla](05_entrega/roteiro.html) · [Roteiro do painel](05_entrega/roteiro_painel.html) |
| Ler e reproduzir o código | [Mapa e comandos](03_codigo/README.md) |
| Conferir os números | [Painel em PDF](05_entrega/painel.pdf) · [Índice das evidências](04_resultados/README.md) |
| Enviar ao professor | [ZIP do trabalho final](05_entrega/trabalho_final_tmdb.zip) · [Relatório curto](01_estudo/relatorio_entrega.pdf) |

A [Aula 14, p. 11](../aulas/aula14/aula14.pdf#page=11), pede problema real, dados, modelo, perda, otimização, avaliação, código reproduzível e relatório curto. A apresentação segue a orientação da conversa de manter poucos elementos por slide e explicar as escolhas na fala. A equipe pode usar os slides HTML offline. As setas do teclado alternam os slides.

**A entrega usa filmes com pelo menos 10 votos na coleta do TMDB.** São 39.230 filmes, com 27.548 no treino, 5.844 na validação e 5.838 no teste aleatório. Preservamos a partição original de cada filme elegível e reajustamos as transformações só no treino filtrado. O recorte cronológico é uma verificação complementar.

**A MLP de 98 entradas teve MAE de 0,5845 ponto** nos 5.838 filmes do teste aleatório. Prever a mediana do treino dá 0,7283. A rede usa três ocultas de 32, ReLU, MSE e Muon + AdamW. A apresentação compara os cortes de 4, 6, 10, 20, 50 e 100 votos nos mesmos filmes de validação. [Teste da entrega](04_resultados/final_10_votos/teste.json).

Acrescentar nomes de direção e elenco baixou o MAE de validação de 0,5684 para 0,5670 e elevou o número de parâmetros de 5.313 para 9.601. O piloto com MovieLens mediu a diferença entre notas observadas em dois prazos. [Comparações de votos e créditos](01_estudo/guia_trabalho_final.html#creditos-aprendidos) · [Índice das evidências](04_resultados/README.md).

O ZIP traz código, métricas, pesos e tensores para reproduzir o treinamento e o teste principal. O construtor offline usa o checkpoint de 98 entradas. Slides e roteiros ficam na mesma pasta que o ZIP.

## Histórico

Na referência de 98 entradas, direção e elenco como indicadores reduziram o MAE em 0,0014 na validação. A ReLU marcou 0,5684, a Leaky ReLU, 0,5703, e a tanh, 0,5695. [Créditos](04_resultados/final_10_votos/selecao.json) · [Ativações](04_resultados/ativacoes/validacao.json).

Na rodada de redução de MAE, **34 treinos** compararam qualidade do alvo, dados, capacidade e função de perda no catálogo a partir de um voto. A versão ampla usava 114 entradas e registrou MAE de 0,9697 no teste. Direção e elenco reduziram seu MAE de validação em 0,0013 ponto.

Na primeira avaliação da faixa de 10+ votos, filtrar apenas o treino baixou o MAE de 0,6226 para 0,5856 nos mesmos 5.838 filmes. O preparo daquela comparação ainda havia usado o treino amplo. A entrega atual aplica o corte desde o preparo.

Seis treinos complementares testaram peso dobrado para os títulos com 10+ votos e suavização da nota de treino. Na validação geral, o peso dobrado mudou o MAE de 0,9645 para 0,9624, abaixo do ganho mínimo do plano. A suavização elevou o MAE a 1,0582. [Resultados por semente](04_resultados/poucos_votos/validacao.json).

O [preparo original](<../trabalho_final/desafios-InteligenciaComputacional/trabalho%20final/README.md>) está incorporado em `03_codigo/`, com a [versão original arquivada](_apoio/historico/vanessa-b88d7e1.zip).
