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

O trabalho continua o D3 com o preparo da Vanessa. **A entrega atual usa apenas filmes com pelo menos 10 votos na coleta do TMDB.** São 39.230 filmes, com 27.548 no treino, 5.844 na validação e 5.838 no teste aleatório. Preservamos a partição original de cada filme elegível e reajustamos as transformações só no treino filtrado. O recorte cronológico continua como verificação complementar.

O **MAE principal é 0,5845 ponto** no teste aleatório de 5.838 filmes com 10+ votos, frente a 0,7283 da mediana do treino. A rede escolhida tem 98 entradas, 5.313 parâmetros, três ocultas de 32, MSE e Muon + AdamW. Direção e elenco melhoraram apenas 0,0014 ponto na validação em média. [Resultado principal e checagem cronológica](04_resultados/final_10_votos/teste.json).

Na rede final, a ReLU teve MAE médio de validação **0,5684**, frente a **0,5703** da Leaky ReLU e **0,5695** da tanh. A inicialização Kaiming foi fixa nesta comparação. O construtor é a interação após o quinto slide e usa o checkpoint original de ReLU. [Resultados por semente](04_resultados/ativacoes/validacao.json).

O ZIP de envio traz o relatório curto, o painel e o necessário para reproduzir o protocolo aleatório, incluindo créditos e ativações. Slides, construtor e roteiros ficam na mesma pasta, ao lado do ZIP. Os arquivos das rodadas anteriores ficam no workspace.

## Histórico

Na rodada de redução de MAE, **34 treinos** compararam qualidade do alvo, dados, capacidade e função de perda no catálogo a partir de um voto. A versão ampla usava 114 entradas e registrou MAE de 0,9697 no teste. Direção e elenco reduziram seu MAE de validação em 0,0013 ponto.

Na primeira avaliação da faixa de 10+ votos, filtrar apenas o treino baixou o MAE de 0,6226 para 0,5856 nos mesmos 5.838 filmes. O preparo daquela comparação ainda havia usado o treino amplo. A entrega atual aplica o corte desde o preparo.

Seis treinos complementares testaram peso dobrado para os títulos com 10+ votos e suavização da nota de treino. Na validação geral, o peso dobrado mudou o MAE de 0,9645 para 0,9624, abaixo do ganho mínimo do plano. A suavização elevou o MAE a 1,0582. [Resultados por semente](04_resultados/poucos_votos/validacao.json).

Nos mesmos 2.413 filmes do teste cronológico histórico, o D3 marcou **0,5390** e a versão cronológica do trabalho final com créditos, **0,5981**. Nos nove treinos com as mesmas partições do D3, a melhor variante do trabalho final obteve **0,5210** na validação frente a **0,5245** do D3. O ganho de 0,0035 ficou abaixo do critério de troca. [Comparação nos mesmos filmes](04_resultados/comparacao_d3/teste_retrospectivo.json).

O [material novo de Vanessa](<../trabalho_final/desafios-InteligenciaComputacional/trabalho%20final/README.md>) foi incorporado em `03_codigo/`, com a [versão original arquivada](_apoio/historico/vanessa-b88d7e1.zip). Os [67 experimentos anteriores](<../trabalho_final/desafios-InteligenciaComputacional/trabalho%20final/experimentos.csv>) correspondem ao D3.
