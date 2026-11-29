# Inteligência Computacional (`ic`)

Esta pasta reúne materiais de estudo e entregas da disciplina GBC073, mais uma coleta de filmes do TMDB para trabalho com dados. Não há integração com os bots Pokémon.

| Área | Conteúdo | Entrada principal |
| --- | --- | --- |
| [`aulas/`](aulas/) | Aulas 01 a 14, cada uma com fonte `.tex` e PDF; aulas 01 a 05 também têm simuladores HTML | `aulas/aulaNN/aulaNN.tex` ou o PDF correspondente |
| [`arquivos/`](arquivos/) | Tema Beamer, estilo de handout, Makefile e orientações originais do curso | [`arquivos/README.md`](arquivos/README.md) |
| [`desafio_1/`](desafio_1/) | Mapa de características para um Perceptron, implementado em PyTorch | [`desafio1.py`](desafio_1/desafio1.py) e [`DOCUMENTACAO.md`](desafio_1/DOCUMENTACAO.md) |
| [`desafio_2/`](desafio_2/) | Ativação e inicialização de MLPs profundos, harness, submissão e experimentos | [`harness_desafio2.py`](desafio_2/harness_desafio2.py), [`submissão`](desafio_2/desafio2/desafio2_matheus_dantas_e_vanessa_dias.py) e [`jornada`](desafio_2/jornada_experimentos_e_resultados.md) |
| [`desafio_3/`](desafio_3/) | Regressão TMDB: tratamentos de dados, cinco receitas de otimizador, quatro agendas e três sementes | [`guia completo`](desafio_3/01_estudo/guia_desafio3.html), [`apresentação`](desafio_3/02_apresentacao/apresentacao_desafio3.html) e [`organização e entrega`](desafio_3/README.md) |
| [`desafio_4/`](desafio_4/) | Trabalho final TMDB: arquitetura, cortes de votos e nomes de direção e elenco | [Materiais, código e entrega](desafio_4/README.md) |
| [`tmdb/`](tmdb/) | Extração e enriquecimento anual de filmes via API do TMDB | [`extract_movies.py`](tmdb/extract_movies.py), [`enrich_movies_credits.py`](tmdb/enrich_movies_credits.py) |
| [`filmes_old/`](filmes_old/) | Conjunto anterior de CSVs por ano | Dados históricos locais |

## Executar os desafios

O trabalho final usa uma MLP de 98 entradas e três ocultas de 32. O MAE foi 0,5845 em 5.838 filmes com 10+ votos. O [guia](desafio_4/01_estudo/guia_trabalho_final.html#creditos-aprendidos) compara os cortes de votos e o custo de acrescentar nomes de direção e elenco. O [ZIP](desafio_4/05_entrega/trabalho_final_tmdb.zip) inclui os tensores necessários para reproduzir o resultado.

O Desafio 3 usa apenas filmes com duração positiva, sem substituir valores ausentes: 35.470 no treino e 1.272 na validação. São 44 entradas, com uma para duração. A baseline do protocolo é Adam com taxa constante 0,001, com MAE médio 0,5319; entre os três finalistas, Muon com aquecimento + cosseno teve a menor média, 0,5245, em três sementes. A rodada atual tem 67 execuções registradas, incluindo controles adicionais preservados; as campanhas anteriores permanecem preservadas. O checkpoint Muon da semente 17 teve MAE retrospectivo 0,5122 nos 2.028 filmes elegíveis de 2023–2025 e 0,6806 nos 385 de 2026. Ambos os períodos já tinham sido consultados; essas avaliações não são testes independentes. O [histórico do projeto TMDB](historico_projeto_tmdb.html) e o [mapa do D3](desafio_3/README.md) explicam as campanhas, a instrumentação e os arquivos. O commit de entrega ao repositório do grupo permanece pendente.

Em 12/10/2026, o guia, a fala, o painel, o slide e o pacote foram atualizados para a regra de excluir duração ausente. O guia começa pelo problema e mostra o filtro no código, o vetor de 44 entradas e as comparações no mesmo conjunto. Campanhas com substituição pela mediana seguem identificadas como históricas.

Em 15/10/2026, o [painel do D3](desafio_3/04_resultados/painel.pdf) foi simplificado: comparação dos MAEs das agendas sem curvas repetidas de taxa, sinais separados por receita e quatro gráficos de razão de atualização por camada. O [roteiro do painel](desafio_3/02_apresentacao/roteiro_painel.html) acompanha as seis páginas. O [slide](desafio_3/02_apresentacao/apresentacao_desafio3.html) e seu roteiro explicam o ajuste da rede à média do treino e a sequência referência → otimizadores com taxas ajustadas → agendas → confirmação. Só o código da loss aparece no slide. A revisão usa resultados existentes, sem novos treinos.

É necessário Python com PyTorch. O Desafio 2 também usa `torchvision` para carregar MNIST, FashionMNIST e CIFAR-10; os dados aparecem em mais de uma subpasta `dados/`.

```powershell
cd desafio_1
python desafio1.py

cd ../desafio_2
python harness_desafio2.py desafio2/desafio2_matheus_dantas_e_vanessa_dias.py --rapido
```

O modo `--rapido` reduz amostra, épocas e sementes; o resultado não é a avaliação completa. A pasta contém [`calibracao_d2.json`](desafio_2/calibracao_d2.json) com valores de referência já calculados. Os relatos de resultados estão nos arquivos Markdown dos respectivos desafios; não foram reexecutados nesta documentação.

## Dados de filmes

Em `tmdb/` há 107 CSVs anuais de 1920 a 2026; `filmes_old/` contém 127 CSVs de 1900 a 2026. Os scripts exigem `requests`, `pandas`, `python-dotenv` e a variável `API_TOKEN` em `.env` ou no ambiente. Execute a partir de `tmdb/`, pois os caminhos de saída são relativos ao diretório atual:

```powershell
cd tmdb
python extract_movies.py
python enrich_movies_credits.py
```

`extract_movies.py` pula anos cujo CSV já existe. `enrich_movies_credits.py` sobrescreve os CSVs sem colunas `director` e `cast`; faça uma cópia dos dados antes de reprocessar. A proveniência e a exatidão de cada linha dos CSVs não foram verificadas.

## Materiais das aulas

Os PDFs e fontes estão em `aulas/`, enquanto os arquivos `.sty` e o `Makefile` estão em `arquivos/`. O README e o Makefile de `arquivos/` presumem que `aula01/` a `aula14/` sejam subpastas da própria pasta `arquivos/`; nesta cópia elas estão em `../aulas/`. Por isso os links relativos e comandos de compilação daquele README não funcionam literalmente nesta organização. Use os PDFs já gerados ou reúna fontes e tema na estrutura esperada antes de compilar. A regra de conteúdo registrada em [`arquivos/CLAUDE.md`](arquivos/CLAUDE.md) é usar PyTorch, sem Keras/TensorFlow.
