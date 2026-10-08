# Inteligência Computacional (`ic`)

Esta pasta reúne materiais de estudo e entregas da disciplina GBC073, mais uma coleta de filmes do TMDB para trabalho com dados. Não há integração com os bots Pokémon.

| Área | Conteúdo | Entrada principal |
| --- | --- | --- |
| [`aulas/`](aulas/) | Aulas 01 a 14, cada uma com fonte `.tex` e PDF; aulas 01 a 05 também têm simuladores HTML | `aulas/aulaNN/aulaNN.tex` ou o PDF correspondente |
| [`arquivos/`](arquivos/) | Tema Beamer, estilo de handout, Makefile e orientações originais do curso | [`arquivos/README.md`](arquivos/README.md) |
| [`desafio_1/`](desafio_1/) | Mapa de características para um Perceptron, implementado em PyTorch | [`desafio1.py`](desafio_1/desafio1.py) e [`DOCUMENTACAO.md`](desafio_1/DOCUMENTACAO.md) |
| [`desafio_2/`](desafio_2/) | Ativação e inicialização de MLPs profundos, harness, submissão e experimentos | [`harness_desafio2.py`](desafio_2/harness_desafio2.py), [`submissão`](desafio_2/desafio2/desafio2_matheus_dantas_e_vanessa_dias.py) e [`jornada`](desafio_2/jornada_experimentos_e_resultados.md) |
| [`desafio_3/`](desafio_3/) | Regressão TMDB: tratamentos de dados, cinco receitas de otimizador, quatro agendas e três sementes | [`guia completo`](desafio_3/01_estudo/guia_desafio3.html), [`apresentação`](desafio_3/02_apresentacao/apresentacao_desafio3.html) e [`organização e entrega`](desafio_3/README.md) |
| [`tmdb/`](tmdb/) | Extração e enriquecimento anual de filmes via API do TMDB | [`extract_movies.py`](tmdb/extract_movies.py), [`enrich_movies_credits.py`](tmdb/enrich_movies_credits.py) |
| [`filmes_old/`](filmes_old/) | Conjunto anterior de CSVs por ano | Dados históricos locais |

## Executar os desafios

O Desafio 3 tem 51 execuções iniciais e 75 novas, documentadas em 07–08/10/2026. Duração tratada e novo ajuste reduziram o MAE médio da mesma validação de 0,5620 para 0,5293. O ganho não se confirmou no teste reservado de 2026: nos mesmos 395 filmes, MAE 0,7256 original e 0,7265 tratado. Os resultados iniciais e o teste de 2023–2025 foram preservados. O [histórico do projeto TMDB](historico_projeto_tmdb.html) resume a contribuição e os limites. O mapa em `desafio_3/README.md` separa estudo, apresentação, código, resultados e entrega nas pastas numeradas de 01 a 05. Ferramentas auxiliares e histórico ficam em `_apoio/`. O pacote atual contém somente o D3, sem aulas nem ZIPs antigos. O commit de entrega ao repositório do grupo permanece pendente.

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
