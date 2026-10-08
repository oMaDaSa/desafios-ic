# Guia de tratamento e avaliação — previsão de notas de filmes (TMDB)

## 1. Definir a pergunta antes de escolher atributos

O objetivo indicado pelo material de `tmdb/` é **prever a nota média que um filme receberá no TMDB usando informações conhecidas antes do lançamento**. É uma tarefa de regressão supervisionada: um filme é um exemplo, `vote_average` é o alvo e as demais colunas são candidatas a entradas. `imdb_id` é apenas um identificador externo: **a base não contém notas do IMDb**. Prever notas do IMDb exigiria obter esse outro alvo.

Fixar dois momentos: (1) quando a previsão será feita, por exemplo, na véspera da estreia; (2) quando e com quantos votos a nota será medida, por exemplo, após algumas semanas e com pelo menos 10 ou 50 votos. Esses limiares são hipóteses a comparar, não números universalmente corretos. `vote_average` é uma média de avaliações de usuários, não uma medida objetiva de qualidade artística. Com poucos votos, ela é instável. Filtrar por votos torna o alvo mais confiável, mas restringe a população a filmes que alcançaram o limiar.

Para cada atributo, perguntar: **eu saberia esse valor no momento da previsão?** Essa pergunta é mais importante que o formato numérico da coluna. A [documentação do scikit-learn sobre vazamento](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) define o risco de usar no treino informação indisponível quando a previsão real seria feita.

## 2. Retrato da base local

Inspeção dos 107 CSVs `tmdb_movies_1920.csv` a `tmdb_movies_2026.csv` em 30/09/2026. Os números descrevem esta cópia, não coletas futuras.

| Observação | Valor | Implicação |
| --- | ---: | --- |
| Linhas / `id` únicos | 107.000 / 102.331 | Deduplicar antes de separar treino e teste. |
| Linhas excedentes com `id` repetido | 4.669 | Um filme nos dois conjuntos inflaria a avaliação; 39 grupos repetidos têm notas divergentes. |
| `vote_count < 10` / `vote_count = 0` | 65.726 / 19.044 | Muitos alvos são incertos; zero voto não é nota zero. |
| `budget = 0` / `revenue = 0` | 93.332 / 93.207 | Não supor que todos esses zeros representam valores reais. |
| `runtime = 0` | 11.117 | Tratar como provável ausência e inspecionar extremos. |
| `director` / `cast` vazios | 1.450 / 7.820 | Prever também quando créditos faltam. |
| `production_companies` vazio | 20.061 | Tratar ausência de estúdio. |
| Estreias posteriores a 30/09/2026 | 77 | Excluir da avaliação de notas observadas até a data da inspeção. |

Cada arquivo tem 1.000 linhas e as mesmas 16 colunas. `extract_movies.py` busca até 50 páginas por ano, ordenadas por `popularity.desc`; portanto a amostra é um **recorte por popularidade da consulta**, não um censo nem uma amostra aleatória dos lançamentos. As duplicatas podem estar relacionadas à paginação de uma ordenação mutável, mas os CSVs não registram sua causa. Não generalizar o desempenho para todos os filmes sem considerar esse viés de seleção. `enrich_movies_credits.py` acrescenta os diretores encontrados e até cinco nomes do elenco.

Os CSVs não guardam **data da coleta** nem versões históricas dos campos. Uma linha de 1980 pode conter orçamento, popularidade e nota consultados muitos anos depois; ela não representa necessariamente o que se sabia em 1980. Uma divisão cronológica será uma **simulação retrospectiva**. Para validar uma previsão real anterior à estreia, guardar snapshots com data dos atributos disponíveis então e da nota medida depois.

## 3. O que entra no modelo?

| Campo | Decisão inicial para previsão antes da estreia | Tratamento / motivo |
| --- | --- | --- |
| `vote_average` | **Alvo, nunca entrada** | Média de usuários do TMDB; avaliar confiabilidade pela quantidade de votos. |
| `vote_count` | **Não usar como entrada** | Contagem atual é posterior à estreia; usar apenas para definir elegibilidade e analisar erros. |
| `revenue` | **Não usar** | Bilheteria é posterior à estreia e zero frequentemente indica dado ausente. |
| `popularity` | **Não usar nesta base** | Valor atual inclui atividade posterior, inclusive votos; só testar se houver snapshot anterior à estreia. |
| `id`, `imdb_id` | Identificar, juntar e deduplicar | Os números não representam propriedades do filme. |
| `title`, `original_title` | Guardar para auditoria; começar sem eles | Texto e nomes de franquias exigem experimento próprio e cuidado com sequências. |
| `release_date` | Ano e mês, se conhecidos | Data pode mudar; ano capta diferenças entre épocas e pode virar atalho frágil. |
| `genre_ids` | Sim | Lista multirrótulo: uma coluna binária para cada gênero. |
| `original_language` | Sim | Idiomas frequentes separados; raros e desconhecidos agrupados com regra aprendida no treino. |
| `runtime` | Condicional | Duração final pode não ser conhecida antes da estreia; `0` pede indicador de ausência. |
| `budget` | Condicional | Orçamento anunciado pode ajudar, mas o valor atual do CSV não prova disponibilidade prévia. Tratar `0` como ausente; testar com/sem. |
| `production_companies` | Sim, se anunciadas | Múltiplos estúdios, muitos nomes e faltantes. |
| `director`, `cast` | Sim, se créditos conhecidos | Potencial sinal, alta cardinalidade, estreantes e mudanças ao longo do tempo. |

O TMDB informa que sua medida de [popularidade](https://developer.themoviedb.org/docs/popularity-and-trending) inclui votos e atividade dos usuários. Isso fundamenta a exclusão da popularidade **atual** para previsão anterior à estreia.

Se a pergunta mudar para “qual será a nota na oitava semana a partir dos sinais da segunda semana?”, `vote_count`, popularidade e até receita **observados até o fim da segunda semana** podem ser candidatos. Esse é outro experimento: a nota da oitava semana é o alvo, e seriam necessários snapshots de ambos os momentos. Os CSVs atuais não permitem reconstruí-los.

## 4. Atores e diretores realmente ajudam?

**Podem ajudar, mas é preciso medir.** O nome de uma pessoa pode resumir experiência, estilo, público e tipo de produção. Também pode refletir orçamento, gênero, época e seleção de projetos. Uma associação estatística não demonstra que a pessoa *causou* uma boa nota; um profissional pode participar de filmes muito diferentes.

O exemplo de alguém que falece mostra uma mudança real no universo de filmes futuros, mas não justifica retirar todo o elenco. Se essa pessoa está creditada em um filme anunciado, essa participação é informação sobre **aquele filme**. Lançamentos póstumos, cenas de arquivo e obras concluídas antes da morte também existem. O modelo deve suportar pessoas que deixam de aparecer, novas carreiras e mudanças na relação entre créditos e notas. Não extrapolar que o desempenho histórico de alguém valerá indefinidamente nem usar “está vivo hoje” para explicar notas antigas.

Fazer uma **ablação** no mesmo teste temporal: A sem nomes; B com diretores; C com diretores e até cinco nomes do elenco. Pode-se testar estúdios separadamente. Só manter créditos se melhorarem o erro fora da amostra, inclusive para nomes inéditos.

### Codificação segura dos créditos

- Não atribuir inteiros arbitrários aos nomes (`diretor_1 = 1`, `diretor_2 = 2`): a ordem numérica não tem significado.
- Primeiro testar presença binária para nomes com frequência mínima **calculada no treino**. Agrupar os raros como desconhecidos e representar créditos faltantes. Um filme pode ter vários diretores e atores.
- Para um experimento mais rico, calcular **histórico anterior ao filme**: número de filmes já avaliados, média suavizada de notas anteriores e agregação dessas estatísticas entre os créditos. Exemplo: `(soma das notas anteriores + m × média global anterior) / (n + m)`. Estreantes recebem a média global anterior com `n = 0`; escolher `m` apenas na validação.
- Nunca incluir a nota do próprio filme nessa média. Ajustar *target encoding* com partições internas no treino e transformar validação/teste usando somente o treino permitido. A [documentação do `TargetEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html) descreve *cross-fitting* para evitar vazamento do próprio alvo. Para previsão temporal, excluir **também** filmes posteriores à data de cada previsão: *cross-fitting* aleatório sozinho não resolve isso.
- Os CSVs contêm **nomes, não IDs de pessoas**. Homônimos, grafias diferentes e nomes com vírgula dificultam a separação. Para uma versão mais confiável, reextrair IDs do TMDB e guardar créditos e datas de observação. Roteiristas e outras funções não estão nesta base; não se pode avaliar seu efeito sem novas colunas.

Mesmo médias calculadas com filmes de anos anteriores usam as **notas do snapshot atual**, possivelmente diferentes das notas disponíveis no corte histórico. A ablação com estes CSVs continua exploratória até existirem snapshots datados.

## 5. Pipeline de preparação

1. **Consolidar e auditar:** unir os CSVs; conferir datas, tipos, intervalos e duplicatas de `id`. Inspecionar registros repetidos divergentes e escolher uma versão canônica com regra registrada. Deduplicar **antes** da divisão de dados.
2. **Definir o alvo elegível:** excluir filmes ainda não estreados na data de coleta; separar casos com zero voto; testar limiares de 10 e 50 votos. Registrar quantos filmes saem e quais grupos perdem cobertura. O limiar não vira atributo do modelo.
3. **Dividir os dados antes de aprender transformações:** imputação, escolha dos idiomas e nomes frequentes, normalização e estatísticas do alvo são ajustadas somente no treino de cada rodada. Preferir um pipeline para aplicar exatamente as mesmas regras na validação e no teste.
4. **Tratar faltantes:** `budget = 0` e `runtime = 0` devem receber indicador de ausência; não os interpretar diretamente como zero real. Inspecionar durações e custos extremos antes de corrigir. Imputação pela mediana do treino e `log1p` para valores positivos são pontos de partida, não obrigação.
5. **Codificar listas:** expandir `genre_ids` em indicadores. Codificar `original_language` com categoria para raros/desconhecidos. `production_companies`, `director` e `cast` são multivalorados e exigem vocabulário ou estatísticas aprendidos no treino. Guardar `id` e título para revisar erros, fora das entradas.
6. **Registrar o experimento:** versão dos dados, data de coleta se conhecida, regras de limpeza, IDs removidos, cortes temporais, limiar de votos, modelo, semente e métricas.

Transformações de escala costumam importar mais para regressões e redes neurais do que para árvores. `log1p` não corrige vazamento nem transforma um valor ausente em dado conhecido.

## 6. Avaliação e plano de experimentos

Separar por **data de estreia**, por exemplo: desenvolvimento até 2022, validação em 2023, teste final em 2024–2025. Ajustar hiperparâmetros apenas durante o desenvolvimento e abrir o teste uma vez. Repetir janelas temporais anteriores para verificar estabilidade. Agrupar por anos completos é mais apropriado aqui que aplicar `TimeSeriesSplit` diretamente às linhas: há muitos filmes por ano, e a amostragem por popularidade não é regular. O princípio de [validação temporal do scikit-learn](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-of-time-series-data) é evitar treinar previsões passadas com dados futuros.

Comparar com a **mediana do treino**, depois com um baseline simples por gênero/idioma e só então com regressão regularizada, Random Forest, boosting ou, se fizer sentido para o curso, rede neural em PyTorch. Usar **MAE** (erro absoluto médio, em pontos de 0 a 10) como métrica principal; complementar com RMSE, tamanho do teste e erros por faixa de votos, época, idioma e presença de créditos. Pesos por `vote_count` mudam a pergunta para dar mais importância a filmes muito votados; se usados, reportar também MAE sem pesos. Mostrar **cobertura**: quantos filmes permanecem depois do filtro de votos?

| Etapa | Entradas | Pergunta |
| --- | --- | --- |
| 0. Baseline | Mediana do treino | Qual erro precisa ser superado? |
| 1. Metadados | Ano/mês, gênero, idioma | Quanto se aprende sem créditos nem números incertos? |
| 2. Produção | Etapa 1 + orçamento/duração válidos + estúdios | Esses campos ajudam quando disponíveis? |
| 3. Pessoas | Etapa 2 + diretor; depois + elenco | Os créditos melhoram a generalização temporal? |
| 4. Sensibilidade | Repetir com ≥10 e ≥50 votos; analisar estreantes e anos | O ganho resiste à incerteza do alvo e à mudança de elenco? |

Escolher pela melhora consistente do MAE **e** pela cobertura no cenário de uso definido. Um bom erro apenas nos filmes mais populares não demonstra desempenho nos pouco conhecidos. O principal dado adicional a coletar são **snapshots com data**, para observar quais atributos existiam antes da estreia e qual nota foi medida depois.

### Fontes e alcance

O inventário usa os CSVs locais e os scripts `extract_movies.py` e `enrich_movies_credits.py`. A interpretação da consulta e da popularidade usa a documentação oficial do [TMDB Discover](https://developer.themoviedb.org/reference/discover-movie) e de [popularidade do TMDB](https://developer.themoviedb.org/docs/popularity-and-trending); as recomendações de avaliação e codificação usam a documentação oficial do scikit-learn ligada acima. **Não foram treinados modelos nem verificada, filme a filme, a exatidão dos registros na API.**
