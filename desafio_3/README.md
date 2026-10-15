# Desafio 3 — comece por aqui

| Para quê | Abra |
| --- | --- |
| Estudar do começo, com exemplos e resultados atuais | [Guia em HTML](01_estudo/guia_desafio3.html) |
| Apresentar | [Apresentação HTML](02_apresentacao/apresentacao_desafio3.html) · [PDF](02_apresentacao/slide.pdf) |
| Ensaiar (uso da equipe) | [Roteiro separado](02_apresentacao/roteiro_desafio3.html) |
| Explicar os gráficos do painel | [Painel PDF](04_resultados/painel.pdf) · [Roteiro exclusivo do painel](02_apresentacao/roteiro_painel.html) |
| Ler ou reproduzir o código | [Mapa do código](03_codigo/README.md) |
| Conferir resultados | [Índice e painel](04_resultados/README.md) |
| Pegar a entrega local | [desafio3.zip](05_entrega/desafio3.zip) |

O [PDF do slide](02_apresentacao/slide.pdf) tem um link de navegador para `painel.pdf`. O gerador mantém uma cópia atual do painel na mesma pasta do slide para que o link local funcione. No ZIP, `slide.pdf` e `painel.pdf` também ficam juntos.

A apresentação segue problema e modelo → ajuste à média → baseline → otimizadores e taxas → agendas → confirmação. A baseline é a receita definida no plano: **Adam, taxa constante 0,001**, três sementes e 2.400 passos. Seu MAE médio foi **0,5319**. O Muon com aquecimento + cosseno teve a menor média dos três finalistas, **0,5245**. As reduções por semente foram **0,0058 / 0,0124 / 0,0039**, média **0,0074 ± 0,0045** ponto. Todas são positivas; a média supera o desvio dos ganhos, com evidência limitada a três repetições.

A rede usa 44 entradas, três camadas ocultas de 32 neurônios com ReLU e uma saída. O alvo é a nota menos a média do treino; para prever a nota, somamos essa média ao ajuste da rede. Treinamos com MSE e comparamos usando MAE nos mesmos 1.272 filmes de validação. Só entram filmes com duração positiva, sem substituição de ausentes. Treino: 35.470 filmes até 2020; validação: 2021–2022.

O painel tem seis páginas: taxas, MAE das quatro agendas, confirmação em três sementes, sinais da baseline e do Muon, uma tentativa descartada de AdamW, com quatro sinais alinhados e conclusão curta, e razão de atualização por camada. As normas completas continuam nos logs. O texto do diagnóstico foi retirado do slide; sua evidência e explicação estão no painel e no roteiro. O enunciado também pede diagnóstico no slide; esse item fica atendido apenas no material complementar nesta versão enxuta.

O Muon da semente 17 teve MAE **0,5122** em 2.028 filmes de 2023–2025 e **0,6806** em 385 filmes de janeiro–junho de 2026. São avaliações retrospectivas em períodos já consultados, sem novo teste independente. Os resultados antigos e logs originais permanecem preservados.

O ZIP atual segue os nomes do enunciado: `treino.py`, `experimentos.csv`, `logs/`, `painel.pdf` e `slide.pdf`, mais dados preparados, snapshots, checkpoints, dependências e instruções. O índice identifica **67 execuções**: seis controles de **43 entradas** e 61 execuções de **44 entradas**. Cada linha aponta para seus dados e seu código, permitindo reprodução sem trocar a dimensionalidade. Os controles adicionais permanecem identificados como experimentos, sem substituir a baseline do plano.

Para atualizar os documentos, sem refazer a busca:

```powershell
python _apoio/gerar_atual.py
python _apoio/empacotar.py
```

Para conferir: `python _apoio/verificar_apresentacao.py`, `python _apoio/verificar_painel.py` e `python _apoio/verificar_pacote.py`. As fontes editáveis ficam em `_apoio/recursos/`; a baseline e os ganhos atuais são calculados por `03_codigo/resumo_resultados.py`, com fonte nas execuções registradas. O resumo para leitura é [resumo_apresentacao.json](04_resultados/rodada_duracao_completa/resumo_apresentacao.json).

Os CSVs brutos estão em `../tmdb/`. Estudos extras e campanhas anteriores estão descritos no [índice de resultados](04_resultados/README.md). O envio ao repositório do grupo não foi confirmado; prazo do enunciado: 14/10/2026 às 12h. Arquivos locais atualizados não comprovam entrega no prazo.
