# Desafio 3 — comece por aqui

Para estudar, abra **[guia_desafio3.html](guia_desafio3.html)**. Ele reúne o problema, a teoria, o código explicado, a ordem das tentativas, os tratamentos, os resultados e perguntas para a defesa.

Para apresentar, abra **[apresentacao_desafio3.html](apresentacao_desafio3.html)**. O visual segue os slides dos desafios 1 e 2, com fundo escuro, destaques azuis, código e gráfico. Há um slide e um roteiro de três minutos abaixo dele. Os botões permitem consultar resultados das alternativas durante o ensaio.

| Local | Conteúdo |
| --- | --- |
| `guia_desafio3.html` | Material completo de estudo, reunindo as duas rodadas |
| `apresentacao_desafio3.html` | Apresentação atual e roteiro da fala |
| [`entrega/`](entrega/) | [Slide único](entrega/slide.pdf), [painel de dez páginas](entrega/painel.pdf), [ZIP atual](entrega/entrega_desafio3.zip) e verificações |
| [`desafio3/`](desafio3/) | Código, dados preparados, configurações, métricas e logs reproduzíveis |
| [`materiais/`](materiais/) | Estilo compartilhado, interações locais e figura da apresentação |
| [`historico/`](historico/) | ZIPs das duas versões anteriores e comprovante do pacote anterior |
| [`desafio3-gbc073.pdf`](desafio3-gbc073.pdf) | Enunciado original |

Os registros técnicos mantêm os caminhos existentes para preservar a reprodução. Em `desafio3/`, os resultados da primeira rodada ficam na raiz; os tratamentos e a campanha final ficam em `melhoria_dados/`. Os quatro HTMLs antigos nessas pastas têm avisos apontando para os dois materiais consolidados desta raiz.

O resultado permanece o mesmo: MAE médio de validação **0,5620 → 0,5293**, em três sementes. No teste reservado de 2026, **0,7256 original e 0,7265 tratado**: o ganho não se confirmou. Foram 51 execuções iniciais e 75 novas; a reorganização dos materiais não acrescentou treinos.

## Código e reprodução

As instruções técnicas estão em [`desafio3/README.md`](desafio3/README.md). Os CSVs preparados e os checkpoints acompanham o pacote. Refazer a preparação ou a auditoria completa exige os 107 CSVs originais em `ic/tmdb/`.

Para regenerar somente os materiais atuais:

```powershell
cd desafio3
python organizar_materiais.py
python organizar_materiais.py --pdf
python organizar_materiais.py --pacote
```

O primeiro comando lê os resultados salvos e gera os HTMLs e a figura. `--pdf` também exporta o slide via Playwright e Edge local; neste workspace, o Playwright está em `ic/.tools/`. `--pacote` reúne os arquivos já revisados, sem reescrevê-los e sem duplicar os ZIPs históricos. Fora deste workspace, instale Playwright e ajuste o caminho do navegador se necessário. Os templates ficam em `desafio3/templates/`.

O ZIP mantém a estrutura `ic/desafio_3/` e inclui o enunciado, as três aulas citadas e as dicas de tratamento para os links locais funcionarem. Não inclui os CSVs brutos, ferramentas de revisão ou pacotes antigos. Depois de extrair, comece por `ic/desafio_3/README.md`.

O commit/envio ao repositório do grupo ainda está pendente. Prazo do enunciado: **14/10/2026, às 12h**.
