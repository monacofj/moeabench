# Artigo MoeaBench para o JOSS

Este diretório contém a versão de trabalho do artigo sobre o **software MoeaBench** para o *Journal of Open Source Software* (JOSS). O artigo descreve o software existente; não deve incorporar como resultados próprios as contribuições futuras do projeto de doutorado.

## Arquivos

- `paper.md`: manuscrito em inglês, formato Markdown com metadados YAML exigido pelo JOSS.
- `paper.bib`: referências BibTeX utilizadas no artigo.
- `Makefile`: `make check` verifica os arquivos e a disponibilidade do Docker; `make` ou `make pdf` compila pelo `openjournals/inara`; `make clean` remove o PDF gerado.

Não são necessárias figuras para iniciar o artigo. Se forem acrescentadas, usar caminhos relativos a `paper.md`.

## Fluxo de submissão

Este repositório (`paper-moeabench`) é um local de **redação**, não o repositório de submissão. O JOSS exige que `paper.md`, `paper.bib` e eventuais figuras estejam versionados **junto com o código-fonte do software**. Antes de submeter, copiar o conteúdo deste diretório para `monacofj/moeabench` (por exemplo, `paper/`), preferencialmente em um branch criado a partir de `main`, e testar a compilação a partir da localização definitiva.

O JOSS recomenda 750–1750 palavras (texto do artigo), seções obrigatórias `Summary`, `Statement of need`, `State of the field`, `Software design`, `Research impact statement`, `AI usage disclosure`, além de referências, metadados e acknowledgements. O manuscrito criado aqui é uma **primeira versão**, não uma submissão pronta.

## Itens que requerem validação humana antes da submissão

1. **Autores e afiliações**: a proposta inicial segue os quatro nomes e instituições de `CITATION.cff`, expandindo nomes onde conhecidos. Confirmar a contribuição individual, ordem, nomes completos, ORCIDs, autor correspondente e acordo de todos os coautores. A autoria no JOSS não é restrita a quem programou, mas requer contribuição intelectual real.
2. **Histórico público**: o repositório do software foi criado em 2026-01-09. Confirmar se permaneceu público e teve desenvolvimento ativo por mais de seis meses, com histórico de issues, PRs e commits públicos.
3. **Impacto científico efetivo**: incluir estudos, preprints, artigos, usos experimentais verificáveis ou integrações reais. Exemplos internos e testes não devem ser apresentados como adoção externa.
4. **Estado da arte**: tornar a comparação com pymoo, jMetalPy e PlatEMO tecnicamente objetiva e sustentada por exemplos reprodutíveis; explicitar por que outro projeto não atenderia à mesma proposta analítica.
5. **Maturidade do software**: o README da versão 0.16.1 declara `alpha pre-release`; verificar estabilidade funcional para avaliação independente, instruções de instalação, testes e CI.
6. **Licença**: o software dispõe de `COPYING` (GPL-3.0-or-later). Verificar se o checklist do JOSS requer também um arquivo literalmente chamado `LICENSE`, sem introduzir duplicação desnecessária.
7. **IA**: detalhar modelos/versões, uso em código/documentação/manuscrito e procedimentos de revisão humana; a declaração atual é provisória. Pelas regras atuais, não usar IA para redigir interações com editores/revisores (exceto tradução).
8. **Financiamento e conflitos de interesse**: verificar e inserir declarações adequadas.
9. **Arquivo permanente**: ao final da revisão, criar release identificado, depositar cópia em Zenodo ou Figshare e informar DOI da versão arquivada, ajustando a referência bibliográfica.
10. **Validação final**: revisar a extensão (750–1750 palavras), compilar o PDF com o Inara, conferir referências e figuras, fazer teste de instalação/uso conforme a documentação e preencher o formulário de submissão.

## Fontes normativas

- [Instruções para submissão](https://joss.readthedocs.io/en/latest/submitting.html)
- [Formato do manuscrito](https://joss.readthedocs.io/en/latest/paper.html)
- [Exemplo oficial](https://joss.readthedocs.io/en/latest/example_paper.html)
- [Critérios de avaliação](https://joss.readthedocs.io/en/latest/review_criteria.html)
- [Checklist de revisão](https://joss.readthedocs.io/en/latest/review_checklist.html)

Verificado em 2026-11-11.
