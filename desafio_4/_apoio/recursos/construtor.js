const movieModel = JSON.parse(document.querySelector('#model-data').textContent);
const movieForm = document.querySelector('#filme');
const picker = document.querySelector('#categorias');
const pickerSearch = document.querySelector('#picker-search');
const pickerStatus = document.querySelector('#picker-status');
const note = document.querySelector('#nota');
const noteStatus = document.querySelector('#estado-demo');
const scoreFormat = new Intl.NumberFormat('pt-BR', {minimumFractionDigits: 2, maximumFractionDigits: 2});
const OTHER = '__outro';
const categoryNames = {generos: 'gêneros', produtoras: 'produtoras'};
let activeCategory = 'generos';

function movieFeatures(movie) {
  const settings = movieModel.numeric;
  const month = (movie.mes - 1) * 2 * Math.PI / 12;
  const values = {
    ano_lancamento_z: (movie.ano - settings.ano.media) / settings.ano.desvio_padrao,
    mes_seno: Math.sin(month),
    mes_cosseno: Math.cos(month),
  };
  for (const key of ['duracao', 'orcamento']) {
    const value = movie[key];
    const absent = !Number.isFinite(value) || value <= 0;
    const log = absent ? settings[key].mediana : Math.log1p(value);
    values[`${key}_ausente`] = Number(absent);
    values[`${key}_log_z`] = (log - settings[key].media) / settings[key].desvio_padrao;
  }
  const genres = new Set(movie.generos.map(String));
  const knownGenres = new Set(movieModel.genres.map(([id]) => id));
  for (const id of knownGenres) values[`genero_${id}`] = Number(genres.has(id));
  values.genero_ausente = Number(genres.size === 0);
  values.genero_desconhecido = Number([...genres].some(id => !knownGenres.has(id)));
  for (const [prefix, selected] of [
    ['idioma', movie.idioma ? [movie.idioma] : []],
    ['produtora', movie.produtoras],
  ]) {
    const columns = movieModel.categories[prefix];
    for (const [column, name] of Object.entries(columns)) values[column] = Number(selected.includes(name));
    const known = Object.values(columns);
    values[`${prefix}_outro`] = Number(selected.some(name => !known.includes(name)));
    values[`${prefix}_ausente`] = Number(selected.length === 0);
  }
  return Float32Array.from(movieModel.features, name => values[name]);
}

function predictMovie(movie) {
  let x = movieFeatures(movie);
  movieModel.layers.forEach(({weights, bias}, index) => {
    const output = new Float32Array(bias.length);
    for (let row = 0; row < weights.length; row += 1) {
      let value = bias[row];
      for (let col = 0; col < x.length; col += 1) value += weights[row][col] * x[col];
      output[row] = index < movieModel.layers.length - 1 ? Math.max(0, value) : value;
    }
    x = output;
  });
  return Math.fround(x[0] + Math.fround(movieModel.center));
}

function addOptions(container, name, options) {
  for (const [value, description] of options) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.name = name;
    input.value = value;
    input.setAttribute('form', 'filme');
    label.append(input, description);
    container.append(label);
  }
}

function categoryInputs(key) {
  return [...document.getElementById(key).querySelectorAll('input[type="checkbox"]')];
}

function setChecks(key, values) {
  for (const input of categoryInputs(key)) {
    input.checked = values.includes(input.value);
  }
}

function refreshForm() {
  for (const name of Object.keys(categoryNames)) {
    const selected = categoryInputs(name).filter(input => input.checked);
    const labels = selected.slice(0, 2).map(input => input.labels[0].textContent.trim());
    const remaining = selected.length - labels.length;
    document.querySelector(`#${name}-count`).textContent = labels.length
      ? labels.join(', ') + (remaining ? ` +${remaining}` : '')
      : 'Nenhum selecionado';
  }
  note.value = '—';
  noteStatus.textContent = 'Clique em Prever nota.';
}

function normalizeSearch(text) {
  return text.trim().toLocaleLowerCase('pt-BR').normalize('NFD').replace(/\p{M}/gu, '');
}

function refreshPicker() {
  const term = normalizeSearch(pickerSearch.value);
  const inputs = categoryInputs(activeCategory);
  let visible = 0;
  let selected = 0;
  for (const input of inputs) {
    const label = input.labels[0];
    label.hidden = !normalizeSearch(label.textContent).includes(term);
    if (!label.hidden) visible += 1;
    if (input.checked) selected += 1;
  }
  pickerStatus.textContent = visible ? `Opções selecionadas: ${selected}` : 'Nenhuma opção encontrada.';
}

function choice(options) {
  return options[Math.floor(Math.random() * options.length)];
}

const fields = movieForm.elements;
const languageNames = new Intl.DisplayNames(['pt-BR'], {type: 'language'});
const monthNames = new Intl.DateTimeFormat('pt-BR', {month: 'long', timeZone: 'UTC'});
const languages = Object.values(movieModel.categories.idioma);
const studios = Object.values(movieModel.categories.produtora);
for (let n = 1; n <= 12; n += 1) {
  fields.mes.add(new Option(monthNames.format(Date.UTC(2020, n - 1, 1)), n));
}
fields.mes.value = '10';
fields.idioma.add(new Option('Não informado', ''));
for (const code of languages) {
  const locale = code === 'cn' ? 'yue' : code;
  fields.idioma.add(new Option(`${languageNames.of(locale)} (${code})`, code));
}
fields.idioma.add(new Option('Outro idioma', OTHER));
fields.idioma.value = 'en';
addOptions(document.querySelector('#generos'), 'generos', [...movieModel.genres, [OTHER, 'Outro gênero']]);
addOptions(document.querySelector('#produtoras'), 'produtoras', [
  ...studios.map(name => [name, name.replace(/(^|\s)\p{L}/gu, letter => letter.toUpperCase())]),
  [OTHER, 'Outra produtora'],
]);
setChecks('generos', ['18']);
refreshForm();

movieForm.addEventListener('input', refreshForm);
for (const trigger of movieForm.querySelectorAll('[data-category]')) {
  trigger.addEventListener('click', () => {
    activeCategory = trigger.dataset.category;
    document.querySelector('#picker-title').textContent = `Selecionar ${categoryNames[activeCategory]}`;
    for (const name of Object.keys(categoryNames)) {
      document.getElementById(name).hidden = name !== activeCategory;
    }
    pickerSearch.value = '';
    refreshPicker();
    picker.showModal();
    pickerSearch.focus();
  });
}
pickerSearch.addEventListener('input', refreshPicker);
picker.addEventListener('change', event => {
  if (event.target.type === 'checkbox') {
    refreshPicker();
    refreshForm();
  }
});
document.querySelector('#limpar-categoria').addEventListener('click', () => {
  setChecks(activeCategory, []);
  refreshPicker();
  refreshForm();
});
document.querySelector('#fechar-categoria').addEventListener('click', () => picker.close());
document.querySelector('#sortear').addEventListener('click', () => {
  const minYear = Number(fields.ano.min);
  fields.ano.value = minYear + Math.floor(Math.random() * (Number(fields.ano.max) - minYear + 1));
  fields.mes.value = 1 + Math.floor(Math.random() * 12);
  fields.idioma.value = choice(languages);
  fields.duracao.value = 75 + Math.floor(Math.random() * 71);
  fields.orcamento.value = choice(['', '1000000', '8000000', '25000000', '60000000']);
  const genreIds = movieModel.genres.map(([id]) => id);
  const first = choice(genreIds);
  setChecks('generos', Math.random() < 0.5 ? [first] : [first, choice(genreIds.filter(id => id !== first))]);
  setChecks('produtoras', Math.random() < 0.25 ? [] : [choice(studios)]);
  refreshForm();
});

movieForm.addEventListener('submit', event => {
  event.preventDefault();
  const data = new FormData(movieForm);
  const number = field => Number(data.get(field));
  const value = predictMovie({
    ano: number('ano'), mes: number('mes'), idioma: data.get('idioma'),
    duracao: number('duracao'), orcamento: number('orcamento'),
    generos: data.getAll('generos'), produtoras: data.getAll('produtoras'),
  });
  note.value = scoreFormat.format(value);
  noteStatus.textContent = value >= 0 && value <= 10
    ? 'Previsão da MLP para os metadados escolhidos.'
    : 'A saída linear extrapolou a escala de 0 a 10.';
  if (note.getBoundingClientRect().bottom > window.innerHeight) {
    note.scrollIntoView({block: 'nearest'});
  }
});
