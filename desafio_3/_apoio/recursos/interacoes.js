'use strict';
// Conteúdo e números já estão no HTML; nenhum fetch ou biblioteca externa.
document.querySelectorAll('[data-choices]').forEach(group => {
  const buttons = [...group.querySelectorAll('[data-choice]')];
  const panels = [...group.querySelectorAll('[data-choice-panel]')];
  const select = key => {
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.choice === key)));
    panels.forEach(panel => { panel.hidden = panel.dataset.choicePanel !== key; });
  };
  buttons.forEach(button => button.addEventListener('click', () => select(button.dataset.choice)));
  select(group.dataset.choices);
});
const example = document.querySelector('[data-duration-example]');
if (example) {
  const minutes = example.querySelector('[name=minutes]');
  const missing = example.querySelector('[name=missing]');
  const output = example.querySelector('output');
  const format = n => n.toLocaleString('pt-BR', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
  function calculate() {
    const value = Number(minutes.value);
    const absent = missing.checked || minutes.value.trim() === '' || !Number.isFinite(value) || value <= 0;
    const filled = absent ? Number(example.dataset.median) : value;
    const z = (Math.log1p(filled) - Number(example.dataset.mean)) / Number(example.dataset.std);
    minutes.disabled = missing.checked;
    output.textContent = `Usado: ${filled} min → log1p: ${format(Math.log1p(filled))} → duração_z: ${format(z)} · ausente: ${absent ? 1 : 0}`;
  }
  minutes.addEventListener('input', calculate); missing.addEventListener('change', calculate); calculate();
}
const fullscreenButtons = [...document.querySelectorAll('[data-fullscreen]')];
fullscreenButtons.forEach(fullscreen => fullscreen.addEventListener('click', async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch (_) { fullscreen.textContent = 'Use F11 para tela cheia'; }
}));
function fitPresentation() {
  const sheet = document.querySelector('.sheet');
  if (!sheet || !document.body.classList.contains('presenting')) return;
  sheet.style.setProperty('--slide-scale', '1');
  const bounds = sheet.getBoundingClientRect();
  const scale = Math.min((innerWidth - 16) / bounds.width, (innerHeight - 16) / bounds.height);
  sheet.style.setProperty('--slide-scale', String(scale));
}
document.addEventListener('fullscreenchange', () => {
  document.body.classList.toggle('presenting', Boolean(document.fullscreenElement));
  fitPresentation();
});
window.addEventListener('resize', fitPresentation);
const tocLinks = [...document.querySelectorAll('.toc a[href^="#"]')];
if (tocLinks.length && 'IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting);
    if (!visible.length) return;
    tocLinks.forEach(link => {
      if (link.hash === '#' + visible[0].target.id) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
  }, { rootMargin: '-5% 0px -70% 0px' });
  document.querySelectorAll('.study-content>section[id]').forEach(section => observer.observe(section));
}
