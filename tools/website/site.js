// SPDX-License-Identifier: BSD-2-Clause-Patent
const root = document.documentElement;
const titles = document.currentScript.dataset;
const button = document.getElementById('language');

function setLanguage(language) {
  root.lang = language;
  document.title = titles[language] === 'NativeMetal' ? 'NativeMetal' : `${titles[language]} | NativeMetal`;
  button.textContent = language === 'zh' ? 'English' : '中文';
}

let saved = null;
try { saved = localStorage.getItem('language'); } catch { /* A page opened from a file may have no storage. */ }
setLanguage(saved || (navigator.language.startsWith('zh') ? 'zh' : 'en'));
button.addEventListener('click', () => {
  setLanguage(root.lang === 'zh' ? 'en' : 'zh');
  try { localStorage.setItem('language', root.lang); } catch { /* The choice then lasts for this page. */ }
});

// An address with #heading may point into the text of the other language.
function showTarget() {
  const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  const text = target && target.closest('article[lang]');
  if (text) setLanguage(text.lang);
  if (target) target.scrollIntoView();
}
showTarget();
addEventListener('hashchange', showTarget);

const gaps = document.getElementById('gaps');
if (gaps) {
  const apply = () => document.body.classList.toggle('only-gaps', gaps.checked);
  gaps.addEventListener('change', apply);
  apply();
}

// The text of the square under the pointer.
const tip = document.getElementById('tip');
function showTip(event) {
  const square = event.target.closest('.grid .mark');
  tip.hidden = !square;
  if (!square) return;
  tip.textContent = square.dataset[root.lang];
  const box = square.getBoundingClientRect();
  const below = box.bottom + 8;
  tip.style.left = `${Math.max(12, Math.min(box.left, innerWidth - tip.offsetWidth - 12))}px`;
  tip.style.top = `${below + tip.offsetHeight > innerHeight ? box.top - tip.offsetHeight - 8 : below}px`;
}
addEventListener('pointerover', showTip);
addEventListener('pointerdown', showTip);
addEventListener('scroll', () => { tip.hidden = true; }, { passive: true });
