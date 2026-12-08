(() => {
  const key = 'transformer-theme';
  const system = matchMedia('(prefers-color-scheme: dark)');
  let choice;
  try { choice = localStorage.getItem(key); } catch {}
  function apply() {
    const dark = choice === 'dark' || (choice !== 'light' && system.matches);
    document.documentElement.classList.toggle('dark', dark);
    document.querySelector('meta[name="theme-color"]').content = dark ? '#1a1522' : '#f7f6fb';
    const action = document.getElementById('themeAction');
    if (action) action.textContent = dark ? 'Light mode' : 'Dark mode';
    document.getElementById('themeSwitch')?.setAttribute('aria-pressed', String(dark));
  }
  apply();
  system.addEventListener('change', apply);
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    document.getElementById('themeSwitch').addEventListener('click', () => {
      choice = document.documentElement.classList.contains('dark') ? 'light' : 'dark';
      try { localStorage.setItem(key, choice); } catch {}
      apply();
    });
  });
})();
