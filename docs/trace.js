// Without JavaScript all four stages remain readable in document order.
const trace = document.querySelector('[data-tc-root]');
if (trace) {
  const tabs = Array.from(trace.querySelectorAll('[data-tc-tab]'));
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
  const all = trace.querySelector('.tc-all');
  const linkedStage = () => panels.findIndex(panel => '#' + panel.id === location.hash);
  let current = 0;

  function select(index, showAll = false) {
    current = index;
    if (linkedStage() >= 0 && linkedStage() !== index && !showAll) {
      history.replaceState(history.state, '', '#' + panels[index].id);
    }
    all?.setAttribute('aria-pressed', String(showAll));
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = !showAll && i !== index;
      panels[i].setAttribute('role', showAll ? 'region' : 'tabpanel');
      panels[i].setAttribute('aria-labelledby', tab.id);
    });
  }

  tabs.forEach((tab, i) => {
    // The long transcripts already have a keyboard focus target in each column.
    if (!panels[i].querySelector('.tc-scroll')) panels[i].tabIndex = 0;
    tab.addEventListener('click', () => select(i));
    tab.addEventListener('keydown', event => {
      const next = {
        ArrowLeft: (i + tabs.length - 1) % tabs.length,
        ArrowRight: (i + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      select(next);
      tabs[next].focus();
    });
  });
  all?.addEventListener('click', () => select(current, all.getAttribute('aria-pressed') !== 'true'));
  trace.querySelector('.tc-nav').hidden = false;

  // Article links take readers directly to the corresponding source material.
  function openFragment() {
    const index = linkedStage();
    if (index < 0) return;
    select(index);
    trace.scrollIntoView({block: 'start', behavior: 'instant'});
  }
  if (linkedStage() < 0) select(0);
  else openFragment();
  window.addEventListener('hashchange', openFragment);
}
