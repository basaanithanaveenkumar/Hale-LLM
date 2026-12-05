/** Entry point: wires the page's elements to their classes. */
import { CitationCopier } from './citation_copier.js';
import { HeroStream } from './hero_stream.js';
import { LayerPlanView } from './layer_plan_view.js';

const byId = (id) => document.getElementById(id);

const stream = new HeroStream(byId('hero-canvas'));
const pause = byId('pause');
const showPause = () => {
  pause.textContent = stream.paused ? 'Play' : 'Pause';
  pause.setAttribute('aria-pressed', String(stream.paused));
};
pause.addEventListener('click', () => {
  stream.setPaused(!stream.paused);
  showPause();
});
showPause();

new LayerPlanView({
  list: byId('plan'), note: byId('plan-note'), layers: byId('layers'), edge: byId('edge'), parity: byId('parity'),
});
new CitationCopier(byId('copy'), byId('bibtex'), byId('copy-status'));
