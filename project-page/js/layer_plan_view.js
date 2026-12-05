import { LayerPlan } from './layer_plan.js';

/** Draws the layer plan chosen with the controls. */
export class LayerPlanView {
  constructor({ list, note, layers, edge, parity }) {
    this.list = list;
    this.note = note;
    this.inputs = { layers, edge, parity };
    Object.values(this.inputs).forEach((input) => input.addEventListener('input', () => this.render()));
    this.render();
  }

  render() {
    const { layers, edge, parity } = this.inputs;
    const plan = new LayerPlan(Number(layers.value), Number(edge.value), parity.value);
    document.getElementById('layers-value').textContent = layers.value;
    document.getElementById('edge-value').textContent = edge.value;
    this.list.replaceChildren(...[...plan.describe()].map((kind, i) => this.cell(i + 1, kind === 'P')));
    this.note.textContent = plan.describe().includes('P')
      ? `plan ${plan.describe()}`
      : 'No parallel layer with these settings: the model refuses to build.';
  }

  cell(number, parallel) {
    const item = document.createElement('li');
    item.classList.toggle('parallel', parallel);
    const index = document.createElement('b');
    index.textContent = number;
    item.append(index, parallel ? 'MoE ∥ loop' : 'single');
    return item;
  }
}
