/** Which layers are parallel: the browser twin of hale_llm.nn.hybrid.LayerPlan. */
export class LayerPlan {
  /**
   * @param {number} layers Number of layers.
   * @param {number} edge Single layers kept at each end.
   * @param {'odd'|'even'|'all'} parity Which middle layers are parallel.
   */
  constructor(layers, edge, parity) {
    this.layers = layers;
    this.edge = edge;
    this.parity = parity;
  }

  /** Layers are numbered from 1. */
  isParallel(number) {
    if (number <= this.edge || number > this.layers - this.edge) return false;
    return this.parity === 'all' || (number % 2 === 1) === (this.parity === 'odd');
  }

  /** One letter per layer, e.g. "SSPSPSSS". */
  describe() {
    return Array.from({ length: this.layers }, (_, i) => (this.isParallel(i + 1) ? 'P' : 'S')).join('');
  }
}
