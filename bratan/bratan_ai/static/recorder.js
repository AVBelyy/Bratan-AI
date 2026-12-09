class BratanRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.step = sampleRate / (options.processorOptions?.targetRate ?? sampleRate);
    this.position = 0;
    this.previous = null;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel?.length) return true;
    const data = new Int16Array(Math.ceil(channel.length / this.step) + 1);
    const view = new DataView(data.buffer);
    let length = 0;
    while (this.position <= channel.length - 1) {
      const index = Math.floor(this.position);
      const fraction = this.position - index;
      const first = index < 0 ? this.previous ?? channel[0] : channel[index];
      const next = channel[index + 1] ?? first;
      const sample = Math.max(-1, Math.min(1, first + (next - first) * fraction));
      view.setInt16(length * 2, sample * (sample < 0 ? 32768 : 32767), true);
      length++;
      this.position += this.step;
    }
    this.position -= channel.length;
    this.previous = channel[channel.length - 1];
    if (length) {
      const frame = data.buffer.slice(0, length * 2);
      this.port.postMessage(frame, [frame]);
    }
    return true;
  }
}

registerProcessor("bratan-recorder", BratanRecorder);
