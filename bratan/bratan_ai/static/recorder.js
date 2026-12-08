class BratanRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    const data = new ArrayBuffer(channel.length * 2);
    const view = new DataView(data);
    for (let index = 0; index < channel.length; index++) {
      const sample = Math.max(-1, Math.min(1, channel[index]));
      view.setInt16(index * 2, sample * (sample < 0 ? 32768 : 32767), true);
    }
    this.port.postMessage(data, [data]);
    return true;
  }
}

registerProcessor("bratan-recorder", BratanRecorder);
