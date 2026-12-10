/** PCM16 helpers and a debounced energy VAD (from vivic-team fullDuplex.ts). */
export function rms(pcm: Buffer) {
  const n = pcm.length >> 1;
  if (!n) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const s = pcm.readInt16LE(i * 2) / 32768;
    sum += s * s;
  }
  return Math.sqrt(sum / n);
}

export interface VadConfig { threshold: number; onsetMs: number; hangoverMs: number }

export function createVad({ threshold, onsetMs, hangoverMs }: VadConfig) {
  let speaking = false, voicedMs = 0, silentMs = 0;
  return {
    get speaking() { return speaking; },
    step(level: number, ms: number): 'none' | 'start' | 'end' {
      const above = level > threshold;
      if (!speaking) {
        voicedMs = above ? voicedMs + ms : 0;
        if (voicedMs >= onsetMs) { speaking = true; voicedMs = 0; silentMs = 0; return 'start'; }
        return 'none';
      }
      silentMs = above ? 0 : silentMs + ms;
      if (silentMs >= hangoverMs) { speaking = false; voicedMs = 0; silentMs = 0; return 'end'; }
      return 'none';
    },
  };
}
