/**
 * Fully local speech providers (see local/asr_server.py and local/qwen_tts_server.py):
 * the same surfaces as the Volcengine adapters, talking to services on this machine.
 */
import { EventEmitter } from 'node:events';
import { WebSocket } from 'ws';
import { withIdleTimeout } from './llm.ts';
import type { AsrUtterance } from './volcAsr.ts';
import type { TtsRequest } from './volcTts.ts';

export class LocalStreamingAsr extends EventEmitter {
  audioMs = 0;
  private readonly url: string;
  private ws?: WebSocket;
  private closed = false;
  private pending: Buffer[] = [];

  private readonly mayForward?: () => boolean;
  constructor(url: string, mayForward?: () => boolean) { super(); this.mayForward = mayForward; this.url = url; }

  get isClosed() { return this.closed; }

  start() {
    const ws = new WebSocket(this.url, { perMessageDeflate: false });
    this.ws = ws;
    const timer = setTimeout(() => this.fail(new Error('local_asr_connect_timeout')), 5000);
    ws.on('open', () => {
      clearTimeout(timer);
      for (const b of this.pending) {
        if (this.closed || this.mayForward?.() === false) break;
        ws.send(b);
      }
      this.pending = [];
    });
    ws.on('message', (raw, isBinary) => {
      if (isBinary) return;
      let m: any;
      try { m = JSON.parse(raw.toString()); } catch { return; }
      if (typeof m?.text !== 'string') return;
      this.emit('utterance', { key: String(m.key ?? '0'), text: m.text, definite: !!m.definite, startMs: Number(m.start_ms ?? 0), endMs: Number(m.end_ms ?? 0) } satisfies AsrUtterance);
    });
    ws.on('error', err => this.fail(err));
    ws.on('close', () => { clearTimeout(timer); if (!this.closed) { this.closed = true; this.emit('close'); } });
  }

  push(pcm: Buffer) {
    if (this.closed) return;
    if (this.mayForward?.() === false) return;
    this.audioMs += pcm.length / 32;
    if (this.ws?.readyState === WebSocket.OPEN) { if (this.ws.bufferedAmount < 512_000) this.ws.send(pcm); }
    else if (this.pending.length < 150) this.pending.push(pcm); // ~3 s before the socket opens
  }

  finish() { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send('EOS'); }

  close() {
    if (this.closed) return;
    this.closed = true;
    try { this.ws?.terminate(); } catch { /* ignore */ }
    this.emit('close');
  }

  private fail(err: Error) {
    if (this.closed) return;
    this.emit('error', err);
    this.close();
  }
}

export interface LocalTtsRequest extends TtsRequest {
  instruct?: string;
}

const VALID_LOCAL_SPEAKER = /^(?:\d+|clone:[A-Za-z0-9_-]{1,64})$/;

/** Raw PCM16 at req.sampleRate, streamed by the local TTS server. */
export async function* synthesizeLocal(opts: { url: string; defaultSpeaker: string; offline?: boolean }, req: LocalTtsRequest): AsyncGenerator<Buffer> {
  const speaker = VALID_LOCAL_SPEAKER.test(req.speaker) ? req.speaker : opts.defaultSpeaker;
  // speechRate is Volcengine's -50..100 scale; map it to a speed factor
  const speed = Math.max(.6, Math.min(1.6, 1 + (req.speechRate ?? 0) / 100));
  const payload: Record<string, unknown> = { text: req.text, sample_rate: req.sampleRate, speaker, speed };
  if (req.instruct) payload.instruct = req.instruct;
  const response = await fetch(opts.url.replace(/\/+$/, '') + '/tts', {
    method: 'POST', redirect: opts.offline ? 'error' : 'follow', signal: req.signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) throw new Error(`local_tts_http_${response.status}`);
  let carry: Buffer | null = null;
  for await (const chunk of withIdleTimeout(response.body, 15_000, req.signal)) {
    let pcm = Buffer.from(chunk);
    if (carry) { pcm = Buffer.concat([carry, pcm]); carry = null; }
    if (pcm.length % 2) { carry = pcm.subarray(pcm.length - 1); pcm = pcm.subarray(0, pcm.length - 1); }
    if (pcm.length) yield pcm;
  }
}

export async function enrollLocalVoiceClone(
  baseUrl: string,
  params: { profileId: string; pcm16: Buffer; sampleRate: number; refText: string; signal?: AbortSignal },
): Promise<{ ok: boolean; durationMs?: number }> {
  const res = await fetch(baseUrl.replace(/\/+$/, '') + '/clone/enroll', {
    method: 'POST', redirect: 'error',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      profile_id: params.profileId,
      pcm16_base64: params.pcm16.toString('base64'),
      sample_rate: params.sampleRate,
      ref_text: params.refText,
    }),
    signal: params.signal ? AbortSignal.any([params.signal, AbortSignal.timeout(12_000)]) : AbortSignal.timeout(12_000),
  });
  if (!res.ok) return { ok: false };
  const body = await res.json() as { ok?: boolean; duration_ms?: number };
  return { ok: !!body?.ok, durationMs: body?.duration_ms };
}

export async function clearLocalVoiceClone(baseUrl: string, profileId: string): Promise<void> {
  try {
    await fetch(baseUrl.replace(/\/+$/, '') + '/clone/clear', {
      method: 'POST', redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
      signal: AbortSignal.timeout(3_000),
    });
  } catch { /* ignore on teardown */ }
}
