/**
 * Turn-taking heuristics, adapted from vivic-team's measured policy
 * (apps/web/src/ai/turnTaking.ts): interrupt lexicon from 20 real Chinese
 * barge-in phrasings, backchannel list, and a text-level self-echo guard.
 */
export type BargeDecision = 'interrupt' | 'ignore' | 'wait';

const STOP = /^(停|停下|停一下|停止|别说了|别念了|闭嘴|安静|打住|慢着|等一下|等等|等会|先等|先别|先停|暂停|不对|不是|错了|shut up|stop|quiet|enough|hold on|pause|wait)/i;
const BACKCHANNEL = /^(嗯+|嗯嗯|嗯哼|哦+|噢+|啊+|呃+|额+|哎+|唉+|咦+|嘿+|哈+|哈哈|呵+|呵呵|咳+|嘶+|哼+|哇+|喂+|诶+|欸+|好+|好的|行|对+|对对|是+|是的|没错|明白|了解|知道了|ok|okay|yes|yeah|uh|um|ah|oh|eh|uh huh|mm+|mhm|hmm+|ha+|haha|right|sure|got it)$/i;
const PURE_ASCII_NOISE = /^[a-z0-9]+$/i;

const PUNCT = /[\s\p{P}\p{S}]/gu;
export const normalize = (text: string) => text.toLowerCase().replace(PUNCT, '');

export function isBackchannel(text: string) {
  const t = normalize(text);
  return !!t && BACKCHANNEL.test(t);
}

export function isStopWord(text: string) {
  return STOP.test(normalize(text));
}

function bigrams(s: string) {
  const out = new Set<string>();
  for (let i = 0; i < s.length - 1; i++) out.add(s.slice(i, i + 2));
  return out;
}

/** True when the transcript is most likely the assistant's own voice leaking into the mic. */
export function looksLikeSelfEcho(transcript: string, spoken: string | null | undefined) {
  if (!spoken) return false;
  const heard = normalize(transcript);
  const said = normalize(spoken);
  if (heard.length < 2 || said.length < 2) return false;
  if (said.includes(heard)) return true; // incl. two-character fragments like 「北京」
  if (heard.length < 3) return false;
  const a = bigrams(heard), b = bigrams(said);
  let hit = 0;
  for (const g of a) if (b.has(g)) hit++;
  return a.size > 0 && hit / a.size >= 0.6;
}

/**
 * Decide what a partial/final user transcript means while the assistant is speaking.
 * `recent` is the text the assistant played in the last few seconds (echo reference).
 * - 'interrupt': real barge-in (stop words not present in recent playback, or ≥ minChars of other content)
 * - 'ignore'   : backchannel ("嗯"/"对") or self-echo; keep talking
 * - 'wait'     : too little evidence yet
 */
export function bargeIn(text: string, recent: string | null, final: boolean, minChars = 2): BargeDecision {
  const t = normalize(text);
  if (!t) return final ? 'ignore' : 'wait';
  const echoed = !!recent && normalize(recent).includes(t);
  if (isStopWord(text) && !echoed) return 'interrupt';
  if (looksLikeSelfEcho(text, recent)) return 'ignore';
  if (isBackchannel(text)) return final ? 'ignore' : 'wait';
  // Streaming multilingual ASR (e.g. Bailian) often hallucinates short 2-4 letter ASCII syllables
  // ("So", "You", "Two", "It") on tiny breath/room noise. Never interrupt on non-STOP short ASCII partials.
  if (!final && PURE_ASCII_NOISE.test(t) && t.length < 6 && !/\s/.test(text.trim())) return 'wait';
  if (t.length >= minChars) return 'interrupt';
  return final ? 'ignore' : 'wait';
}
