/**
 * Zero-LLM full-utterance fast control classifier & speculative transcript matcher.
 *
 * Design rules (informed by Rikinshah787/open-skydive, Freefall, and Valen-Team):
 *  - Full-utterance exact matching only (unlike turn.ts prefix STOP for playback barge-in),
 *    so task sentences like "取消下午三点的会" or "停止计时器" always go to the LLM.
 *  - Inner clause punctuation and task connectors always route to the LLM.
 *  - Hard safety redline: NEVER classifies approval/confirmation words ("确认/发吧/yes/send it")
 *    as an action approval — irreversible actions always require physical human confirmation.
 */
import { normalize } from './turn.ts';

export type FastControlMode = 'off' | 'standard' | 'all';

export type FastControlIntent =
  | 'volume_up'
  | 'volume_down'
  | 'speed_up'
  | 'speed_down'
  | 'speed_reset'
  | 'pause_output'
  | 'resume_output'
  | 'cancel_task'
  | 'farewell';

export interface FastControlState {
  speaking: boolean;
  /** True when the assistant was speaking within the last few seconds (prevents "暂停一下" from talking back). */
  recentlySpoke?: boolean;
  paused: boolean;
  runningDelegations: number;
  autoEndCall: boolean;
  personaNames?: readonly string[];
}

// Inner clause separators or task connectors disqualify a fast control match.
const INNER_CLAUSE_RE = /[，,；;、\n]|(?:然后|接着|再帮我|再给我|顺便|并且|而且|如果|但是|不过|还有|以及|\band\b|\bthen\b|\bwith\b|\bbut\b|\bif\b|\bfor\b)/iu;

const LEAD_FILLER_ZH = /^(?:嗯+|呃+|额+|啊+|哦+|好(?:的|嘞)?|行|请|麻烦|帮我|帮忙|给我|请你|麻烦你|你|能不能|能|可以|再|稍微|略微|把)\s*/u;
const TRAIL_FILLER_ZH = /\s*(?:吧|呀|啊|哦|嘛|呢|哈|啦|呗|儿|一下|一会|一会儿|一点儿|点儿|一点|一些|些|谢谢|好了|好吗|行吗)$/u;
const LEAD_FILLER_EN = /^(?:hey|ok|okay|please|um|uh|well|just|can you|could you)\s+/i;
const TRAIL_FILLER_EN = /\s+(?:please|thanks|thank you|now)$/i;

const VOLUME_UP = new Set([
  '大声', '大声点', '大声一点', '大声点儿', '大声一点儿', '大点声', '大一点声',
  '声音大', '声音大点', '声音大一点', '声音大点儿', '声音大一点儿', '声音调大', '声音调高', '声音再大点', '声音再大一点',
  '调大音量', '调高音量', '音量调大', '音量调高', '音量大点', '音量大一点', '音量再大点', '音量再大一点',
  '放大声音', '响一点', '说话大声', '说话大声点', '说话大声一点', '说大声点', '说大声一点', '讲大声点', '讲大声一点',
  'louder', 'volume up', 'turn it up', 'speak louder', 'turn up the volume',
]);

const VOLUME_DOWN = new Set([
  '小声', '小声点', '小声一点', '小声点儿', '小声一点儿', '小点声', '小一点声',
  '声音小', '声音小点', '声音小一点', '声音小点儿', '声音小一点儿', '声音调小', '声音调低', '声音再小点', '声音再小一点',
  '调小音量', '调低音量', '音量调小', '音量调低', '音量小点', '音量小一点', '音量再小点', '音量再小一点',
  '轻一点', '轻点', '轻点说', '说话小声', '说话小声点', '说话小声一点', '说小声点', '说小声一点', '讲小声点', '讲小声一点',
  'quieter', 'softer', 'volume down', 'turn it down', 'speak softer', 'turn down the volume',
]);

const SPEED_UP = new Set([
  '快点', '快一点', '快点儿', '快一点儿', '说快', '说快点', '说快一点', '说快点儿', '说快一点儿',
  '说话快', '说话快点', '说话快一点', '讲快点', '讲快一点', '讲快点儿', '讲快一点儿',
  '快点说', '快一点说', '快点讲', '快一点讲',
  '语速快', '语速快点', '语速快一点', '语速再快点', '语速再快一点', '调快语速', '语速调快', '加快语速', '语速加快',
  'faster', 'speak faster', 'speed up', 'talk faster',
]);

const SPEED_DOWN = new Set([
  '慢点', '慢一点', '慢点儿', '慢一点儿', '说慢', '说慢点', '说慢一点', '说慢点儿', '说慢一点儿',
  '说话慢', '说话慢点', '说话慢一点', '讲慢点', '讲慢一点', '讲慢点儿', '讲慢一点儿',
  '慢点说', '慢一点说', '慢点讲', '慢一点讲',
  '语速慢', '语速慢点', '语速慢一点', '语速再慢点', '语速再慢一点', '调慢语速', '语速调慢', '放慢语速', '语速放慢',
  'slower', 'speak slower', 'slow down', 'talk slower',
]);

const SPEED_RESET = new Set([
  '正常语速', '恢复语速', '恢复正常语速', '语速正常', '语速恢复', '语速恢复正常',
  'normal speed', 'reset speed', 'default speed',
]);

const PAUSE_OUTPUT = new Set([
  '暂停', '暂停下', '暂停一下', '暂停一会', '暂停一会儿', '先暂停', '先暂停下', '先暂停一下', '暂停播放',
  '别说了', '别念了', '先别说了', '先别念了', '闭嘴', '安静', '先停一下',
  'pause', 'pause playback', 'be quiet', 'shut up',
]);

const RESUME_OUTPUT = new Set([
  '继续', '继续说', '继续讲', '接着说', '接着讲', '往下说', '往下讲', '继续往下说', '继续往下讲', '恢复播放', '继续播放', '可以继续了',
  'resume', 'continue', 'go on', 'keep going', 'carry on',
]);

const CANCEL_TASK = new Set([
  '取消任务', '取消这个任务', '取消后台任务', '别查了', '不用查了', '不用办了', '取消刚才的任务', '停止任务',
  'cancel task', 'cancel the task', 'stop task', 'stop the task', 'abort task',
]);

const FAREWELL = new Set([
  '拜拜', '再见', '再见啦', '拜拜啦', '先聊到这', '聊到这', '挂了吧', '挂断吧', '结束通话', '先挂了',
  'bye', 'goodbye', 'bye bye', 'see you', 'hang up', 'end call',
]);

// Trailing particles that frequently appear or disappear between streaming ASR partial & final.
const TRAILING_PARTICLE_RE = /(?:[啊呀呢哦啦哈吧]+|(?:uh|um|please|ok|okay))$/iu;

function stripLeadingPersona(raw: string, personaNames: readonly string[] = []): string {
  const lower = raw.toLowerCase();
  for (const name of personaNames) {
    const clean = name.trim().toLowerCase();
    if (!clean) continue;
    if (lower.startsWith(clean) && raw.length > clean.length) {
      const rest = raw.slice(clean.length).replace(/^[\s,，:：]+/u, '');
      if (rest) return rest;
    }
  }
  return raw;
}

function stripOuter(raw: string, personaNames: readonly string[] = []): string {
  // Trim outer punctuation only; inner punctuation was already rejected before calling this.
  let s = raw.trim().replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, '').toLowerCase();
  if (!s) return '';
  // Collapse whitespace and deduplicate consecutive identical space-separated words ("pause pause" -> "pause").
  const words = s.split(/\s+/).filter(Boolean);
  const dedup: string[] = [];
  for (const w of words) if (dedup.at(-1) !== w) dedup.push(w);
  s = dedup.join(' ');

  // Strip optional leading persona callout ("小V 大声点" -> "大声点").
  for (const name of personaNames) {
    const clean = name.trim().toLowerCase();
    if (!clean) continue;
    if (s.startsWith(clean) && s.length > clean.length) {
      s = s.slice(clean.length).replace(/^[\s,，]+/, '');
    }
  }

  // Strip up to 2 outer polite fillers without emptying a known command.
  const isKnown = (v: string) =>
    VOLUME_UP.has(v) || VOLUME_DOWN.has(v) || SPEED_UP.has(v) || SPEED_DOWN.has(v) || SPEED_RESET.has(v)
    || PAUSE_OUTPUT.has(v) || RESUME_OUTPUT.has(v) || CANCEL_TASK.has(v) || FAREWELL.has(v);

  for (let i = 0; i < 4; i++) {
    if (isKnown(s)) break;
    const next = s
      .replace(LEAD_FILLER_ZH, '')
      .replace(LEAD_FILLER_EN, '')
      .trim();
    if (!next || next === s) break;
    s = next;
  }
  for (let i = 0; i < 3; i++) {
    if (isKnown(s)) break;
    const next = s
      .replace(TRAIL_FILLER_ZH, '')
      .replace(TRAIL_FILLER_EN, '')
      .trim();
    if (!next || next === s) break;
    s = next;
  }
  // Collapse exact CJK single-word repeat ("拜拜拜拜" -> "拜拜", "暂停暂停" -> "暂停").
  if (!isKnown(s) && s.length >= 4 && s.length % 2 === 0) {
    const half = s.slice(0, s.length / 2);
    if (half + half === s && isKnown(half)) s = half;
  }
  return s;
}

/**
 * Classifies a completed user utterance as a deterministic, zero-LLM control command.
 * Returns null for any task-like, multi-clause, ambiguous, or non-control utterance.
 */
export function classifyFastControl(
  text: string,
  state: FastControlState,
  mode: FastControlMode = 'standard',
): FastControlIntent | null {
  if (mode === 'off') return null;
  const trimmed = text.trim();
  if (!trimmed) return null;
  // Strip optional leading persona callout ("小V，大声点" -> "大声点") BEFORE inner-clause check,
  // while still rejecting multi-clause follow-ups ("小V，大声点，然后查天气").
  const withoutEdgePunct = stripLeadingPersona(
    trimmed.replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''),
    state.personaNames,
  );
  if (!withoutEdgePunct || INNER_CLAUSE_RE.test(withoutEdgePunct)) return null;

  const normLen = [...normalize(withoutEdgePunct)].length;
  const hasCjk = /[\p{Script=Han}]/u.test(withoutEdgePunct);
  if (normLen === 0 || normLen > (hasCjk ? 16 : 40)) return null;
  if (withoutEdgePunct.split(/\s+/).length > (hasCjk ? 5 : 7)) return null;

  const cleaned = stripOuter(withoutEdgePunct, state.personaNames);
  if (!cleaned) return null;

  if (VOLUME_UP.has(cleaned)) return 'volume_up';
  if (VOLUME_DOWN.has(cleaned)) return 'volume_down';
  if (SPEED_UP.has(cleaned)) return 'speed_up';
  if (SPEED_DOWN.has(cleaned)) return 'speed_down';
  if (SPEED_RESET.has(cleaned)) return 'speed_reset';

  if ((state.speaking || state.recentlySpoke) && PAUSE_OUTPUT.has(cleaned)) return 'pause_output';
  if (state.paused && RESUME_OUTPUT.has(cleaned)) return 'resume_output';
  if (state.runningDelegations === 1 && CANCEL_TASK.has(cleaned)) return 'cancel_task';
  if (mode === 'all' && state.autoEndCall && state.runningDelegations === 0 && FAREWELL.has(cleaned)) {
    return 'farewell';
  }
  return null;
}

const STREAM_HOLD_SETS = [PAUSE_OUTPUT, VOLUME_UP, VOLUME_DOWN, SPEED_UP, SPEED_DOWN, SPEED_RESET] as const;

/**
 * True while a streaming ASR partial is still a valid prefix of a pause/volume/speed fast control
 * (e.g. "暂停一", "大声一", "说快一", "声音大一"), so the session holds playback softly instead of
 * prematurely destroying the active run before the final utterance arrives.
 */
export function isFastControlPrefix(text: string, personaNames: readonly string[] = []): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  const withoutEdgePunct = stripLeadingPersona(
    trimmed.replace(/^[\s\p{P}\p{S}]+|[\s\p{P}\p{S}]+$/gu, ''),
    personaNames,
  );
  if (!withoutEdgePunct || INNER_CLAUSE_RE.test(withoutEdgePunct)) return false;
  let s = withoutEdgePunct.toLowerCase().replace(/\s+/g, ' ');
  for (let i = 0; i < 4; i++) {
    const next = s.replace(LEAD_FILLER_ZH, '').replace(LEAD_FILLER_EN, '').trim();
    if (!next || next === s) break;
    s = next;
  }
  if (!s || s.length > 16) return false;
  for (const set of STREAM_HOLD_SETS) {
    for (const phrase of set) {
      if (phrase.startsWith(s)) return true;
    }
  }
  return false;
}

/**
 * Checks whether an ASR final transcript is close enough to the speculative partial
 * to promote a gated speculative response without losing user intent.
 * Allows exact normalized equality or minor trailing modal particle additions/drops.
 */
export function isSpeculativeMatch(basisNorm: string, finalText: string): boolean {
  const finalNorm = normalize(finalText);
  if (!basisNorm || !finalNorm) return false;
  if (basisNorm === finalNorm) return true;
  const stripTail = (s: string) => s.replace(TRAILING_PARTICLE_RE, '');
  const a = stripTail(basisNorm);
  const b = stripTail(finalNorm);
  return a.length >= 2 && a === b;
}
