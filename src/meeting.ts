// Keep prompts bounded even for one long utterance, quotes, or non-BMP text.
import type { ChatMessage } from './providers/llm.ts';
import { readCard } from './tools/card.ts';

const extract = '从本批会议记录提取关键决议和每条待办，保留原文中的负责人、任务、期限、更正及对纪要的要求。一项一行，省略闲谈；没有事项只写“无”。';
const merge = '合并本批会议要点，去重压缩，保留每项决议、负责人、待办、期限及先后更正。一项一行。';
const messages = (instruction: string, content: string): ChatMessage[] =>
  [{ role: 'system', content: instruction }, { role: 'user', content }];

function chunks(text: string, instruction: string, budget: number) {
  const capacity = budget - JSON.stringify(messages(instruction, '')).length;
  if (capacity < 6) throw new Error('会议指令超出输入字符预算');
  const result: string[] = [];
  let start = 0, end = 0, size = 0, boundary = 0;
  while (end < text.length) {
    const ch = String.fromCodePoint(text.codePointAt(end)!);
    const cost = JSON.stringify(ch).length - 2;
    if (size + cost > capacity) {
      const cut = boundary > start ? boundary : end;
      result.push(text.slice(start, cut));
      start = end = cut;
      size = 0;
      continue;
    }
    end += ch.length;
    size += cost;
    if (ch === '\n' || '。！？'.includes(ch)) boundary = end;
  }
  if (start < end) result.push(text.slice(start));
  return result;
}

export async function meetingSummaryMessages(transcript: string, instruction: string, budget: number,
    summarize: (batch: ChatMessage[]) => Promise<string>, cache?: Map<string, string>, request = ''): Promise<ChatMessage[]> {
  const final = (notes: string) => messages(instruction, request ? notes + '\n本轮请求：' + request : notes);
  let notes = transcript, prompt = extract;
  while (JSON.stringify(final(notes)).length > budget) {
    const reduced: string[] = [];
    const batches = chunks(notes, prompt, budget);
    for (const [index, part] of batches.entries()) {
      // Full transcript chunks recur as the meeting grows. The open tail still changes.
      const key = cache && index < batches.length - 1 ? prompt + '\n' + part : undefined;
      const summary = (key && cache?.get(key)) || (await summarize(messages(prompt, part))).trim();
      if (!summary || summary === '[[SILENT]]') throw new Error('模型未返回会议要点');
      if (key) cache!.set(key, summary);
      if (!/^无[。.]?$/.test(summary)) reduced.push(summary);
    }
    const next = reduced.join('\n');
    // A model that echoes its input must not cause unbounded billable retries.
    if (JSON.stringify(next).length >= JSON.stringify(notes).length) throw new Error('会议要点未能压缩到字符预算内');
    notes = next;
    prompt = merge;
  }
  return final(notes);
}

// List titles are limited to 40 UTF-16 units. Use text blocks for longer rows so
// a deadline or assignee at the end of a decision is never clipped by readCard.
export function* minutesCards(rows: string[]) {
  const title = '会议总结';
  for (let i = 0; i < rows.length;) {
    if (rows[i].length <= 40) {
      const items = [];
      while (i < rows.length && rows[i].length <= 40 && items.length < 12) items.push({ title: rows[i++] });
      yield readCard({ title, blocks: [{ type: 'list', items }] });
    } else {
      let line = rows[i++];
      while (line) {
        const text = line.length <= 300 ? line : line.slice(0, 300).replace(/[\uD800-\uDBFF]$/u, '');
        line = line.slice(text.length);
        if (text.trim()) yield readCard({ title, blocks: [{ type: 'text', text }] });
      }
    }
  }
}
