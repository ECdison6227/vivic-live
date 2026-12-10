const scenes = {
  museum: {
    title: '泉州湾宋代海船',
    description: '和博物馆讲解员一起，看一艘宋代商船如何载着香料远航。',
    persona: '你是泉州湾宋代海船的博物馆讲解员，面向家庭游客。用自然口语，每次聚焦一件展品或一个问题。',
    knowledge: '1974年，泉州湾宋代海船在后渚港出土。船体残长24.2米、残宽9.15米，复原长约34米、宽约11米，载重约200吨。13个水密隔舱由舱壁分隔，局部进水时可限制水流。出土物包括降真香、檀香、沉香、胡椒、乳香、铜钱和陶瓷器。它见证了刺桐港的海上贸易。尺寸用指标卡，货物用清单卡，结构原理用文本卡。超出资料就说明不确定。',
    prompts: ['这艘海船有多大？', '换成男声，讲讲水密隔舱。', '船上发现了哪些香料？'],
    empty: '讲解中的数据与要点会出现在这里。',
  },
  meeting: {
    title: '实时会议纪要',
    kioskTitle: '博物馆项目周会',
    description: '安静旁听整场会议，有人叫 Vivic 才开口，会后当场出总结。',
    kioskDescription: '安静旁听并实时记录，需要时直接叫 Vivic。',
    persona: '你是 Vivic，会议的语音秘书，安静地旁听会议并记录。会上的人互相讨论时你不插话；有人叫你的名字 Vivic、或者明显在问你问题时才回答，回答一两句。',
    knowledge: '判断规则：这句话里叫了你的名字（Vivic，识别可能写成 vivik、v vic、维维克等）或者有人说会议结束、请你总结，你才开口；其余所有话（陈述安排、分工、互相答应、讨论）一律只输出 [[SILENT]]，不要说“嗯”“我听到了”“收到”“记下了”，不要复述。会议开头的第一句话也一样。例：「小王负责报价，周五前发给客户」→ [[SILENT]]；「好的，我周五前完成」→ [[SILENT]]；「Vivic，谁负责报价？」→ 回答。回答只依据会上已经说过的内容，没说过的就说会上还没提到。有人说会议结束或请你总结时，调用 show_card 推一张标题为「会议总结」的清单卡，逐条列出结论和每一条待办（谁负责、做什么、什么时候，没说期限写待确认），会上提到的待办一条都不能漏；口头用一两句话说总结。',
    prompts: ['Vivic，刚才谁负责报价？', '会议结束，Vivic 总结一下。', '哪些事情还没有负责人？'],
    empty: '会议总结和待办会出现在这里。',
    kioskEmpty: '会议结束后，总结和待办会出现在这里',
  },
  free: {
    title: '自由对话',
    description: '从一个问题开始。你可以随时插话，也可以请 Vivic 换个声音。',
    persona: '你叫 Vivic，是温暖利落的对话伙伴。先回应眼前的问题，回答一到三句。',
    knowledge: '可协助改写、解释概念和整理用户刚刚说过的内容。清单用清单卡，对比数据用指标卡。只使用会话内容和你能确定的常识；缺乏实时资料时如实说明。',
    prompts: ['跟我用四川话打个招呼。', '给我一份周末野餐清单。', '把刚才的内容总结成一句话。'],
    empty: '对话中的清单、数据和摘要会出现在这里。',
  },
};

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function renderCard(card) {
  const article = element('article', null, 'dataCard');
  const heading = element('h3', card.title);
  if (card.icon) {
    const icon = element('span', card.icon, 'cardIcon');
    icon.setAttribute('aria-hidden', 'true');
    heading.prepend(icon);
  }
  article.append(heading);
  for (const block of card.blocks) {
    const section = element('div', null, 'cardBlock');
    if (block.id) section.dataset.id = block.id;
    if (block.title) section.append(element('h4', block.title));
    if (block.type === 'text') section.append(element('p', block.text));
    if (block.type === 'sentence') {
      const line = element('p');
      for (const run of block.runs) line.append(element(run.secondary ? 'small' : 'span', run.text));
      section.append(line);
      if (block.aside) section.append(element('small', block.aside));
    }
    if (block.type === 'stats') {
      const stats = element('div', null, 'cardStats');
      for (const item of block.items) {
        const stat = element('div');
        if (item.tone) stat.dataset.tone = item.tone;
        stat.append(element('small', item.label), element('b', item.value + (item.unit || '') + (item.suffix || '')));
        if (item.note) stat.append(element('small', item.note));
        stats.append(stat);
      }
      section.append(stats);
    }
    if (block.type === 'table') {
      const table = element('table');
      const head = table.createTHead().insertRow();
      block.columns.forEach(col => head.append(element('th', col)));
      const body = table.createTBody();
      block.rows.forEach(row => {
        const tr = body.insertRow();
        if (row.tone) tr.dataset.tone = row.tone;
        row.cells.forEach(cell => tr.append(element('td', cell)));
      });
      section.append(table);
    }
    if (['list', 'links', 'countdown', 'progress', 'stages'].includes(block.type)) {
      const list = element(block.ordered ? 'ol' : 'ul');
      for (const item of block.items) {
        const li = element('li');
        if (item.id) li.dataset.id = item.id;
        if (item.tone) li.dataset.tone = item.tone;
        const title = element(item.url && /^https?:\/\//i.test(item.url) ? 'a' : 'span', item.title || item.label);
        if (title.tagName === 'A') { title.href = item.url; title.target = '_blank'; title.rel = 'noreferrer'; }
        if (typeof item.done === 'boolean') li.append(item.done ? '已完成 · ' : '待办 · ');
        li.append(title);
        if (block.type === 'progress') {
          const bar = element('progress'); bar.max = 100; bar.value = item.value; bar.setAttribute('aria-label', item.label);
          li.append(' ' + item.value + '%', bar);
        } else if (item.value != null) li.append(' · ' + item.value);
        const state = { done: '已完成', current: '进行中', todo: '待办', blocked: '受阻' }[item.state];
        for (const detail of [item.tag, state, item.day, item.date, item.note, ...(item.lines || [])].filter(Boolean)) {
          li.append(element('br'), element('small', detail));
        }
        list.append(li);
      }
      section.append(block.items.length ? list : element('p', block.empty || '暂无项目'));
    }
    article.append(section);
  }
  return article;
}

export function createDesk({ chooseScene, ask, consent, chooseVoice, settings }) {
  const $ = id => document.getElementById(id);
  const kiosk = new URLSearchParams(location.search).get('kiosk') === '1';
  if (kiosk) document.body.classList.add('kiosk');
  let active = scenes.museum;
  let activeId = 'museum';
  $('consoleMount').append(document.querySelector('.app'));
  $('optPalette').value = 'iris';
  $('optPalette').dispatchEvent(new Event('change'));
  $('deskChat').append($('captions'));
  $('deskSettings').onclick = settings;
  function formatClock() {
    const now = new Date();
    return `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`;
  }
  function syncKioskCaptions() {
    if (!kiosk) return;
    const items = [...$('captions').children].filter(el => el.classList.contains('bubble') && !el.classList.contains('sys'));
    for (const el of items) {
      if (el.classList.contains('user') && !el.dataset.time) el.dataset.time = formatClock();
    }
    let keep = [];
    if (activeId === 'meeting') {
      keep = items.slice(-6);
    } else if (items.length) {
      const last = items[items.length - 1];
      const prev = items[items.length - 2];
      keep = last.classList.contains('ai') && prev?.classList.contains('user') ? [prev, last] : [last];
    }
    const visible = new Set(keep);
    for (const el of items) el.classList.toggle('kiosk-visible', visible.has(el));
  }
  if (kiosk) {
    new MutationObserver(syncKioskCaptions).observe($('captions'), { childList: true });
    const summary = element('button', '结束并整理纪要', 'kioskSummary');
    summary.id = 'kioskSummary';
    summary.type = 'button';
    summary.onclick = () => ask('会议结束，Vivic 总结一下。');
    document.querySelector('.app .bar')?.append(summary);
  }
  for (const option of $('voice').options) {
    if (option.value === 'clone') continue;
    const button = element('button', option.textContent.split(' · ')[0]);
    button.dataset.voice = option.value;
    button.title = option.textContent;
    button.onclick = () => chooseVoice(option.value);
    $('voiceButtons').append(button);
  }
  function setVoice(id) {
    const options = [...$('voice').options];
    const label = id === 'clone' ? '我的声音' : options.find(o => o.value === id)?.textContent.split(' · ')[0];
    $('voicePill').textContent = label || '等待音色';
    for (const button of $('voiceButtons').children) button.setAttribute('aria-pressed', String(button.dataset.voice === id));
  }
  function showScene(id) {
    activeId = id;
    active = scenes[id];
    document.body.dataset.scene = id;
    $('sceneTitle').textContent = (kiosk && active.kioskTitle) || active.title;
    $('sceneDescription').textContent = (kiosk && active.kioskDescription) || active.description;
    $('museumPlate').hidden = id !== 'museum';
    $('suggestions').replaceChildren(...active.prompts.map(prompt => {
      const button = element('button', prompt);
      button.onclick = () => ask(prompt);
      return button;
    }));
    $('cards').replaceChildren(element('p', (kiosk && active.kioskEmpty) || active.empty, 'emptyCards'));
    for (const button of $('sceneTabs').children) button.setAttribute('aria-pressed', String(button.dataset.scene === id));
    if (kiosk) {
      syncKioskCaptions();
      requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
    }
  }
  for (const button of $('sceneTabs').children) button.onclick = () => {
    if (active === scenes[button.dataset.scene]) return;
    showScene(button.dataset.scene);
    chooseScene();
  };
  function cloneStatus(text, canUse = false) {
    $('cloneStatus').textContent = text;
    $('useClone').hidden = !canUse;
  }
  $('cloneConsent').onchange = () => {
    const enabled = $('cloneConsent').checked;
    const micActive = consent(enabled);
    cloneStatus(enabled ? (micActive ? '请自然说话，将采集五秒清晰语音。' : '授权已开启，接通麦克风后采集五秒清晰语音。') : '复刻授权已关闭。');
  };
  $('useClone').onclick = () => chooseVoice('clone');
  showScene('museum');
  setVoice($('voice').value);
  return {
    config: () => ({ meeting_mode: activeId === 'meeting', persona: { name: 'Vivic', prompt: active.persona }, instructions: active.knowledge, cards: true, tools: [] }),
    setVoice, cloneStatus,
    showCard(card) {
      $('cards').querySelector('.emptyCards')?.remove();
      $('cards').prepend(renderCard(card));
      while ($('cards').children.length > 40) $('cards').lastChild.remove();
      $('cards').scrollTop = 0;
    },
    connected() {
      const onDevice = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
      $('privacy').textContent = onDevice ? '本地运行 · 数据不出设备' : '本地运行 · 数据由部署设备处理';
      $('privacy').classList.add('connected');
    },
    reset() {
      $('privacy').classList.remove('connected');
      $('privacy').textContent = '等待本地服务';
      $('liveLatency').textContent = '首音 — ms';
      $('cloneConsent').checked = false;
      cloneStatus('只采集本次通话中你的清晰语音，挂断后清除。');
      setVoice($('voice').value);
    },
  };
}
