**建议先修复播放终态、工具调用的用户来源，以及两个能让单次请求影响整个 Node 进程的错误边界。** 在默认客户端播放模式下，我复现了播放器没有回任何回执，服务端仍发出 `response.ended`。在另一组测试里，`u1` 的工具结果迟到后，续答发起的新工具调用被标记为来自 `u2`。这两个问题都会影响真实 Vivic 客户端。

审查对象是提交 `15f7f43`，由 `gpt-6.2-astra` 以 `xhigh` 参与复核。服务端、协议、探针和浏览器行号按该提交计算，Core 行号按指定目录中的客户端源码计算。`tsc --noEmit` 通过。标记为**内存复现**的项目使用真实 `RealtimeSession` 和模拟上游，**代码确认**表示逐条核对了生产代码路径。没有修改文件、接入付费上游或对运行中的服务做攻击测试。

## Critical

没有发现证据足以定为 Critical 的问题。下面两条进程级故障均列为 High，其中第一条发生在鉴权之前。

## High

1. **HTTP 和 WebSocket 入口的 URL 解析异常可以终止进程。** HTTP 解析器接受、但 `new URL()` 无法解析的请求目标，会在普通请求回调中产生无人处理的 Promise rejection，或在 `upgrade` 回调中同步抛出。两处都先于路由和鉴权。在默认 Node 异常策略下，已有语音会话会一起断开。**最小修复**是在两个入口共用一个有异常边界的请求目标解析函数，解析失败时返回 400 并结束这一条连接。**代码确认，置信度高**，生产反向代理是否提前拦截取决于部署。[server.ts:36](../src/server.ts#L36) · [server.ts:58](../src/server.ts#L58)

2. **TTS 提前失败可能终止进程，较晚失败又可能被记成成功。** LLM 仍在流式生成时，第一句话的 TTS 已经独立运行。若此时 TTS 拒绝，代码要等到 LLM 流结束才给 `tts` 安装 `.catch()`，中间足以触发 Node 默认的未处理拒绝行为。即使异常被接住，LLM/TTS 的错误分支仍会落入正常收尾，写入完整文本或“（无回应）”，并发出 `completed`。**最小修复**是在启动并行任务时就接管异常，取消同一 run 的另一条流，并按是否已经发声只发一次失败终态。**代码确认，置信度高。** [session.ts:449](../src/session.ts#L449) · [session.ts:478](../src/session.ts#L478) · [session.ts:497](../src/session.ts#L497)

3. **客户端模式下，`response.ended` 可以早于实际播完。** 我让服务端发送一段 40 ms PCM，客户端零回执，仍依次收到 `binary → response.audio.done → response.ended`。服务端等自己的时钟走完才发 `audio.done`，并在同一调用栈清除 `current`。浏览器和 Vivic 播放器都要先收到 `audio.done`、再等本地播完才发 `playback.completed`，此时已经匹配不到 run。慢播放器仍在出声时，relay 会移除 `speaking` 并放行异步工具续答。**最小修复**是末包发出即发 `audio.done`，客户端模式保留 run 到匹配的 `playback.completed`、`stopped` 或有界超时。服务端模式使用估算时钟并忽略客户端回执。**内存复现并核对实际消费者，置信度高。** [session.ts:589](../src/session.ts#L589) · `voice-relay.ts:324`（外部客户端） · `voice-state.ts:114`（外部客户端） · [协议:1438](../docs/reference/moss-live-realtime-api.txt#L1438)

4. **打断后写入字幕和历史的“已听文本”可以多出整句。** 我让流式 TTS 只生成并发送 9,600 字节，即 48 kHz 单声道的 100 ms PCM，然后暂停上游并打断。`response.interrupted.text` 返回了整句。`heardText()` 用整句字数除以**截至当时已生成**的音频时长，100 ms 播完就等价于整句播完。此外，chunk 回执只校验 `run_id`，重复回执和不足 100 ms 的尾块都固定增加 100 ms，真实设备返回的 `playback.stopped.played_audio_ms` 则被直接丢弃。**最小修复**是按 `run_id/turn_id/chunk_id` 保存并去重实际时长，结合 `stopped` 的队首部分进度结算。尚未合成完的句子只提交有对齐依据的文本前缀。**整句误记已内存复现，回执路径已代码确认，置信度高。** [session.ts:180](../src/session.ts#L180) · [session.ts:546](../src/session.ts#L546) · [session.ts:596](../src/session.ts#L596) · [session.ts:623](../src/session.ts#L623)

5. **迟到结果会把后续工具调用绑定到错误的用户原话。** `u1` 发起工具 A，用户随后说了 `u2`。A 的结果回来后，`drainFollowups()` 取 `lastUserTurn`。我观察到续答发出的工具 C 带 `input_turn: "u2"`。Core 确实读取这个字段，找到已落库的用户消息，并用原话判断投屏意图和关联操作来源。因此这会改变任务归属，某些情况下还会改变操作范围。**最小修复**是在创建 call 或 delegation 时保存原始 `inputTurn`，让待播结果携带这一来源。合并不同来源的结果时，不为新操作猜测一个用户话轮。**内存复现并核对 Core，置信度高。** [session.ts:669](../src/session.ts#L669) · [session.ts:726](../src/session.ts#L726) · `voice-relay.ts:247`（外部客户端） · `chat.ts:205`（外部客户端）

6. **打断与续答调度存在重入，也存在漏调度。** 我复现了两个次序。其一，旧 run 正在思考且有待播结果，新用户 final 到达，`finishRun()` 在新发言入史前同步启动旧结果的续答，随后 `respond()` 又将它取消。两句用户输入触发三次 LLM 请求，前两次均被中止。其二，旧 run 正在发声且有待播结果，ASR partial 触发打断，final 又被修正为附和词。此后 `current=null`、`pendingFollowups=1`，没有工作会再次唤醒它。已确认接收的结果可以一直不播。**最小修复**是由同一个调度入口处理用户 final、run 终态和有来源的待播结果，在当前 ASR 事件完成后选下一项。把一次结果的领取与消费关联起来，避免 `finishRun()` 同步重入。**两种次序均已内存复现，置信度高。** [session.ts:363](../src/session.ts#L363) · [session.ts:422](../src/session.ts#L422) · [session.ts:619](../src/session.ts#L619) · [session.ts:654](../src/session.ts#L654)

7. **不完整的模型工具调用可以下发真实任务，也有一条明确的悬空 `tool_calls` 路径。** LLM 适配器忽略 `finish_reason`，流结束时只要累计到了函数名，就将该调用标记为完整。内置 `delegate_task` 遇到解析失败会用占位目标创建任务。若参数是合法 JSON 但并非对象，例如解析结果为 `null`，读取 `args.objective` 会抛错。此时 assistant 的整批 `tool_calls` 已入史，剩余的 tool 回执还没补齐，且 `void respond()` 外层没有异常处理。若宿主保留进程，下一次请求就可能携带不完整的工具消息组。**最小修复**是先确认流正常完成、校验整批调用的名称和参数对象，再一次性写入完整的 assistant/tool 消息组并分发。截断和无效调用走失败路径。**代码确认，置信度高**；具体兼容上游的拒绝响应未实测。[llm.ts:70](../src/providers/llm.ts#L70) · [session.ts:497](../src/session.ts#L497) · [session.ts:688](../src/session.ts#L688)

8. **跨轮工具结果被提升为 `system` 消息。** 同一个工具的输出，及时返回时以 `role:"tool"` 进入模型，隔了一次用户发言后则以 `role:"system"` 进入模型。内存测试的实际角色序列是 `system,user,assistant,tool,user,assistant,system`。委派 commentary 也直接进入 `system`。检索内容或第三方服务返回的文字由此获得系统指令的优先级，可能影响后续有副作用的工具选择。**最小修复**是始终把结果保留在原调用的 `tool` 消息中，另行记录“本次续答应播报哪条结果”。委派返回内容也应作为外部数据传递。**角色提升已内存复现，置信度高**；模型是否受某条内容影响属于条件性后果。[session.ts:763](../src/session.ts#L763) · [session.ts:801](../src/session.ts#L801)

9. **1 MiB 单消息限制无法约束音频积压，慢端能拖累其他会话。** ASR 握手没有截止时间，握手期间持续到达的 PCM 全存在 `pending`，连接成功时再一次性拼成一个包。连接后的 ASR 发送和客户端下行都不检查 `bufferedAmount`，下行节拍也只观察本机时钟。上游变慢、播放器不读或输入远快于实时速度时，内存和发送队列可以继续增长。**最小修复**是给握手和读取设置期限，按音频毫秒数限制待发队列，对两个 WebSocket 设置发送高水位，并按实时速率预算接收 PCM。**代码确认，置信度高**；实际内存峰值未压测。[server.ts:50](../src/server.ts#L50) · [server.ts:70](../src/server.ts#L70) · [volcAsr.ts:78](../src/providers/volcAsr.ts#L78) · [volcAsr.ts:129](../src/providers/volcAsr.ts#L129)

10. **默认免密回环服务缺少浏览器来源校验。** 绑定回环且没有 `LIVE_API_KEYS` 时，`keyOk()` 无条件通过；upgrade 不检查 `Origin` 或 `Host`。在浏览器允许访问本机服务的环境里，其他来源的页面可以建立会话，占用并发和已配置的付费上游。通过反向代理转发到这个免密监听器时，回环绑定本身也不能代表最终调用者身份。**最小修复**是让本机浏览器也使用令牌，并校验允许的浏览器 Origin/Host；无 Origin 的服务端 relay 继续使用 Bearer 认证。**代码确认，置信度高**；浏览器本地网络策略和代理配置决定实际可达性。[config.ts:45](../src/config.ts#L45) · [server.ts:20](../src/server.ts#L20) · [server.ts:57](../src/server.ts#L57)

## Medium

1. **`sync` 和 `purpose:"reasoning"` 都没有等待结果的状态。** 对仅含同步工具、没有正文的回复，服务端写入“等待结果”占位符、发出调用，随即发送 `response.ended(completed)`。一批同步工具只返回其中一个时也可以启动下一次推理，其余占位符被当作工具输出。`reasoning` 委派同样立即结束原 run，虽然事件对客户端宣告了 `timeout_ms:110000`。**最小修复**是按 run 维护待完成的同步调用集合和 reasoning 委派，在结果齐全、超时或被打断时退出等待，并保留普通异步任务继续会话的行为。**同步调用提前结束已内存复现，其余代码确认，置信度高。** [session.ts:503](../src/session.ts#L503) · [session.ts:703](../src/session.ts#L703) · [session.ts:752](../src/session.ts#L752) · [协议:710](../docs/reference/moss-live-realtime-api.txt#L710) · [协议:783](../docs/reference/moss-live-realtime-api.txt#L783)

2. **append 重试会重复生效，委派终态也可以被后续消息改写。** `event_id` 仅被回显。同一条成功 commentary 重传，会再次入史、请求续答；重复 instructions 会再次占用指令额度。已完成的 delegation 仍能收到新进度或失败结果。协议规定最近 256 个成功 ID 去重，并定义了 `event_id_conflict` 和 `delegation_terminal`。**最小修复**是缓存成功请求的 ID、载荷摘要和回执，先处理重试，再校验任务状态转换。**代码确认，置信度高。** [session.ts:783](../src/session.ts#L783) · [session.ts:797](../src/session.ts#L797) · [协议:1011](../docs/reference/moss-live-realtime-api.txt#L1011) · [协议:1106](../docs/reference/moss-live-realtime-api.txt#L1106)

3. **合法的 commentary 可以被 ACK，然后在送给 LLM 前被完整删除。** 在第一句用户语音之前发送会话级 `session.commentary.append`，我观察到模型只收到基础 system prompt，其中没有刚提交的内容。`trimmedHistory()` 会删除窗口开头直到首条 `user` 的所有消息；最近 40 条恰好全是工具或后台活动时，同样会清空上下文。**最小修复**是单独保留这次续答的触发内容，再按完整用户轮次和完整工具消息组裁剪历史。**首轮场景已内存复现，窗口场景代码确认，置信度高。** [session.ts:416](../src/session.ts#L416) · [session.ts:440](../src/session.ts#L440) · [session.ts:801](../src/session.ts#L801)

4. **用户在 thinking 阶段开口，随后开始的 TTS 会盖住用户。** hold 只在 VAD onset 当时已经是 `speaking` 才设置。若先发生 onset，再到第一包 TTS，切换为 `speaking` 时没有检查 `userSpeaking`。我在 `userSpeaking=true`、`held=false` 的情况下观察到 9,600 字节下行 PCM。**最小修复**是在首次发音和首次送包时都检查当前用户语音状态，让已发生的 onset 生效，再由 ASR 决定清除 hold 或取消 run。**内存复现，置信度高。** [session.ts:314](../src/session.ts#L314) · [session.ts:530](../src/session.ts#L530) · [session.ts:570](../src/session.ts#L570)

5. **回声判断会吞掉真实停止指令，普通背景人声又容易触发打断。** 当前句只要开始合成，整句文本就加入 `spokenText`，匹配时还会拼上上一轮播报。实际调用判定函数时，只要参考文本含“请等一下吧”，用户说“等一下”就返回 `ignore`；无关的“天气预报”则返回 `interrupt`。前者在停止词检查前就命中了回声，后者命中了任意两个以上未分类字符的规则。**最小修复**是将回声参考限制在近期实际播放的片段，对明确停播指令结合时间窗判定，并收紧普通背景语音触发条件。**判定结果已内存复现，置信度高**；没有据此推断真实麦克风的误判率。[session.ts:337](../src/session.ts#L337) · [session.ts:350](../src/session.ts#L350) · [session.ts:532](../src/session.ts#L532) · [turn.ts:48](../src/turn.ts#L48)

6. **播放中重新协商采样率会破坏现有 PCM 的解码和计时。** 例如 48 kHz PCM 已经排队，客户端改为 24 kHz。服务端立即确认新设置，旧块出队时又使用新的 `this.outputRate` 计算毫秒数；客户端也会按新设置解释仍是 48 kHz 的数据。即使从会话开始就用 24 kHz，`response.audio.context` 也始终缺少协议要求的 `duration_ms`。**最小修复**是给队列项保存生成时的采样率和实际时长，在可以保证后续字节格式一致的边界确认切换；所有非 48 kHz PCM 块都带 `duration_ms`。同样，`change_voice` 应在新 run 生效，避免当前回复中途换声。**代码确认，置信度高。** [session.ts:163](../src/session.ts#L163) · [session.ts:270](../src/session.ts#L270) · [session.ts:523](../src/session.ts#L523) · [session.ts:578](../src/session.ts#L578) · [协议:162](../docs/reference/moss-live-realtime-api.txt#L162)

7. **已获得的工具调用要等整轮 TTS 合成结束才会发给客户端。** 模型已经给出完整参数、用户也已经听见“我这就去办”时，只要后面还有句子在合成，工具就尚未分发。此时用户打断，`await tts` 后的 aborted 分支直接返回，客户端从未收到调用。**最小修复**是把工具的“参数已确认、任务已受理”与语音合成分别结算，确认受理后再播报相应承诺，并明确打断能取消哪一阶段。**代码确认，置信度高。** [session.ts:467](../src/session.ts#L467) · [session.ts:487](../src/session.ts#L487) · [session.ts:501](../src/session.ts#L501)

8. **ASR 重连间隔会丢掉用户正在说的音频。** 旧 ASR 关闭后，`this.asr` 在 200 ms 重连等待中仍指向旧实例。麦克风和 VAD 继续工作，`push()` 却因 `closed` 直接返回。因此可以收到 `input.speech.started`，而 ASR 缺失这句话的开头。另外，重连计数在健康连接后不复位，整场累计关闭超过预算也会强制结束。**最小修复**是由 session 持有按时长封顶的重连缓冲，恢复后分块补发，并按连续失败次数执行重试预算。**代码确认，置信度高。** [session.ts:202](../src/session.ts#L202) · [session.ts:303](../src/session.ts#L303) · [volcAsr.ts:129](../src/providers/volcAsr.ts#L129)

9. **任务、历史和待播报工作都缺少会话级容量控制。** `MAX_HISTORY` 只限制发给 LLM 的切片，原始 `history`、`facts` 和调用索引仍增长。重复提交已处理调用的 output 还能重新占住 `pendingOutputs`。用户说话期间，每次请求续答都可能创建一个独立的 300 ms 重试定时器。协议另有每会话 128 个异步任务、同时 4 个、执行 120 秒和 32 条委派记录的限制，当前分发路径没有实施。**最小修复**是统一管理任务配额、过期和回收，按完整消息组裁剪历史，只保留一个续答唤醒器，并给握手后尚未 attach 的连接独立期限。**代码确认，置信度高**；具体负载下的资源耗用未测。[session.ts:136](../src/session.ts#L136) · [session.ts:669](../src/session.ts#L669) · [session.ts:747](../src/session.ts#L747) · [server.ts:74](../src/server.ts#L74) · [协议:940](../docs/reference/moss-live-realtime-api.txt#L940) · [协议:1080](../docs/reference/moss-live-realtime-api.txt#L1080)

10. **LLM 收到 `[DONE]` 仍等待 HTTP EOF。** 若兼容网关已发流结束标记但迟迟不结束响应体，适配器继续读，累计好的工具调用也不会交给 session。普通 LLM/TTS fetch 确实使用了 run 的 abort signal；这里缺的是正常终止标记处理和上游空闲期限。**最小修复**是在协议终态结束读取并释放 reader，给两条上游流设空闲超时，将提前 EOF 和正常完成分别处理。**代码确认，置信度高**；当前生产网关是否出现该时序未实测。[llm.ts:53](../src/providers/llm.ts#L53) · [llm.ts:60](../src/providers/llm.ts#L60) · [volcTts.ts:29](../src/providers/volcTts.ts#L29)

11. **真实 Core 的长耗时 `async_effect` 可能只播报“仍在办理”。** 到 Core 的等待期限后，普通 `async_effect` 将这条进展作为唯一的 `function_call_output` 交回。稍后真正完成时，relay 的 `(!reportedPending || delegated)` 条件抑制最终回传；服务端也已把该 `call_id` 标为处理过。委派走另一条路径，可以分别回传进度和终态。**最小修复**是在普通 `async_effect` 路径保留唯一的最终 output，把等待通知走独立进度通道；需要连续进度的长任务使用已有 delegation 通道。**生产双方代码确认，置信度高。** `voice-relay.ts:186`（外部客户端） · `voice-relay.ts:200`（外部客户端） · [session.ts:757](../src/session.ts#L757)

12. **E2E 探针按整串 URL 选择真实凭据。** 更换测试目标时，探针用子串决定发送 MOSS key，其余目标默认收到第一个 `LIVE_API_KEYS`，远端地址也可以使用明文 `ws:`。一次测试目标配置错误就可能把有效凭据交给错误接收方。**最小修复**是按解析后的精确 origin 显式绑定测试凭据，未知目标默认不附带凭据，并只允许回环地址使用明文。**代码确认，置信度高**；没有发现或验证实际泄露。[probes/e2e.ts:14](../probes/e2e.ts#L14) · [probes/e2e.ts:32](../probes/e2e.ts#L32)

## Low

1. **工具事件的 `data.type` 错误，混合内置调用时 `output_index` 也会错。** 我实际捕获到 `action="response.function_call_arguments.done"`、`data.type="function_call"`，原因是 `...item` 覆盖了事件类型。若第一个调用是内置委派，第二个是自定义工具，汇总数组只有一个元素，该元素仍可能标为 `output_index:1`。Vivic 主路径按 `action` 分派，所以第一处不会阻止当前 relay 执行，但按协议字段校验的客户端会失败。**最小修复**是分别构造事件与输出项，按实际 `response.output` 的位置编号。**类型已内存复现，索引已代码确认，置信度高。** [session.ts:722](../src/session.ts#L722) · [session.ts:734](../src/session.ts#L734) · [协议:569](../docs/reference/moss-live-realtime-api.txt#L569)

2. **部分配置请求会报告失败却已修改状态，或报告成功却违反额度。** `media.output.configure` 先写入合法音量，再校验语速，因此合法音量与非法语速组合会返回错误并留下新音量。`session.update.instructions` 没有 16,000 Unicode 字符校验，后续 append 又只计算 `appended`，用的还是 UTF-16 长度。**最小修复**是先在临时配置上完整校验，再一次提交，并统一按 Unicode 码点计算基础指令与追加指令的总量。**代码确认，置信度高。** [session.ts:256](../src/session.ts#L256) · [session.ts:284](../src/session.ts#L284) · [session.ts:791](../src/session.ts#L791) · [协议:1075](../docs/reference/moss-live-realtime-api.txt#L1075)

3. **浏览器测试台快速重拨时，上一通的回调可以操作下一通。** `stop()` 立即清空全局 `ws`，旧 socket 后到的 `onclose` 又调用 `stop(false)`。若新通话已建立，这会清除新通话的定时器、停止新麦克风并丢掉新 socket 的引用。旧委派的延迟回调也通过全局 `send` 向当前连接提交旧 ID。**最小修复**是让每次通话拥有自己的 socket、媒体资源和定时器；关闭时只清理对应实例，取消其尚未执行的工具回调。**代码确认，置信度高。** [web/index.html:145](../web/index.html#L145) · [web/index.html:152](../web/index.html#L152) · [web/index.html:260](../web/index.html#L260) · [web/index.html:278](../web/index.html#L278)

4. **现有 E2E 探针可以在关键路径没跑到时返回成功。** `waitFor` 超时正常返回，回答提前结束时直接跳过 barge-in，WebSocket 关闭后统一 `exit(0)`。因此一次绿色退出不能证明工具续答、打断或播放后终态成立。**最小修复**是对必要事件和先后顺序做断言，超时、跳过必要步骤或提前关闭均返回非零。这里最值得加入的一条断言是故意延迟客户端播放回执，确认 `response.ended` 尚未到达。**代码确认，置信度高。** [probes/e2e.ts:101](../probes/e2e.ts#L101) · [probes/e2e.ts:119](../probes/e2e.ts#L119) · [probes/e2e.ts:135](../probes/e2e.ts#L135)